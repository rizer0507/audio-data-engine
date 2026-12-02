from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import typer
import yaml
from rich.console import Console
from rich.table import Table

from audio_engine.core.dotenv import load_dotenv
from audio_engine.core.manifest import Manifest
from audio_engine.core.operator import OperatorConfig
from audio_engine.core.catalog import (
    ArtifactCatalog,
    DatasetRelease,
    ModelVersion,
    current_git_commit,
    register_manifest_output,
)
from audio_engine.core.pipeline import (
    EXECUTORS,
    ExecutionConfig,
    PipelineConfig,
    PipelineRunner,
    PipelineStep,
    ShardingConfig,
)
from audio_engine.core.registry import OperatorRegistry
from audio_engine.core.sharded_run import (
    ShardedRunError,
    load_stage_paths,
    run_sharded_pipeline,
    run_staged_pipelines,
)
from audio_engine.core.ingest_audio_params import validate_ingest_cli_rates
from audio_engine.core.source_naming import (
    apply_eval_name_to_single_pipeline,
    apply_source_name_to_single_pipeline,
    parse_join_manifest_arg,
    pipeline_run_name,
    manifest_path,
    resolve_existing_manifest,
    staged_manifest_path,
    validate_asr_run,
    validate_source_name,
)
from audio_engine.core.eval_ready import inspect_eval_manifest
from audio_engine.core.transcript_reconcile import reconcile_transcripts
from audio_engine.core.training import run_training_job
from audio_engine.core.task import TaskRunner, load_task

app = typer.Typer(
    name="audio-data",
    help="Manifest-driven audio data processing engine",
    no_args_is_help=True,
)
console = Console()

import audio_engine.operators  # noqa: F401, E402 — register all operators

MANIFESTS_DIR = Path("datasets/manifests")
EXPORTS_DIR = Path("data/exports")
RUNS_DIR = Path("runs")
CATALOG_DIR = Path("data/catalog")


def _register_output(
    path: Path,
    *,
    pipeline: str,
    run_dir: Path,
    catalog_dir: Path,
    sample_count: int,
    config_digest: str | None = None,
) -> str:
    record = register_manifest_output(
        path,
        catalog_dir=catalog_dir,
        pipeline=pipeline,
        run_dir=run_dir,
        config_digest=config_digest,
        sample_count=sample_count,
    )
    console.print(f"  Artifact:   [cyan]{record.artifact_id}[/cyan]")
    return record.artifact_id


def _review_queue_id(dataset_path: Path, buckets: list[str], revision: str) -> str:
    canonical_buckets = ",".join(sorted(set(buckets)))
    raw = f"{dataset_path.resolve()}\0{canonical_buckets}\0{revision}"
    return f"review_{hashlib.sha256(raw.encode()).hexdigest()[:16]}"


_DEFAULT_REVIEW_BUCKETS = [
    "qwen_missing",
    "model_missing",
    "hardcase",
    "hallucination",
    "semantic_inversion",
    "critical_token_conflict",
    "semantic_sanitization",
    "short_utterance_risk",
    "possible_vad_miss",
    "overlap_crosstalk",
    "family_internal_conflict",
    "pseudo_gold_medium",
    "review_queue",
]

_DEFAULT_GOLD_BUCKETS = [
    "auto_gold",
    "consensus_gold",
    "pseudo_gold_high",
]


def _apply_aggregate_manifests(cfg: PipelineConfig, manifests: list[dict]) -> None:
    """Patch aggregate / evidence_join step params with resolved join list."""
    updated = False
    for step in cfg.steps:
        if step.operator in {
            "quality.aggregate_manifests",
            "quality.evidence_join",
        }:
            step.params = {**step.params, "manifests": list(manifests)}
            updated = True
    if not updated:
        raise typer.BadParameter(
            "--join-manifest / aggregate source-name rewrite requires a "
            "quality.aggregate_manifests or quality.evidence_join step"
        )


def _apply_pipeline_config(cfg: PipelineConfig, config_file: Path) -> None:
    """Inject ``--config`` YAML into steps that consume an explicit config_path.

    Used by prepare_dataset_v3 (and later classify/build v3) so artifact paths and
    policy versions come from the resolved config rather than ad-hoc discovery.
    Existing step params are preserved; ``config_path`` is overridden.

    Warehouse export/freeze configs may also set ``revision`` / ``batch`` /
    ``categories_config`` / ``output`` / ``review_evidence`` on the step.
    """
    path = Path(config_file).resolve()
    if not path.exists():
        raise typer.BadParameter(f"--config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise typer.BadParameter(f"--config must be a YAML mapping: {path}")

    patched = False
    for step in cfg.steps:
        op = str(step.operator)
        if op in {
            "quality.warehouse_export_annotation",
            "quality.warehouse_freeze",
        }:
            # Merge warehouse-specific keys; keep YAML step defaults for unset fields.
            merge_keys = (
                "revision",
                "batch",
                "view",
                "format",
                "output",
                "pack_output",
                "annotation_config",
                "categories_config",
                "allowed_categories",
                "classified_manifest",
                "review_evidence",
                "warehouse_output_dir",
                "catalog_dir",
                "rule_version",
            )
            extra = {k: raw[k] for k in merge_keys if k in raw}
            if "config_path" in (step.params or {}) or "annotation_config" in (step.params or {}):
                # Prefer explicit warehouse annotation_config / categories from --config.
                if "annotation_config" in raw:
                    extra["annotation_config"] = str(
                        Path(str(raw["annotation_config"])).resolve()
                        if not Path(str(raw["annotation_config"])).is_absolute()
                        else raw["annotation_config"]
                    )
                if "categories_config" in raw:
                    extra["categories_config"] = str(raw["categories_config"])
            step.params = {**(step.params or {}), **extra}
            patched = True
            continue
        consumes = (
            op in {
                "quality.prepare_dataset_v3",
                "quality.classify",
                "quality.aggregate_manifests",
                "quality.dnsmos",
            }
            or op.endswith("_v3")
            or "config_path" in (step.params or {})
        )
        if not consumes:
            continue
        step.params = {**step.params, "config_path": str(path)}
        if op == "quality.aggregate_manifests":
            step.params["selection_config_path"] = str(path)
        patched = True
    if not patched:
        raise typer.BadParameter(
            f"--config={path} could not be applied: pipeline has no config-consuming step"
        )


def _pipeline_needs_ingest_audio_params(cfg: PipelineConfig) -> bool:
    ops = {str(step.operator) for step in cfg.steps}
    return "ingest.validate_batch_audio" in ops or "ingest.publish_ingested" in ops


def _apply_ingest_audio_params(
    cfg: PipelineConfig,
    *,
    source_dir: Path | None,
    pcm_sample_rate: int | None,
    resample: str | None,
    target_sample_rate: int | None,
) -> dict[str, Any]:
    """Inject explicit PCM wrap / resample flags into audio_ingest steps."""
    if not _pipeline_needs_ingest_audio_params(cfg):
        raise typer.BadParameter(
            "--resample / --pcm-sample-rate / --target-sample-rate require "
            "pipelines/audio_ingest.yaml (ingest.validate_batch_audio / publish_ingested)"
        )
    try:
        resolved = validate_ingest_cli_rates(
            source_dir=source_dir,
            pcm_sample_rate=pcm_sample_rate,
            resample=resample,
            target_sample_rate=target_sample_rate,
        )
    except (ValueError, NotADirectoryError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    do_resample = bool(resolved["resample"])
    pcm_rate = resolved["pcm_sample_rate"]
    target_rate = resolved["target_sample_rate"]
    product_key = resolved["resampled_output_key"]

    kept_steps: list[PipelineStep] = []
    for step in cfg.steps:
        op = str(step.operator)
        if op == "audio.pcm_to_wav" and do_resample:
            # Prefer direct PCM/WAV resample; skip same-rate wrap when resampling.
            continue
        if op == "audio.resample" and not do_resample:
            continue
        params = dict(step.params or {})
        if op == "ingest.validate_batch_audio":
            params["resample"] = do_resample
            params["pcm_sample_rate"] = pcm_rate
            params["target_sample_rate"] = target_rate
        elif op == "audio.pcm_to_wav":
            if pcm_rate is not None:
                params["source_sample_rate"] = int(pcm_rate)
                params["sample_rate"] = int(pcm_rate)
        elif op == "audio.resample":
            params["sample_rate"] = int(target_rate)
            params["output_audio_key"] = str(product_key)
            params["input_audio_key"] = "raw"
            if pcm_rate is not None:
                params["headerless_sample_rate"] = int(pcm_rate)
                params["source_sample_rate"] = int(pcm_rate)
        elif op == "ingest.publish_ingested":
            if product_key is not None:
                params["resampled_output_key"] = str(product_key)
        elif op == "quality.probe":
            params["input_audio_key"] = "ingested"
        step.params = params
        kept_steps.append(step)
    cfg.steps = kept_steps
    return resolved


def _apply_warehouse_source_overrides(cfg: PipelineConfig, overrides: dict) -> None:
    """Inject batch + classified snapshot paths into warehouse export/freeze steps."""
    batch = overrides.get("warehouse_batch")
    classified = overrides.get("classified_manifest")
    for step in cfg.steps:
        op = str(step.operator)
        if op not in {
            "quality.warehouse_export_annotation",
            "quality.warehouse_freeze",
        }:
            continue
        params = dict(step.params or {})
        if batch:
            params["batch"] = batch
        if classified:
            params["classified_manifest"] = classified
        if op == "quality.warehouse_export_annotation" and batch:
            # Default pack stem under review/warehouse/<batch>/<revision>/
            revision = str(params.get("revision") or "r1")
            if not params.get("output") and not params.get("pack_output"):
                params["output"] = (
                    f"datasets/stage1/review/warehouse/{batch}/{revision}/pack"
                )
        step.params = params


def _apply_asr_run_transcript_key(cfg: PipelineConfig, asr_run: str) -> None:
    """Inject ``transcript_key`` into ASR steps for a result alias.

    Also scopes any trailing ``quality.normalize_transcripts`` step to the same
    alias so on-write cleaning follows ``--asr-run`` (048).
    """
    alias = validate_asr_run(asr_run)
    patched = False
    for step in cfg.steps:
        if str(step.operator).startswith("asr."):
            step.params = {**step.params, "transcript_key": alias}
            patched = True
        elif str(step.operator) == "quality.normalize_transcripts":
            step.params = {**step.params, "models": [alias]}
    if not patched:
        raise typer.BadParameter(
            "--asr-run / --transcript-key requires an ASR inference pipeline "
            "with an asr.* step"
        )


def _first_asr_transcript_key(cfg: PipelineConfig) -> str | None:
    for step in cfg.steps:
        if str(step.operator).startswith("asr."):
            key = step.params.get("transcript_key")
            if key:
                return str(key)
    return None


def _apply_external_gold(
    cfg: PipelineConfig,
    *,
    xlsx_path: Path | None,
    label_col: str | None,
    id_col: str | None,
    compare_model: str | None,
) -> None:
    """Patch inject + classify steps for the external-gold process-1 path."""
    needs_inject = any(step.operator == "quality.inject_external_gold" for step in cfg.steps)
    if xlsx_path is not None and not needs_inject:
        raise typer.BadParameter(
            "--external-gold requires a quality.inject_external_gold step "
            "(e.g. pipelines/classify_external_gold.yaml)"
        )
    for step in cfg.steps:
        if step.operator == "quality.inject_external_gold":
            patched = dict(step.params)
            if xlsx_path is not None:
                patched["xlsx_path"] = str(xlsx_path.resolve())
            if label_col:
                patched["label_col"] = label_col
            if id_col:
                patched["id_col"] = id_col
            step.params = patched
        if step.operator == "quality.classify" and compare_model:
            step.params = {
                **step.params,
                "compare_model": validate_asr_run(compare_model),
            }


def _apply_agreement_base(cfg: PipelineConfig, agreement_base: str) -> None:
    """Patch ``quality.text_metrics`` to use ``vs_base.base`` / agreement_base."""
    alias = validate_asr_run(agreement_base)
    patched = False
    for step in cfg.steps:
        if step.operator == "quality.text_metrics":
            step.params = {**step.params, "agreement_base": alias}
            patched = True
    if not patched:
        raise typer.BadParameter(
            "--agreement-base requires a quality.text_metrics step "
            "(e.g. asr_metric_pipeline)"
        )


def _apply_eval_models(cfg: PipelineConfig, models: list[str]) -> None:
    """Restrict eval hypotheses / report columns to the given transcript keys."""
    aliases = [validate_asr_run(item) for item in models]
    if not aliases:
        raise typer.BadParameter("--eval-model requires at least one non-empty alias")
    patched_metrics = False
    patched_report = False
    for step in cfg.steps:
        if step.operator == "quality.text_metrics":
            step.params = {**step.params, "eval_hypotheses": list(aliases)}
            patched_metrics = True
        if step.operator == "quality.evaluation_report":
            step.params = {**step.params, "model_prefixes": list(aliases)}
            patched_report = True
    if not patched_metrics and not patched_report:
        raise typer.BadParameter(
            "--eval-model requires quality.text_metrics and/or "
            "quality.evaluation_report (e.g. eval_metric_pipeline)"
        )


def _apply_eval_report_name(cfg: PipelineConfig, eval_name: str) -> None:
    """Inject eval_name so evaluation_report writes to datasets/stage3/reports/."""
    name = validate_source_name(eval_name)
    for step in cfg.steps:
        if step.operator == "quality.evaluation_report":
            step.params = {**step.params, "eval_name": name}


def _resolve_dataset(name: str) -> Path:
    if name.startswith("manifest_"):
        try:
            return Path(ArtifactCatalog(CATALOG_DIR).get(name, verify=True).uri)
        except (KeyError, FileNotFoundError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
    try:
        return resolve_existing_manifest(name)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _execution_override(
    workers: Optional[int],
    executor: Optional[str],
    max_in_flight: Optional[int] = None,
    checkpoint_every: Optional[int] = None,
) -> dict:
    """CLI flags win over pipeline and step YAML values; unset flags change nothing."""
    override: dict = {}
    if workers is not None:
        override["workers"] = workers
    if executor is not None:
        override["executor"] = executor
    if max_in_flight is not None:
        override["max_in_flight"] = max_in_flight
    if checkpoint_every is not None:
        override["checkpoint_every"] = checkpoint_every
    try:
        ExecutionConfig().merged(override)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    return override


def _resolve_operator(name: str) -> str:
    """Allow shorthand names like qwen_asr -> asr.qwen."""
    aliases = {
        "scan": "ingest.scan",
        "qwen_asr": "asr.qwen",
        "qwen": "asr.qwen",
        "kimi_asr": "asr.kimi_batch",
        "kimi": "asr.kimi_batch",
        "kimi_audio_batch": "asr.kimi_audio_batch",
        "doubao_asr": "asr.doubao_batch",
        "doubao": "asr.doubao_batch",
        "doubao_single": "asr.doubao",
        "sensevoice": "asr.sensevoice",
        "pcm_to_wav": "audio.pcm_to_wav",
        "resample": "audio.resample",
        "denoise": "audio.denoise",
        "vad": "audio.vad",
        "snr": "quality.snr",
        "cer": "quality.cer",
        "filter": "quality.filter",
        "transcript_diff": "quality.transcript_diff",
        "probe": "quality.probe",
        "select": "quality.select",
        "add_noise": "augmentation.add_noise",
        "speed_perturb": "augmentation.speed_perturb",
        "volume_perturb": "augmentation.volume_perturb",
        "tempo": "augmentation.tempo",
    }
    if name in OperatorRegistry.list_operators():
        return name
    if name in aliases:
        return aliases[name]
    candidate = f"asr.{name}"
    if candidate in OperatorRegistry.list_operators():
        return candidate
    raise typer.BadParameter(
        f"Unknown operator '{name}'. Available: {', '.join(OperatorRegistry.list_operators())}"
    )


@app.command("ingest")
def ingest(
    source: Path = typer.Argument(..., help="Directory containing raw audio files"),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Dataset name"),
    copy_to_raw: bool = typer.Option(False, "--copy", help="Copy files to data/raw/"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output manifest path"),
) -> None:
    """Ingest audio files via the ingest.scan operator (unified pipeline path)."""
    if not source.is_dir():
        raise typer.BadParameter(f"Not a directory: {source}")

    dataset_name = name or f"raw_{datetime.now().strftime('%Y%m%d')}"
    params: dict = {"source_dir": str(source)}
    if copy_to_raw:
        params["copy_to"] = "data/raw"

    cfg = PipelineConfig(
        name=f"ingest_{dataset_name}",
        input_manifest="",
        source_dir=str(source),
        steps=[PipelineStep(name="ingest", operator="ingest.scan", params=params)],
    )
    runner = PipelineRunner(cfg)
    result = runner.run()

    out_path = output or (MANIFESTS_DIR / f"{dataset_name}.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(out_path)
    result.save(out_path.with_suffix(".jsonl"))
    _register_output(
        out_path,
        pipeline=cfg.name,
        run_dir=runner.run_dir,
        catalog_dir=cfg.catalog_dir,
        sample_count=len(result),
        config_digest=cfg.digest(),
    )

    stats = result.stats()
    console.print(f"[green]OK[/green] {stats['files']} files discovered")
    console.print(f"Manifest created: [cyan]{out_path}[/cyan]")
    console.print(f"  Run dir: [cyan]{runner.run_dir}[/cyan]")


@app.command("stats")
def stats(
    dataset: str = typer.Argument(..., help="Dataset name or manifest path"),
) -> None:
    """Show dataset statistics."""
    path = _resolve_dataset(dataset)
    manifest = Manifest.load(path)
    s = manifest.stats()

    table = Table(title=f"Dataset: {dataset}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Files", str(s.get("files", 0)))
    table.add_row("Duration (hours)", str(s.get("duration_hours", 0)))
    table.add_row("Broken", str(s.get("broken", 0)))
    for sr, count in (s.get("sample_rates") or {}).items():
        table.add_row(f"Sample rate {sr}", str(count))
    for fmt, count in (s.get("formats") or {}).items():
        table.add_row(fmt.upper(), str(count))
    console.print(table)


@app.command("run")
def run_operator(
    operator: str = typer.Argument(..., help="Operator name, e.g. sensevoice or asr.qwen"),
    dataset: str = typer.Option(..., "--dataset", "-d", help="Input dataset name"),
    filter_expr: Optional[str] = typer.Option(None, "--filter", "-f", help="Pandas query filter"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Operator config YAML"),
    force: bool = typer.Option(False, "--force", help="Ignore cache and re-run"),
    mock: bool = typer.Option(False, "--mock", help="Use mock ASR output"),
    input_audio_key: str = typer.Option("raw", "--input-key", help="Input audio artifact key"),
    workers: Optional[int] = typer.Option(None, "--workers", "-w", help="Concurrent workers"),
    executor: Optional[str] = typer.Option(
        None, "--executor", help=f"Executor: {', '.join(EXECUTORS)}"
    ),
) -> None:
    """Run a single operator over a dataset."""
    op_name = _resolve_operator(operator)
    manifest_path = _resolve_dataset(dataset)
    manifest = Manifest.load(manifest_path)
    if filter_expr:
        manifest = manifest.filter(filter_expr)

    params: dict = {"input_audio_key": input_audio_key}
    if config and config.exists():
        params.update(yaml.safe_load(config.read_text(encoding="utf-8")) or {})

    pipeline_cfg = PipelineConfig(
        name=f"run_{op_name.replace('.', '_')}",
        input_manifest=str(manifest_path),
        steps=[],
        force=force,
        mock=mock,
        filter_expr=filter_expr,
        execution_override=_execution_override(workers, executor),
    )
    runner = PipelineRunner(pipeline_cfg)
    result = runner.run_single_operator(op_name, manifest, params)

    out_path = runner.run_dir / "manifest.parquet"
    result.save(out_path)
    result.save(out_path.with_suffix(".jsonl"))

    # Update source manifest
    source_out = manifest_path
    result.save(source_out)
    result.save(source_out.with_suffix(".jsonl"))
    _register_output(
        source_out,
        pipeline=pipeline_cfg.name,
        run_dir=runner.run_dir,
        catalog_dir=pipeline_cfg.catalog_dir,
        sample_count=len(result),
        config_digest=pipeline_cfg.digest(),
    )

    m = runner.metrics.to_dict()
    console.print(f"[green]OK[/green] Operator '{op_name}' finished")
    console.print(
        f"  Processed: {m['processed']}, Cache hits: {m['cache_hits']}, Skipped: {m['skipped']}"
    )
    console.print(f"  Run dir: [cyan]{runner.run_dir}[/cyan]")


pipeline_app = typer.Typer(help="Pipeline commands")
app.add_typer(pipeline_app, name="pipeline")


@pipeline_app.command("run")
def pipeline_run(
    config_path: Path = typer.Argument(..., help="Pipeline YAML file"),
    force: bool = typer.Option(False, "--force", help="Ignore cache"),
    mock: bool = typer.Option(False, "--mock", help="Use mock ASR"),
    workers: Optional[int] = typer.Option(
        None, "--workers", "-w", help="Override per-step concurrency (default from YAML)"
    ),
    executor: Optional[str] = typer.Option(
        None, "--executor", help=f"Override executor: {', '.join(EXECUTORS)}"
    ),
    max_in_flight: Optional[int] = typer.Option(
        None, "--max-in-flight", help="Override queued+running tasks per step"
    ),
    checkpoint_every: Optional[int] = typer.Option(
        None, "--checkpoint-every", help="Samples per checkpoint part (0 disables checkpointing)"
    ),
    resume: Optional[str] = typer.Option(
        None, "--resume", help="Continue an existing run dir (path or run id under runs/)"
    ),
    input_manifest: Optional[Path] = typer.Option(
        None, "--input-manifest", help="Override input.manifest (e.g. run one shard)"
    ),
    output_manifest: Optional[Path] = typer.Option(
        None, "--output-manifest", help="Override output.manifest"
    ),
    summary_xlsx_path: Optional[Path] = typer.Option(
        None, "--summary-xlsx", help="Override the tagging summary path"
    ),
    runs_dir: Optional[Path] = typer.Option(
        None, "--runs-dir", help="Override run directory root (isolate parallel runs)"
    ),
    skip_step: Optional[list[str]] = typer.Option(
        None, "--skip-step", help="Skip a step by name or operator (repeatable)"
    ),
    no_sharding: bool = typer.Option(
        False,
        "--no-sharding",
        help="Ignore YAML sharding and run as a single process (used by shard workers)",
    ),
    source_name: Optional[str] = typer.Option(
        None,
        "--source-name",
        help=(
            "Batch tag for unified manifest naming, e.g. mt3000 → "
            "cleaned_mt3000 / qwen_asr_mt3000 / sensevoice_asr_mt3000 / "
            "multi_asr_aggregate_mt3000 / multi_asr_metrics_mt3000"
        ),
    ),
    source_dir: Optional[Path] = typer.Option(
        None,
        "--source-dir",
        help="Raw audio directory (required with --source-name for data-cleaning pipelines)",
    ),
    resample: Optional[str] = typer.Option(
        None,
        "--resample",
        help=(
            "For audio_ingest: required true|false. When true, resample WAV/PCM to "
            "--target-sample-rate and write resampled_8k|resampled_16k; when false, "
            "skip resample (PCM wrap only / WAV keep header rate). Delivery key is "
            "always audio.ingested."
        ),
    ),
    pcm_sample_rate: Optional[int] = typer.Option(
        None,
        "--pcm-sample-rate",
        help=(
            "For audio_ingest: headerless .pcm/.raw interpretation rate. Required when "
            "source-dir contains any .pcm/.raw; ignored for pure WAV batches."
        ),
    ),
    target_sample_rate: Optional[int] = typer.Option(
        None,
        "--target-sample-rate",
        help=(
            "For audio_ingest: required when --resample true. Allowed: 8000 or 16000."
        ),
    ),
    join_manifest: Optional[list[str]] = typer.Option(
        None,
        "--join-manifest",
        help=(
            "For multi_asr_aggregate / eval_aggregate: result alias to join, e.g. "
            "sensevoice1 or kimi=/path/to.parquet (repeatable). With "
            "--source-name / --eval-name, bare names resolve to "
            "{alias}_asr_<name>.parquet"
        ),
    ),
    asr_run: Optional[str] = typer.Option(
        None,
        "--asr-run",
        help=(
            "Result alias for ASR inference under --source-name or --eval-name: "
            "writes {alias}_asr_<name>.parquet and sets transcript_key=<alias> "
            "(e.g. qwen1, qwen-sft-epoch10)"
        ),
    ),
    transcript_key: Optional[str] = typer.Option(
        None,
        "--transcript-key",
        help=(
            "Inject transcript_key into asr.* steps without renaming manifests "
            "(used by shard workers; prefer --asr-run with --source-name)"
        ),
    ),
    aggregate_base: Optional[str] = typer.Option(
        None,
        "--aggregate-base",
        help=(
            "For multi_asr_aggregate: base result alias whose manifest is the "
            "join left table (default: qwen). For classify_external_gold: ASR "
            "alias used as input bottom table + default compare_model "
            "(e.g. qwen3-asr)."
        ),
    ),
    agreement_base: Optional[str] = typer.Option(
        None,
        "--agreement-base",
        help=(
            "For asr_metric_pipeline: pseudo-reference transcript key for "
            "vs_base agreement CER (e.g. qwen1)"
        ),
    ),
    eval_name: Optional[str] = typer.Option(
        None,
        "--eval-name",
        help=(
            "Registered evaluation-set stem (e.g. eval_local_test). "
            "Resolved from datasets/stage3/eval_sets/ or legacy datasets/manifests/. "
            "ASR / aggregate / metric paths are staged under datasets/stage3/; "
            "evaluation reports write to datasets/stage3/reports/<eval-name>/."
        ),
    ),
    eval_model: Optional[list[str]] = typer.Option(
        None,
        "--eval-model",
        help=(
            "For eval_metric_pipeline / asr_eval: transcript key to score vs "
            "gold_text (repeatable). Example: --eval-model qwen "
            "--eval-model qwen-sft-epoch10"
        ),
    ),
    external_gold: Optional[Path] = typer.Option(
        None,
        "--external-gold",
        help=(
            "For classify_external_gold: path to external gold xlsx "
            "(injects into quality.inject_external_gold). "
            "Also accepted via env EXTERNAL_GOLD_XLSX."
        ),
    ),
    label_col: Optional[str] = typer.Option(
        None,
        "--label-col",
        help="For classify_external_gold: gold text column in the xlsx (default label_text_raw)",
    ),
    id_col: Optional[str] = typer.Option(
        None,
        "--id-col",
        help="For classify_external_gold: id column in the xlsx (default id/sample_id)",
    ),
    compare_model: Optional[str] = typer.Option(
        None,
        "--compare-model",
        help=(
            "For classify_external_gold: transcript key used for type bucketing "
            "(default: --aggregate-base, else auto-pick qwen*)"
        ),
    ),
    dataset_config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help=(
            "Dataset / selection policy YAML injected into config-consuming steps "
            "(e.g. configs/datasets/zh_asr_v3.yaml for prepare_dataset_v3). "
            "Does not replace the pipeline YAML argument."
        ),
    ),
    speed_factor: Optional[float] = typer.Option(
        None,
        "--speed-factor",
        help=(
            "For augment_batch_speed / augmentation.tempo: playback tempo (>1). "
            "Explicit CLI value overrides YAML; omitting this flag does not override "
            "YAML (default in configs/augmentation/speed.yaml is 1.2)."
        ),
    ),
) -> None:
    """Run a pipeline from YAML configuration.

    When the YAML defines ``stages:``, runs each stage YAML sequentially
    under one command (legacy orchestrator).

    When the YAML defines ``sharding:``, splits the input, runs shard workers
    in parallel, and merges into ``output.manifest``.

    ``--source-name`` writes staged dataset paths under ``datasets/stage1/``
    (stem unchanged; legacy ``datasets/manifests/`` remains readable).
    Cleaning also needs ``--source-dir``. ASR / aggregate / metric only need
    the name (each result alias writes ``{alias}_asr_<name>.parquet``).

    ``--eval-name`` is the evaluation-set counterpart (no training dependency):
    ASR reads the registered eval Manifest; aggregate joins by id; metric
    scores vs ``gold_text`` and writes reports to
    ``datasets/stage3/reports/<eval-name>/``.
    """
    if source_dir is not None and source_name is None:
        raise typer.BadParameter("--source-dir requires --source-name")
    if source_name is not None and eval_name is not None:
        raise typer.BadParameter("--source-name and --eval-name are mutually exclusive")
    if asr_run is not None and source_name is None and eval_name is None:
        raise typer.BadParameter("--asr-run requires --source-name or --eval-name")
    if aggregate_base is not None and source_name is None:
        raise typer.BadParameter("--aggregate-base requires --source-name")
    if aggregate_base is not None and eval_name is not None:
        raise typer.BadParameter(
            "--aggregate-base is for multi_asr_aggregate / classify_external_gold; "
            "eval_aggregate always uses the eval set as the left table"
        )
    if asr_run is not None and transcript_key is not None and asr_run != transcript_key:
        raise typer.BadParameter("--asr-run and --transcript-key must match when both set")

    # 045 production master: ingest → VAD → parallel ASR∥DNSMOS → join → tags
    from audio_engine.core.production import (
        is_production_pipeline,
        run_production_pipeline,
    )

    if is_production_pipeline(config_path.resolve()):
        if resample is not None or pcm_sample_rate is not None or target_sample_rate is not None:
            raise typer.BadParameter(
                "production pipeline does not support --resample / --pcm-sample-rate / "
                "--target-sample-rate yet; run pipelines/audio_ingest.yaml instead"
            )
        if source_name is None:
            raise typer.BadParameter(
                "production pipeline requires --source-name "
                "(and --source-dir for a fresh ingest)"
            )
        if eval_name is not None:
            raise typer.BadParameter("production pipeline does not use --eval-name")
        if join_manifest:
            raise typer.BadParameter(
                "production pipeline manages ASR joins internally; "
                "do not pass --join-manifest"
            )
        try:
            result = run_production_pipeline(
                config_path.resolve(),
                source_name=source_name,
                source_dir=source_dir,
                runs_dir=runs_dir or Path("runs"),
                resume=resume,
                force=force,
                mock=mock,
                log=lambda msg: console.print(msg),
                tagging_config=str(dataset_config) if dataset_config else None,
            )
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from exc
        console.print(
            f"[green]OK[/green] Production pipeline '{config_path.stem}' finished"
        )
        console.print(f"  Status:   [cyan]{result.status}[/cyan]")
        console.print(f"  Run root: [cyan]{result.run_root}[/cyan]")
        console.print(
            f"  Evidence: [cyan]{result.paths.prepared_evidence}[/cyan]"
        )
        console.print(
            f"  Tagged:   [cyan]{result.paths.tagged_free_tags}[/cyan]"
        )
        if result.overlap_evidence:
            console.print(
                "  Parallel ASR∥DNSMOS wave: "
                f"[cyan]{result.overlap_evidence.get('wave_node_ids')}[/cyan]"
            )
        console.print(
            f"  Progress: audio-data pipeline progress \"{result.run_root}\" --follow"
        )
        return

    stage_paths = load_stage_paths(config_path.resolve())
    if stage_paths is not None:
        if no_sharding or skip_step or input_manifest or output_manifest:
            raise typer.BadParameter(
                "staged pipelines do not support --no-sharding / --skip-step / "
                "--input-manifest / --output-manifest; pass those on each stage YAML run"
            )
        if source_dir is not None:
            raise typer.BadParameter(
                "staged pipelines do not use --source-dir; pass --source-name only "
                "(input is cleaned_<name>.parquet/.jsonl)"
            )
        if resample is not None or pcm_sample_rate is not None or target_sample_rate is not None:
            raise typer.BadParameter(
                "staged pipelines do not support --resample / --pcm-sample-rate / "
                "--target-sample-rate; run pipelines/audio_ingest.yaml instead"
            )
        if join_manifest:
            raise typer.BadParameter(
                "staged pipelines do not support --join-manifest; "
                "run multi_asr_aggregate.yaml as a single pipeline instead"
            )
        if asr_run or aggregate_base or agreement_base or transcript_key or eval_name or eval_model:
            raise typer.BadParameter(
                "staged pipelines do not support --asr-run / --transcript-key / "
                "--aggregate-base / --agreement-base / --eval-name / --eval-model; "
                "run each YAML as a single pipeline instead"
            )
        root_data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        stage_name = str(root_data.get("name") or config_path.stem)
        if source_name is not None:
            try:
                validate_source_name(source_name)
            except ValueError as exc:
                raise typer.BadParameter(str(exc)) from exc
            stage_name = pipeline_run_name(stage_name, source_name)
        stage_runs_dir = runs_dir or Path(root_data.get("runs_dir") or RUNS_DIR)
        layout = root_data.get("source_name_layout")
        try:
            staged = run_staged_pipelines(
                stage_paths,
                name=stage_name,
                runs_dir=stage_runs_dir,
                resume=resume,
                force=force,
                mock=mock,
                execution_override=_execution_override(
                    workers, executor, max_in_flight, checkpoint_every
                ),
                source_name=source_name,
                source_name_layout=layout,
                log=lambda msg: console.print(msg),
            )
        except ShardedRunError as exc:
            console.print(f"[red]{exc}[/red]")
            console.print(f"  Logs: [cyan]{exc.run_root}[/cyan]")
            raise typer.Exit(code=1) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise typer.BadParameter(str(exc)) from exc

        console.print(f"[green]OK[/green] Staged pipeline '{stage_name}' finished")
        console.print(f"  Stages: {len(staged.stage_roots)}")
        if staged.final_manifest:
            console.print(f"  Output: [cyan]{staged.final_manifest}[/cyan]")
        console.print(f"  Run root: [cyan]{staged.run_root}[/cyan]")
        return

    cfg = PipelineConfig.from_yaml(config_path)
    cfg.force = force or cfg.force
    cfg.mock = mock or cfg.mock
    cfg.execution_override = _execution_override(workers, executor, max_in_flight, checkpoint_every)
    cfg.resume = resume or cfg.resume

    if _pipeline_needs_ingest_audio_params(cfg):
        try:
            ingest_rates = _apply_ingest_audio_params(
                cfg,
                source_dir=source_dir,
                pcm_sample_rate=pcm_sample_rate,
                resample=resample,
                target_sample_rate=target_sample_rate,
            )
        except typer.BadParameter:
            raise
        stats = ingest_rates.get("stats") or {}
        console.print(
            "  Ingest rates: resample="
            f"[cyan]{ingest_rates['resample']}[/cyan] "
            f"pcm_sample_rate=[cyan]{ingest_rates['pcm_sample_rate'] or '-'}[/cyan] "
            f"target_sample_rate=[cyan]{ingest_rates['target_sample_rate'] or '-'}[/cyan] "
            f"(pcm={stats.get('pcm_count', 0)} wav={stats.get('wav_count', 0)})"
        )
    elif resample is not None or pcm_sample_rate is not None or target_sample_rate is not None:
        raise typer.BadParameter(
            "--resample / --pcm-sample-rate / --target-sample-rate only apply to "
            "pipelines/audio_ingest.yaml"
        )

    cli_joins: list[dict] | None = None
    if join_manifest:
        try:
            name_for_join = source_name or eval_name
            cli_joins = []
            for item in join_manifest:
                parsed = parse_join_manifest_arg(item, name_for_join)
                parsed["path"] = str(resolve_existing_manifest(parsed["path"]))
                cli_joins.append(parsed)
        except (ValueError, FileNotFoundError) as exc:
            raise typer.BadParameter(str(exc)) from exc

    if eval_name is not None:
        try:
            validate_source_name(eval_name)
            overrides = apply_eval_name_to_single_pipeline(
                pipeline_name=cfg.name,
                steps=cfg.steps,
                eval_name=eval_name,
                join_manifests=cli_joins,
                asr_run=asr_run,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        cfg.source_dir = overrides["source_dir"]
        cfg.input_manifest = overrides["input_manifest"]
        cfg.source_id = overrides["source_id"]
        cfg.output_manifest = overrides["output_manifest"]
        if overrides.get("aggregate_manifests") is not None:
            _apply_aggregate_manifests(cfg, overrides["aggregate_manifests"])
        if overrides.get("asr_run"):
            _apply_asr_run_transcript_key(cfg, str(overrides["asr_run"]))
            cfg.name = pipeline_run_name(
                f"{cfg.name}_{overrides['asr_run']}", eval_name
            )
        else:
            cfg.name = pipeline_run_name(cfg.name, eval_name)
        _apply_eval_report_name(cfg, eval_name)
        console.print(f"  Eval name:   [cyan]{eval_name}[/cyan]")
        if overrides.get("asr_run"):
            console.print(f"  ASR run:     [cyan]{overrides['asr_run']}[/cyan]")
        if cfg.input_manifest:
            console.print(f"  Input:       [cyan]{cfg.input_manifest}[/cyan]")
        console.print(f"  Output:      [cyan]{cfg.output_manifest}[/cyan]")
        console.print(f"  Run name:    [cyan]{cfg.name}[/cyan]")
        if overrides.get("aggregate_manifests"):
            for item in overrides["aggregate_manifests"]:
                console.print(f"  Join:        [cyan]{item['model']}[/cyan] ← {item['path']}")
    elif source_name is not None:
        try:
            overrides = apply_source_name_to_single_pipeline(
                pipeline_name=cfg.name,
                steps=cfg.steps,
                source_name=source_name,
                source_dir=source_dir,
                join_manifests=cli_joins,
                asr_run=asr_run,
                aggregate_base=aggregate_base,
                input_manifest=input_manifest,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        cfg.source_dir = overrides["source_dir"]
        cfg.input_manifest = overrides["input_manifest"]
        cfg.source_id = overrides["source_id"]
        cfg.output_manifest = overrides["output_manifest"]
        if overrides.get("aggregate_manifests") is not None:
            _apply_aggregate_manifests(cfg, overrides["aggregate_manifests"])
        if overrides.get("dnsmos_manifest"):
            for step in cfg.steps:
                if step.operator == "quality.evidence_join":
                    step.params = {
                        **(step.params or {}),
                        "dnsmos_manifest": overrides["dnsmos_manifest"],
                    }
        if overrides.get("quality_sidecar_manifest"):
            # Legacy classify-only attach; new production chain never injects this.
            for step in cfg.steps:
                if step.operator == "quality.classify":
                    step.params = {
                        **(step.params or {}),
                        "quality_sidecar_manifest": overrides["quality_sidecar_manifest"],
                    }
        if overrides.get("warehouse_batch") or overrides.get("classified_manifest"):
            _apply_warehouse_source_overrides(cfg, overrides)
        if overrides.get("tagging_batch"):
            batch = str(overrides["tagging_batch"])
            summary_xlsx = overrides.get("summary_xlsx") or (
                f"data/exports/summary_multi_tag_v1_{batch}.xlsx"
            )
            for step in cfg.steps:
                if str(step.operator) != "quality.multi_tag_v1":
                    continue
                step.params = {
                    **(step.params or {}),
                    "batch_id": batch,
                    "summary_xlsx": str(summary_xlsx_path or summary_xlsx),
                    "output_manifest": str(output_manifest or overrides["output_manifest"]),
                }
        if overrides.get("asr_run"):
            _apply_asr_run_transcript_key(cfg, str(overrides["asr_run"]))
            cfg.name = pipeline_run_name(
                f"{cfg.name}_{overrides['asr_run']}", source_name
            )
        else:
            cfg.name = pipeline_run_name(cfg.name, source_name)
        if overrides.get("aggregate_base") and aggregate_base is None:
            # Preserve rewrite default (e.g. classify_external_gold → qwen)
            aggregate_base = str(overrides["aggregate_base"])
        console.print(f"  Source name: [cyan]{source_name}[/cyan]")
        if overrides.get("asr_run"):
            console.print(f"  ASR run:     [cyan]{overrides['asr_run']}[/cyan]")
        if overrides.get("aggregate_base"):
            console.print(f"  Agg base:    [cyan]{overrides['aggregate_base']}[/cyan]")
        if overrides.get("quality_sidecar_manifest"):
            console.print(
                f"  Quality:     [cyan]{overrides['quality_sidecar_manifest']}[/cyan]"
            )
        if overrides.get("warehouse_batch"):
            console.print(f"  Warehouse:   batch=[cyan]{overrides['warehouse_batch']}[/cyan]")
        if overrides.get("classified_manifest"):
            console.print(
                f"  Classified:  [cyan]{overrides['classified_manifest']}[/cyan]"
            )
        if cfg.source_dir:
            console.print(f"  Source dir:  [cyan]{cfg.source_dir}[/cyan]")
        if cfg.input_manifest:
            console.print(f"  Input:       [cyan]{cfg.input_manifest}[/cyan]")
        console.print(f"  Output:      [cyan]{cfg.output_manifest}[/cyan]")
        console.print(f"  Run name:    [cyan]{cfg.name}[/cyan]")
        if overrides.get("aggregate_manifests"):
            for item in overrides["aggregate_manifests"]:
                console.print(f"  Join:        [cyan]{item['model']}[/cyan] ← {item['path']}")
    elif cli_joins is not None:
        _apply_aggregate_manifests(cfg, cli_joins)
        for item in cli_joins:
            console.print(f"  Join:        [cyan]{item['model']}[/cyan] ← {item['path']}")
        if asr_run is not None:
            raise typer.BadParameter("--asr-run requires --source-name or --eval-name")
        if aggregate_base is not None:
            raise typer.BadParameter("--aggregate-base requires --source-name")
    elif asr_run is not None or aggregate_base is not None:
        raise typer.BadParameter(
            "--asr-run / --aggregate-base require --source-name or --eval-name"
        )

    if agreement_base is not None:
        try:
            _apply_agreement_base(cfg, agreement_base)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        console.print(f"  Agree base:  [cyan]{validate_asr_run(agreement_base)}[/cyan]")

    if eval_model:
        try:
            _apply_eval_models(cfg, list(eval_model))
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        console.print(
            "  Eval models: [cyan]"
            + ", ".join(validate_asr_run(item) for item in eval_model)
            + "[/cyan]"
        )

    # External-gold path: inject xlsx + optional compare_model for classify.
    effective_compare = compare_model or aggregate_base
    if (
        external_gold is not None
        or label_col
        or id_col
        or compare_model
        or any(step.operator == "quality.inject_external_gold" for step in cfg.steps)
    ):
        try:
            _apply_external_gold(
                cfg,
                xlsx_path=external_gold,
                label_col=label_col,
                id_col=id_col,
                compare_model=effective_compare,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        if external_gold is not None:
            console.print(f"  Ext gold:    [cyan]{external_gold.resolve()}[/cyan]")
        if effective_compare and any(
            step.operator == "quality.classify" for step in cfg.steps
        ):
            console.print(f"  Compare:     [cyan]{validate_asr_run(effective_compare)}[/cyan]")

    # Shard workers pass --transcript-key without --asr-run/--source-name.
    if transcript_key is not None and asr_run is None:
        try:
            _apply_asr_run_transcript_key(cfg, transcript_key)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        console.print(f"  Transcript:  [cyan]{validate_asr_run(transcript_key)}[/cyan]")

    if dataset_config is not None:
        try:
            _apply_pipeline_config(cfg, dataset_config)
        except typer.BadParameter:
            raise
        except Exception as exc:  # noqa: BLE001
            raise typer.BadParameter(str(exc)) from exc
        console.print(f"  Config:      [cyan]{dataset_config.resolve()}[/cyan]")
        # Refresh warehouse pack path if --config changed revision after --source-name.
        for step in cfg.steps:
            if str(step.operator) != "quality.warehouse_export_annotation":
                continue
            params = dict(step.params or {})
            batch = str(params.get("batch") or "").strip()
            revision = str(params.get("revision") or "r1").strip() or "r1"
            if batch and (
                not params.get("output")
                or str(params.get("output")).endswith("/pack")
                or "/warehouse/" in str(params.get("output") or "")
            ):
                params["output"] = (
                    f"datasets/stage1/review/warehouse/{batch}/{revision}/pack"
                )
                step.params = params

    if input_manifest is not None:
        cfg.input_manifest = str(input_manifest)
        cfg.source_dir = None  # an explicit manifest replaces directory scanning
    if output_manifest is not None:
        cfg.output_manifest = str(output_manifest)
    if runs_dir is not None:
        cfg.runs_dir = runs_dir
    if skip_step:
        skipped = set(skip_step)
        kept = [s for s in cfg.steps if s.name not in skipped and s.operator not in skipped]
        if len(kept) != len(cfg.steps):
            console.print(f"  Skipping steps: {', '.join(sorted(skipped))}")
        cfg.steps = kept
    if no_sharding:
        cfg.sharding = None

    # 047: bind batch / speed_factor / product root for pitch-preserving tempo.
    has_tempo = any(str(step.operator) == "augmentation.tempo" for step in cfg.steps)
    if has_tempo or str(cfg.name).lower() in {
        "augment_batch_speed",
        "augment_tempo",
        "tempo_augment_batch",
    }:
        from audio_engine.core.augmentation.cli_bind import bind_tempo_pipeline

        try:
            tempo_bind = bind_tempo_pipeline(
                cfg,
                source_batch=source_name
                or next(
                    (
                        str(s.params.get("source_batch") or "")
                        for s in cfg.steps
                        if str(s.operator) == "augmentation.tempo"
                    ),
                    None,
                )
                or None,
                speed_factor_cli=speed_factor,
                input_manifest_override=cfg.input_manifest,
                mock=cfg.mock,
                defer_publish=True if cfg.sharding is not None else None,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        console.print(f"  Tempo batch: [cyan]{tempo_bind['source_batch']}[/cyan]")
        console.print(f"  Speed factor:[cyan]{tempo_bind['speed_factor']}[/cyan] (preserve pitch)")
        console.print(f"  Backend:     [cyan]{tempo_bind['backend']}@{tempo_bind['ffmpeg_version']}[/cyan]")
        console.print(f"  Filter:      [cyan]{tempo_bind['filter_graph']}[/cyan]")
        console.print(f"  Input key:   [cyan]{tempo_bind['input_audio_key']}[/cyan]")
        console.print(
            "  Concurrency: "
            f"workers={tempo_bind['workers']} max_in_flight={tempo_bind['max_in_flight']} "
            f"backend_threads={tempo_bind['backend_threads']}"
        )
        console.print(f"  Product:     [cyan]{tempo_bind['product_root']}[/cyan]")
        console.print(f"  Input:       [cyan]{tempo_bind['input_manifest']}[/cyan]")
        console.print(f"  Output:      [cyan]{cfg.output_manifest}[/cyan]")

    if cfg.sharding is not None:
        try:
            result = run_sharded_pipeline(
                cfg,
                config_path=config_path.resolve(),
                run_root=Path(cfg.resume) if cfg.resume else None,
                log=lambda msg: console.print(msg, markup=False),
                transcript_key=_first_asr_transcript_key(cfg),
                speed_factor=speed_factor
                if speed_factor is not None
                else next(
                    (
                        float(s.params["speed_factor"])
                        for s in cfg.steps
                        if str(s.operator) == "augmentation.tempo"
                        and s.params.get("speed_factor") is not None
                    ),
                    None,
                ),
            )
        except ShardedRunError as exc:
            console.print(f"[red]{exc}[/red]")
            console.print(f"  Logs: [cyan]{exc.run_root}[/cyan]")
            raise typer.Exit(code=1) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise typer.BadParameter(str(exc)) from exc

        report = result.merge_report
        console.print(f"[green]OK[/green] Sharded pipeline '{cfg.name}' finished")
        console.print(
            f"  Shards: {result.shard_count}, Samples: {report.get('total_out', len(result.manifest))}"
        )
        console.print(f"  Output: [cyan]{cfg.output_manifest}[/cyan]")
        console.print(f"  Run root: [cyan]{result.run_root}[/cyan]")
        return

    runner = PipelineRunner(cfg)
    try:
        result = runner.run()
    except Exception as exc:
        from audio_engine.core.augmentation.publish import AugmentBatchIncomplete

        if isinstance(exc, AugmentBatchIncomplete) or isinstance(
            getattr(exc, "__cause__", None), AugmentBatchIncomplete
        ):
            console.print(f"[red]{exc}[/red]")
            console.print(f"  Run dir: [cyan]{runner.run_dir}[/cyan]")
            raise typer.Exit(code=1) from exc
        raise

    if cfg.output_manifest:
        out = Path(cfg.output_manifest)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Tempo already published a formal ordered manifest; avoid unsorted overwrite.
        if has_tempo and out.is_file():
            console.print(f"  Output: [cyan]{out}[/cyan] (tempo formal)")
        else:
            result.save(out)
            result.save(out.with_suffix(".jsonl"))
            console.print(f"  Output: [cyan]{out}[/cyan]")
        _register_output(
            out,
            pipeline=cfg.name,
            run_dir=runner.run_dir,
            catalog_dir=cfg.catalog_dir,
            sample_count=len(result),
            config_digest=cfg.digest(),
        )
    elif cfg.input_manifest and not Path(cfg.input_manifest).is_absolute():
        # Save back to input manifest only when no dedicated output is configured
        try:
            resolved = Manifest.resolve_path(cfg.input_manifest)
            result.save(resolved)
            result.save(resolved.with_suffix(".jsonl"))
        except FileNotFoundError:
            pass

    m = runner.metrics.to_dict()
    console.print(f"[green]OK[/green] Pipeline '{cfg.name}' finished")
    console.print(f"  Total: {m['total']}, Processed: {m['processed']}, Failed: {m['failed']}")
    console.print(f"  Run dir: [cyan]{runner.run_dir}[/cyan]")


artifact_app = typer.Typer(help="Immutable artifact catalog commands")
app.add_typer(artifact_app, name="artifact")


@artifact_app.command("register")
def artifact_register(
    path: Path = typer.Argument(..., help="Existing artifact file"),
    kind: str = typer.Option("manifest", "--kind", help="Artifact kind"),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    """Register an existing file without changing or copying its payload."""
    try:
        record = ArtifactCatalog(catalog_dir).register_file(path, kind=kind)  # type: ignore[arg-type]
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"[green]OK[/green] registered [cyan]{record.artifact_id}[/cyan]")
    console.print(f"  URI: {record.uri}")
    console.print(f"  SHA256: {record.sha256}")


@artifact_app.command("register-asr-run")
def artifact_register_asr_run(
    manifest_path: Path = typer.Argument(...),
    identity_path: Path = typer.Option(..., "--identity", help="Actual run identity YAML; never inferred from alias"),
    audio_base: Path = typer.Option(..., "--audio-base", help="Complete original audio snapshot manifest"),
    output_identity: Path = typer.Option(..., "--output-identity"),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    """Register existing ASR output with supplied execution provenance for attach_asr_v3."""
    from dataclasses import asdict
    from audio_engine.core.catalog import ProducerRecord
    from audio_engine.core.selection_v3.config import RunIdentity
    from audio_engine.core.selection_v3.input_contract import original_audio_sha256, validate_base_snapshot, align_run_manifest
    from audio_engine.core.dataset_v3.audit_plan import digest_payload
    raw = yaml.safe_load(identity_path.read_text(encoding="utf-8")) or {}
    identity = RunIdentity.from_dict(raw)
    if not identity.execution_id or not all((identity.model_checkpoint_digest, identity.decode_config_digest,
                                            identity.prompt_digest, identity.created_at)):
        raise typer.BadParameter("actual execution_id/checkpoint/decode/prompt digests/created_at are required")
    base = list(Manifest.load(audio_base))
    indexed = validate_base_snapshot(base)
    if not indexed or any(not original_audio_sha256(s) for s in base):
        raise typer.BadParameter("audio base requires nonempty IDs and original hashes")
    audio_digest = digest_payload({s.id: original_audio_sha256(s) for s in sorted(base, key=lambda s: s.id)})
    if identity.input_audio_digest and identity.input_audio_digest != audio_digest:
        raise typer.BadParameter("declared input_audio_digest differs from audio base")
    identity.input_audio_digest = audio_digest
    incoming = list(Manifest.load(manifest_path))
    alignment = align_run_manifest(indexed, incoming, transcript_key=identity.transcript_key,
                                   path=str(manifest_path), id_policy="left")
    if alignment["original_audio_sha256_unchecked"] or alignment["extra_ids"]:
        raise typer.BadParameter("ASR output has missing hashes or unknown source IDs")
    metadata = {"run_identity": {k: v for k, v in asdict(identity).items() if k != "artifact_id"}}
    record = ArtifactCatalog(catalog_dir).register_file(manifest_path, kind="manifest",
        producer=ProducerRecord(pipeline="asr_external_execution", run_id=identity.execution_id), metadata=metadata)
    identity.artifact_id = record.artifact_id
    payload = yaml.safe_dump(asdict(identity), allow_unicode=True, sort_keys=False)
    if output_identity.exists() and output_identity.read_text(encoding="utf-8") != payload:
        raise typer.BadParameter("output identity already exists with different content")
    output_identity.parent.mkdir(parents=True, exist_ok=True)
    output_identity.write_text(payload, encoding="utf-8")
    console.print(f"Registered ASR artifact: {record.artifact_id}; identity: {output_identity}")


@artifact_app.command("list")
def artifact_list(
    kind: Optional[str] = typer.Option(None, "--kind", help="Filter by artifact kind"),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    """List catalog records newest first."""
    try:
        records = ArtifactCatalog(catalog_dir).list(kind=kind)  # type: ignore[arg-type]
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    table = Table(title="Artifact Catalog")
    table.add_column("Artifact ID", style="cyan")
    table.add_column("Kind")
    table.add_column("Created (UTC)")
    table.add_column("Pipeline")
    table.add_column("URI")
    for record in records:
        table.add_row(
            record.artifact_id,
            record.kind,
            record.created_at,
            record.producer.pipeline or "-",
            record.uri,
        )
    console.print(table)


@artifact_app.command("show")
def artifact_show(
    artifact_id: str = typer.Argument(...),
    verify: bool = typer.Option(False, "--verify", help="Re-hash payload and verify immutability"),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    """Print a record; --verify also detects missing or modified payloads."""
    try:
        record = ArtifactCatalog(catalog_dir).get(artifact_id, verify=verify)
    except (KeyError, FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print_json(data=record.model_dump(mode="json"))


@artifact_app.command("path")
def artifact_path(
    artifact_id: str = typer.Argument(...),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    """Resolve an artifact id to the immutable payload location."""
    try:
        record = ArtifactCatalog(catalog_dir).get(artifact_id, verify=True)
    except (KeyError, FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(record.uri)


release_app = typer.Typer(help="Immutable dataset release commands")
app.add_typer(release_app, name="release")


@release_app.command("create")
def release_create(
    release_id: str = typer.Option(..., "--id"),
    source: str = typer.Option(..., "--source", help="Source manifest artifact id"),
    train: str = typer.Option(..., "--train", help="Train manifest artifact id"),
    dev: str = typer.Option(..., "--dev", help="Dev manifest artifact id"),
    test: str = typer.Option(..., "--test", help="Test manifest artifact id"),
    policy_version: str = typer.Option(..., "--policy-version"),
    normalization_version: str = typer.Option(..., "--normalization-version"),
    gold_revision: str = typer.Option(..., "--gold-revision"),
    split_seed: int = typer.Option(..., "--split-seed"),
    group_key: str = typer.Option(..., "--group-key"),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    """Freeze existing manifest artifacts as one reproducible dataset release."""
    catalog = ArtifactCatalog(catalog_dir)
    outputs = {"train": train, "dev": dev, "test": test}
    try:
        counts = {
            split: int(catalog.get(artifact_id, verify=True).metadata.get("sample_count", 0))
            for split, artifact_id in outputs.items()
        }
        release = catalog.put_release(
            DatasetRelease(
                release_id=release_id,
                source_artifact_id=source,
                outputs=outputs,
                policy_version=policy_version,
                normalization_version=normalization_version,
                gold_revision=gold_revision,
                split_seed=split_seed,
                group_key=group_key,
                counts=counts,
                git_commit=current_git_commit(),
            )
        )
    except (KeyError, FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"[green]OK[/green] frozen dataset release [cyan]{release.release_id}[/cyan]")


@release_app.command("show")
def release_show(
    release_id: str,
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    try:
        release = ArtifactCatalog(catalog_dir).get_release(release_id)
    except KeyError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print_json(data=release.model_dump(mode="json"))


@release_app.command("path")
def release_path(
    release_id: str,
    split: str = typer.Option(
        "test",
        "--split",
        help="train/dev/test/holdout 或 v3: eval_core/eval_random/excluded",
    ),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    """Resolve one frozen release split to its verified Manifest path."""
    try:
        catalog = ArtifactCatalog(catalog_dir)
        release = catalog.get_release(release_id)
        if split not in release.outputs:
            raise ValueError(f"release {release_id} has no split: {split}")
        record = catalog.get(release.outputs[split], verify=True)
    except (KeyError, FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(record.uri)


@release_app.command("build")
def release_build(
    dataset: str = typer.Argument(..., help="Reviewed manifest path/name/artifact id"),
    release_id: str = typer.Option(..., "--id"),
    policy_version: str = typer.Option(..., "--policy-version"),
    normalization_version: str = typer.Option(..., "--normalization-version"),
    gold_revision: str = typer.Option(..., "--gold-revision"),
    group_key: str = typer.Option("speaker_id", "--group-key"),
    split_seed: int = typer.Option(42, "--split-seed"),
    train_ratio: float = typer.Option(0.8, "--train-ratio"),
    dev_ratio: float = typer.Option(0.1, "--dev-ratio"),
    test_ratio: float = typer.Option(0.1, "--test-ratio"),
    stratify_key: Optional[str] = typer.Option("classification_bucket", "--stratify-key"),
    allow_unresolved_review: bool = typer.Option(
        False,
        "--allow-unresolved-review",
        help="Skip pending review_queue/hardcase; freeze only auto_accepted/human_accepted gold",
    ),
    output_dir: Path = typer.Option(Path("data/releases"), "--output-dir"),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    """Validate reviewed Gold, split by group, register outputs and freeze a release.

    Legacy v1/v2 path: mixes accepted non-empty gold then ratio-splits train/dev/test.
    For dataset_policy_v3 (eval_core / eval_random / train quotas / leakage gates), use::

        audio-data pipeline run pipelines/build_dataset_v3.yaml \\
          --config configs/datasets/zh_asr_v3.yaml
    """
    catalog = ArtifactCatalog(catalog_dir)
    if dataset.startswith("manifest_"):
        try:
            source_record = catalog.get(dataset, verify=True)
        except (KeyError, FileNotFoundError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        source_path = Path(source_record.uri)
    else:
        source_path = _resolve_dataset(dataset)
    full_manifest = Manifest.load(source_path)
    pending_types = {
        "review_queue",
        "qwen_missing",
        "hardcase",
        "hallucination",
        "semantic_inversion",
    }
    unresolved = [
        sample.id
        for sample in full_manifest
        if sample.labels.get("annotation_state")
        not in {"human_accepted", "auto_accepted", "rejected"}
        and (
            sample.labels.get("decision") in {"model_review", "manual_review"}
            or sample.labels.get("classification_bucket") in pending_types
            or (
                sample.labels.get("classification_bucket") == "voicemail"
                and sample.labels.get("decision") != "auto_accept"
            )
        )
    ]
    if unresolved and not allow_unresolved_review:
        raise typer.BadParameter(
            f"release contains {len(unresolved)} unresolved review samples: {unresolved[:10]}"
        )
    if unresolved and allow_unresolved_review:
        console.print(
            f"[yellow]WARN[/yellow] skipping {len(unresolved)} unresolved review samples "
            "(--allow-unresolved-review)"
        )
    accepted = [
        sample
        for sample in full_manifest
        if sample.labels.get("annotation_state") in {"human_accepted", "auto_accepted"}
    ]
    # 061 hard exclusion: multi_speaker / exclude_from_training never enter train/dev/test,
    # regardless of annotation_state or any leftover gold_text/label (checked before gold).
    from audio_engine.core import human_category as hc

    excluded_061 = [s for s in accepted if hc.training_exclusion_reasons(s.labels)]
    eligible = [s for s in accepted if not hc.training_exclusion_reasons(s.labels)]
    if excluded_061:
        console.print(
            f"[yellow]WARN[/yellow] 061 training exclusion: dropped {len(excluded_061)} "
            f"multi_speaker/exclude_from_training samples: {[s.id for s in excluded_061][:10]}"
        )
    invalid_gold = [
        sample.id for sample in eligible if not str(sample.labels.get("gold_text") or "").strip()
    ]
    if invalid_gold:
        raise typer.BadParameter(
            f"release contains {len(invalid_gold)} accepted samples without Gold: {invalid_gold[:10]}"
        )
    if not eligible:
        raise typer.BadParameter("release has no accepted Gold samples")
    manifest = Manifest(eligible)
    if not dataset.startswith("manifest_"):
        source_record = catalog.register_file(
            source_path, kind="manifest", metadata={"sample_count": len(full_manifest)}
        )
    ratios = {"train": train_ratio, "dev": dev_ratio, "test": test_ratio}
    try:
        split_samples = OperatorRegistry.get("quality.split_dataset").run(
            manifest.samples,
            OperatorConfig(
                params={
                    "group_key": group_key,
                    "stratify_key": stratify_key,
                    "seed": split_seed,
                    "ratios": ratios,
                }
            ),
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    release_dir = output_dir / release_id
    run_dir = RUNS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_release_{release_id}"
    outputs: dict[str, str] = {}
    counts: dict[str, int] = {}
    excluded_061_ids = {s.id for s in excluded_061}
    for split in ("train", "dev", "test"):
        subset = Manifest([sample for sample in split_samples if sample.labels["split"] == split])
        # 061 identity assertion before writing any training artefact
        leaked = {s.id for s in subset} & excluded_061_ids
        if leaked or any(hc.training_exclusion_reasons(s.labels) for s in subset):
            raise typer.BadParameter(
                f"release {split} split contains 061-excluded samples: {sorted(leaked)[:10]}"
            )
        path = release_dir / f"{split}.parquet"
        subset.save(path)
        subset.save(path.with_suffix(".jsonl"))
        record = register_manifest_output(
            path,
            catalog_dir=catalog_dir,
            pipeline="release.build",
            run_dir=run_dir / split,
            sample_count=len(subset),
        )
        outputs[split] = record.artifact_id
        counts[split] = len(subset)
    release = catalog.put_release(
        DatasetRelease(
            release_id=release_id,
            source_artifact_id=source_record.artifact_id,
            outputs=outputs,
            policy_version=policy_version,
            normalization_version=normalization_version,
            gold_revision=gold_revision,
            split_seed=split_seed,
            group_key=group_key,
            counts=counts,
            git_commit=current_git_commit(),
        )
    )
    console.print(f"[green]OK[/green] built release [cyan]{release.release_id}[/cyan]")
    console.print(f"  Counts: {counts}")


model_app = typer.Typer(help="Trained model registry commands")
app.add_typer(model_app, name="model")


@model_app.command("register")
def model_register(
    model_id: str = typer.Option(..., "--id"),
    base_model: str = typer.Option(..., "--base-model"),
    release_id: str = typer.Option(..., "--release"),
    recipe: str = typer.Option(..., "--recipe"),
    checkpoint: Path = typer.Option(..., "--checkpoint"),
    status: str = typer.Option("ready", "--status"),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    if not checkpoint.exists():
        raise typer.BadParameter(f"checkpoint does not exist: {checkpoint}")
    try:
        model = ArtifactCatalog(catalog_dir).put_model(
            ModelVersion(
                model_id=model_id,
                base_model=base_model,
                training_release_id=release_id,
                training_recipe=recipe,
                checkpoint_uri=str(checkpoint.resolve()),
                status=status,  # type: ignore[arg-type]
                git_commit=current_git_commit(),
            )
        )
    except (KeyError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"[green]OK[/green] registered model [cyan]{model.model_id}[/cyan]")


@model_app.command("show")
def model_show(
    model_id: str,
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    try:
        model = ArtifactCatalog(catalog_dir).get_model(model_id)
    except KeyError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print_json(data=model.model_dump(mode="json"))


training_app = typer.Typer(help="External training framework adapter")
app.add_typer(training_app, name="training")


@training_app.command("run")
def training_run(
    release_id: str = typer.Option(..., "--release"),
    recipe: Path = typer.Option(..., "--recipe"),
    command: str = typer.Option(..., "--command", help="Trainer command, executed without a shell"),
    checkpoint: Path = typer.Option(..., "--checkpoint"),
    model_id: str = typer.Option(..., "--model-id"),
    base_model: str = typer.Option(..., "--base-model"),
    jobs_dir: Path = typer.Option(Path("runs/training"), "--jobs-dir"),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    """Run an external trainer and register its checkpoint on verified success."""
    try:
        job, model = run_training_job(
            catalog=ArtifactCatalog(catalog_dir),
            jobs_dir=jobs_dir,
            release_id=release_id,
            recipe=recipe,
            command=command,
            checkpoint=checkpoint,
            model_id=model_id,
            base_model=base_model,
        )
    except (KeyError, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"[green]OK[/green] training job [cyan]{job.job_id}[/cyan] succeeded")
    console.print(f"  Model: [cyan]{model.model_id}[/cyan]")
    console.print(f"  Checkpoint: {model.checkpoint_uri}")


review_app = typer.Typer(help="Human review queue import/export")
app.add_typer(review_app, name="review")


@review_app.command("export")
def review_export(
    dataset: str = typer.Argument(...),
    output: Path = typer.Option(..., "--output", "-o"),
    bucket: Optional[list[str]] = typer.Option(
        None,
        "--bucket",
        help=(
            "v1 bucket to review; repeatable "
            "(default: model_missing/hardcase/semantic_* / possible_vad_miss/...)"
        ),
    ),
    revision: str = typer.Option(..., "--revision"),
    protocol: str = typer.Option(
        "v1",
        "--protocol",
        help="v1=legacy bucket export; v3=annotation_v3 blind/dual-review packs",
    ),
    view: str = typer.Option(
        "blind",
        "--view",
        help="v3 view: blind | candidate_check | second_review | adjudication | spot_check",
    ),
    priority: Optional[list[str]] = typer.Option(
        None,
        "--priority",
        help="v3 review_priority filter; repeatable (default: P0 P1 P2)",
    ),
    queue: Optional[list[str]] = typer.Option(
        None,
        "--queue",
        help="v3 review_queue filter; repeatable (e.g. manual_review, pseudo_audit)",
    ),
    limit: Optional[int] = typer.Option(
        None,
        "--limit",
        help="v3 max samples in this batch (remainder stays in pool)",
    ),
    annotation_config: Path = typer.Option(
        Path("configs/annotation/zh_asr_v3.yaml"),
        "--annotation-config",
        help="v3 annotation policy YAML",
    ),
    fmt: str = typer.Option(
        "xlsx",
        "--format",
        help="v3 package format: xlsx | jsonl | both",
    ),
) -> None:
    """Export a human review package.

    v1 keeps legacy bucket + model text columns. v3 exports blind packs by default
    (no model answers); use --view candidate_check for a separate anonymous check view.
    """
    dataset_path = _resolve_dataset(dataset)
    manifest = Manifest.load(dataset_path)
    if protocol == "v1":
        buckets = bucket or list(_DEFAULT_REVIEW_BUCKETS)
        queue_id = _review_queue_id(dataset_path, buckets, revision)
        rows = []
        for sample in manifest:
            if sample.labels.get("classification_bucket") not in buckets:
                continue
            row = {
                "sample_id": sample.id,
                "sha256": sample.sha256,
                "queue_id": queue_id,
                "review_revision": revision,
                "source_path": sample.source_path,
                "decision": "",
                "gold_text": "",
                "reason": "",
            }
            row.update(
                {f"{key}_text": sample.get_transcript_text(key) for key in sample.transcripts}
            )
            rows.append(row)
        output.parent.mkdir(parents=True, exist_ok=True)
        import pandas as pd

        pd.DataFrame(rows).to_excel(output, index=False)
        console.print(
            f"[green]OK[/green] exported {len(rows)} review rows to [cyan]{output}[/cyan]"
        )
        return

    if protocol != "v3":
        raise typer.BadParameter(f"unsupported protocol: {protocol!r} (use v1 or v3)")

    from audio_engine.core.annotation_v3 import AnnotationConfig, build_export_rows, write_review_package
    from audio_engine.core.annotation_v3.types import VIEWS

    if view not in VIEWS:
        raise typer.BadParameter(f"invalid --view {view!r}; expected one of {sorted(VIEWS)}")
    cfg = AnnotationConfig.load(annotation_config)
    priorities = priority or ["P0", "P1", "P2"]
    qid, rows, meta = build_export_rows(
        list(manifest),
        config=cfg,
        dataset_path=str(dataset_path.resolve()),
        revision=revision,
        view=view,
        priorities=priorities,
        queues=queue,
        limit=limit,
    )
    written = write_review_package(rows, meta, output, fmt=fmt)
    console.print(
        f"[green]OK[/green] exported {len(rows)} v3/{view} rows "
        f"(queue={qid}) → {[str(p) for p in written]}"
    )

@review_app.command("export-gold")
def review_export_gold(
    dataset: str = typer.Argument(..., help="Classified manifest path/name/artifact id"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="XLSX path; includes a filled label column (= gold_text)",
    ),
    output_manifest: Optional[Path] = typer.Option(
        None,
        "--output-manifest",
        help="Optional gold-only parquet/jsonl for evaluation / release input",
    ),
    bucket: Optional[list[str]] = typer.Option(
        None,
        "--bucket",
        help="Bucket to collect; repeatable (default: auto_gold + consensus_gold + pseudo_gold_high)",
    ),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    """Export auto-accepted gold / pseudo-gold with label column.

    Note: ``pseudo_gold_*`` is for training candidates / debug — formal eval
    register rejects it unless ``--allow-pseudo-gold``.
    """
    dataset_path = _resolve_dataset(dataset)
    manifest = Manifest.load(dataset_path)
    buckets = bucket or list(_DEFAULT_GOLD_BUCKETS)
    gold_samples = []
    rows = []
    missing_gold: list[str] = []
    for sample in manifest:
        if sample.labels.get("classification_bucket") not in buckets:
            continue
        # Only export auto-accepted (or legacy rows without decision).
        decision = str(sample.labels.get("decision") or "").strip()
        if decision and decision not in {"auto_accept", ""}:
            continue
        gold_text = str(sample.labels.get("gold_text") or sample.labels.get("label") or "").strip()
        if not gold_text:
            missing_gold.append(sample.id)
            continue
        copied = sample.model_copy(deep=True)
        copied.labels["gold_text"] = gold_text
        copied.labels["label"] = gold_text
        if not copied.labels.get("annotation_state"):
            copied.labels["annotation_state"] = "auto_accepted"
        gold_samples.append(copied)
        row = {
            "sample_id": sample.id,
            "sha256": sample.sha256,
            "source_path": sample.source_path,
            "classification_bucket": sample.labels.get("classification_bucket", ""),
            "classification_reason": ",".join(
                str(code) for code in (sample.labels.get("classification_reason_codes") or [])
            ),
            "label": gold_text,
            "gold_text": gold_text,
            "gold_source": sample.labels.get("gold_source", ""),
            "annotation_state": copied.labels.get("annotation_state", ""),
            "selection_policy_version": sample.labels.get("selection_policy_version", ""),
        }
        row.update({f"{key}_text": sample.get_transcript_text(key) for key in sample.transcripts})
        rows.append(row)
    if missing_gold:
        raise typer.BadParameter(
            f"{len(missing_gold)} samples in {buckets} missing gold/label: {missing_gold[:10]}"
        )
    if not rows:
        raise typer.BadParameter(f"no samples found in buckets {buckets}")

    output.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    pd.DataFrame(rows).to_excel(output, index=False)
    console.print(f"[green]OK[/green] exported {len(rows)} gold rows to [cyan]{output}[/cyan]")

    if output_manifest is not None:
        gold_manifest = Manifest(gold_samples)
        output_manifest.parent.mkdir(parents=True, exist_ok=True)
        gold_manifest.save(output_manifest)
        gold_manifest.save(output_manifest.with_suffix(".jsonl"))
        run_dir = RUNS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_export_gold"
        record = register_manifest_output(
            output_manifest,
            catalog_dir=catalog_dir,
            pipeline="review.export_gold",
            run_dir=run_dir,
            sample_count=len(gold_manifest),
        )
        console.print(
            f"[green]OK[/green] wrote gold Manifest [cyan]{output_manifest}[/cyan] "
            f"({len(gold_manifest)} samples)"
        )
        console.print(f"  Artifact: [cyan]{record.artifact_id}[/cyan]")


@review_app.command("import")
def review_import(
    dataset: str = typer.Argument(...),
    review_file: Path = typer.Option(..., "--input"),
    output: Path = typer.Option(..., "--output", "-o"),
    expected_revision: str = typer.Option(..., "--revision"),
    bucket: Optional[list[str]] = typer.Option(
        None, "--bucket", help="v1 bucket included by export; repeatable"
    ),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
    protocol: str = typer.Option(
        "v1",
        "--protocol",
        help="v1=legacy accepted/rejected; v3=annotation_v3 dual-review state machine",
    ),
    review_pass: str = typer.Option(
        "first",
        "--pass",
        help="v3 pass: first | second | adjudication | spot_check",
    ),
    actor_id: str = typer.Option(
        "",
        "--actor-id",
        help="v3 annotator/reviewer/adjudicator id (required for completed rows)",
    ),
    queue_id: Optional[str] = typer.Option(
        None,
        "--queue-id",
        help="v3 expected queue_id (default: read from package meta or first row)",
    ),
    annotation_config: Path = typer.Option(
        Path("configs/annotation/zh_asr_v3.yaml"),
        "--annotation-config",
        help="v3 annotation policy YAML",
    ),
    allow_issues: bool = typer.Option(
        False,
        "--allow-issues",
        help="v3: write output even when blocking validation issues exist (still reports them)",
    ),
    batch: Optional[str] = typer.Option(
        None,
        "--batch",
        help="033 warehouse pack: expected batch id (validated against package warehouse_binding)",
    ),
    categories_config: Path = typer.Option(
        Path("configs/warehouse/categories_five_class_v2_2.yaml"),
        "--categories-config",
        help="033: allowed reviewed_category values (extensible YAML list)",
    ),
) -> None:
    """Import human review decisions.

    v3: empty gold ``__EMPTY__`` / JSON null vs ``__NULL__``; first pass alone cannot
    promote dual-required samples to gold; same person cannot self-review.
    Warehouse packs (033): also validate batch binding and apply reviewed_category.
    """
    import pandas as pd

    dataset_path = _resolve_dataset(dataset)
    manifest = Manifest.load(dataset_path)

    if protocol == "v1":
        frame = pd.read_excel(review_file, dtype=str).fillna("")
        required = {
            "sample_id",
            "sha256",
            "queue_id",
            "review_revision",
            "decision",
            "gold_text",
            "reason",
        }
        missing = required - set(frame.columns)
        if missing:
            raise typer.BadParameter(f"review file missing columns: {sorted(missing)}")
        if frame["sample_id"].duplicated().any():
            raise typer.BadParameter("review file contains duplicate sample_id")
        buckets = bucket or list(_DEFAULT_REVIEW_BUCKETS)
        expected_queue_id = _review_queue_id(dataset_path, buckets, expected_revision)
        if set(frame["queue_id"]) != {expected_queue_id}:
            raise typer.BadParameter(f"review queue identity mismatch: expected {expected_queue_id}")
        indexed = {sample.id: sample.model_copy(deep=True) for sample in manifest}
        for row in frame.to_dict(orient="records"):
            sample_id = str(row["sample_id"])
            if sample_id not in indexed:
                raise typer.BadParameter(f"unknown review sample_id: {sample_id}")
            sample = indexed[sample_id]
            if str(row["sha256"]) != sample.sha256:
                raise typer.BadParameter(f"audio hash changed for review sample: {sample_id}")
            if str(row["review_revision"]) != expected_revision:
                raise typer.BadParameter(f"stale review revision for sample: {sample_id}")
            existing_revision = sample.labels.get("annotation_revision")
            existing_state = sample.labels.get("annotation_state")
            if (
                existing_state in {"human_accepted", "rejected"}
                and existing_revision != expected_revision
            ):
                raise typer.BadParameter(
                    f"refusing to overwrite annotated sample {sample_id} revision {existing_revision}"
                )
            decision = str(row["decision"]).strip()
            if decision not in {"accepted", "rejected"}:
                raise typer.BadParameter(f"invalid decision for {sample_id}: {decision!r}")
            gold_text = str(row["gold_text"]).strip()
            if decision == "accepted" and not gold_text:
                raise typer.BadParameter(f"accepted sample requires gold_text: {sample_id}")
            updates = {
                "annotation_state": "human_accepted" if decision == "accepted" else "rejected",
                "gold_text": gold_text,
                "annotation_revision": expected_revision,
                "annotation_reason": str(row["reason"]).strip(),
            }
            if decision == "accepted":
                updates["label"] = gold_text
                updates["label_source"] = "human"
                updates["label_tier"] = "gold"
                updates["is_human_verified"] = True
                # Human gold upgrades the bucket for formal eval consumption.
                if str(sample.labels.get("type") or "").startswith("pseudo_gold"):
                    updates["type"] = "human_gold"
                    updates["classification_bucket"] = "human_gold"
                    updates["subtype"] = str(sample.labels.get("type") or "")
            sample.labels.update(updates)
        result = Manifest([indexed[sample.id] for sample in manifest])
        result.save(output)
        result.save(output.with_suffix(".jsonl"))
        run_dir = RUNS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_review_import"
        record = register_manifest_output(
            output,
            catalog_dir=catalog_dir,
            pipeline="review.import",
            run_dir=run_dir,
            sample_count=len(result),
        )
        console.print(f"[green]OK[/green] imported review decisions to [cyan]{output}[/cyan]")
        console.print(f"  Artifact: [cyan]{record.artifact_id}[/cyan]")
        return

    if protocol != "v3":
        raise typer.BadParameter(f"unsupported protocol: {protocol!r} (use v1 or v3)")

    from audio_engine.core.annotation_v3 import (
        AnnotationConfig,
        apply_review_import_v3,
        import_has_blocking_issues,
        load_review_rows,
    )
    from audio_engine.core.annotation_v3.types import PASSES
    from audio_engine.core.artifacts import atomic_write_json
    from audio_engine.core.warehouse.categories import load_allowed_categories
    from audio_engine.core.warehouse.import_support import (
        apply_reviewed_category_from_rows,
        validate_warehouse_binding,
    )

    if review_pass not in PASSES:
        raise typer.BadParameter(f"invalid --pass {review_pass!r}; expected one of {sorted(PASSES)}")
    cfg = AnnotationConfig.load(annotation_config)
    rows = load_review_rows(review_file)
    if not rows:
        raise typer.BadParameter("review file has no rows")
    meta_path = Path(review_file).with_suffix(".meta.json")
    if not meta_path.is_file():
        raise typer.BadParameter("v3 import requires the original exported .meta.json")
    package_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    from audio_engine.core.annotation_v3.types import IMMUTABLE_EXPORT_COLUMNS
    for row in rows:
        original = (package_meta.get("immutable_rows") or {}).get(str(row.get("sample_id") or ""))
        if original is None:
            raise typer.BadParameter("sample absent from exported queue membership")
        for field in IMMUTABLE_EXPORT_COLUMNS:
            if str(row.get(field) or "") != str(original.get(field) or ""):
                raise typer.BadParameter(f"immutable review column changed: {field}")

    # Digest check uses current Manifest identity fields (id/sha/category/type);
    # do not require dataset_path to equal the original classified path — multi-pass
    # imports target reviewed_* intermediates.
    binding_errors = validate_warehouse_binding(
        package_meta,
        batch=batch,
        classified_samples=list(manifest) if package_meta.get("warehouse_binding") else None,
        classified_path=None,
    )
    if binding_errors:
        for err in binding_errors:
            console.print(f"[red]ERR[/red] warehouse_binding: {err}")
        raise typer.BadParameter(
            f"warehouse pack binding failed ({len(binding_errors)} issue(s))"
        )

    expected_qid = queue_id or str(rows[0].get("queue_id") or "")
    if not expected_qid:
        expected_qid = str(package_meta.get("queue_id") or "")
    if not expected_qid:
        raise typer.BadParameter("could not resolve queue_id; pass --queue-id")

    import_result = apply_review_import_v3(
        list(manifest),
        rows,
        config=cfg,
        expected_queue_id=expected_qid,
        expected_revision=expected_revision,
        review_pass=review_pass,
        actor_id=actor_id,
    )
    if package_meta.get("warehouse_binding"):
        allowed = load_allowed_categories(categories_config)
        import_result = apply_reviewed_category_from_rows(
            import_result,
            rows,
            allowed_categories=allowed,
        )
    if import_has_blocking_issues(import_result) and not allow_issues:
        for issue in import_result.issues[:20]:
            console.print(
                f"[red]ERR[/red] {issue.sample_id}: {issue.code} — {issue.message}"
            )
        raise typer.BadParameter(
            f"review import blocked by {len(import_result.issues)} issue(s); "
            "fix and re-import, or pass --allow-issues for diagnostics only"
        )

    result = Manifest(import_result.samples)
    if import_has_blocking_issues(import_result):
        for sample in result:
            sample.labels["review_validation_failed"] = True
            sample.labels["is_human_verified"] = False
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)
    result.save(output.with_suffix(".jsonl"))
    # New annotation artifact under datasets/stage1/review/{queue}/{revision}/
    artifact_dir = Path("datasets/stage1/review") / expected_qid / expected_revision
    artifact_dir.mkdir(parents=True, exist_ok=True)
    from audio_engine.core.dataset_v3.audit_plan import digest_payload
    artifact_path = artifact_dir / f"annotation_{review_pass}_{digest_payload(import_result.artifact_payload)[:16]}.json"
    atomic_write_json(artifact_path, import_result.artifact_payload)
    run_dir = RUNS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_review_import_v3"
    record = register_manifest_output(
        output,
        catalog_dir=catalog_dir,
        pipeline="review.import_v3",
        run_dir=run_dir,
        sample_count=len(result),
    )
    console.print(f"[green]OK[/green] imported v3/{review_pass} → [cyan]{output}[/cyan]")
    console.print(
        f"  applied={import_result.applied} pending={import_result.pending_left} "
        f"conflicts={import_result.conflicts} rejected={import_result.rejected} "
        f"gold={import_result.gold_promoted} issues={len(import_result.issues)}"
    )
    console.print(f"  Annotation artifact: [cyan]{artifact_path}[/cyan]")
    console.print(f"  Artifact: [cyan]{record.artifact_id}[/cyan]")


@review_app.command("audit-pseudo")
def review_audit_pseudo(
    dataset: str = typer.Argument(
        ...,
        help="Manifest with pseudo_high candidates + human dual-review audit labels",
    ),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="audit_report.json path",
    ),
    output_manifest: Optional[Path] = typer.Option(
        None,
        "--output-manifest",
        help="Optional stamped Manifest (auto_accept only if gate passes)",
    ),
    annotation_config: Path = typer.Option(
        Path("configs/annotation/zh_asr_v3.yaml"),
        "--annotation-config",
    ),
    rule_version: str = typer.Option("selection_v3.0", "--rule-version"),
    audit_plan: Optional[Path] = typer.Option(None, "--audit-plan", help="Frozen pre-annotation audit plan"),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    """Independent pseudo-label audit gate (group-balanced mislabel rate + Wilson).

    Calibration samples are excluded from self-proof. Critical semantic errors
    force stop_publish. Does not rewrite frozen Releases.
    """
    from audio_engine.core.annotation_v3 import AnnotationConfig
    from audio_engine.core.artifacts import atomic_write_json
    from audio_engine.core.dataset_v3.audit import evaluate_pseudo_audit, mark_pseudo_audit_outcome

    dataset_path = _resolve_dataset(dataset)
    manifest = Manifest.load(dataset_path)
    cfg = AnnotationConfig.load(annotation_config)
    # Prefer audit_pending / pseudo_high pool; fall back to whole manifest.
    pool = [
        s
        for s in manifest
        if str(s.labels.get("type") or "") == "pseudo_high"
        or str(s.labels.get("review_queue") or "") == "pseudo_audit"
        or s.labels.get("pseudo_audit_sampled")
        or s.labels.get("is_human_verified")
    ]
    if not pool:
        pool = list(manifest)
    plan = json.loads(audit_plan.read_text(encoding="utf-8")) if audit_plan else None
    report = evaluate_pseudo_audit(pool, config=cfg, rule_version=rule_version, plan=plan)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output, report.to_dict())
    status = "PASS" if report.passed else "BLOCK"
    color = "green" if report.passed else "red"
    console.print(
        f"[{color}]{status}[/{color}] pseudo audit → [cyan]{output}[/cyan] "
        f"(n={report.overall.n} errors={report.overall.errors} "
        f"upper={report.overall.upper} stop={report.stop_publish})"
    )
    for reason in report.reasons[:10]:
        console.print(f"  - {reason}")
    if output_manifest is not None:
        stamped = Manifest(mark_pseudo_audit_outcome(list(manifest), report))
        output_manifest.parent.mkdir(parents=True, exist_ok=True)
        stamped.save(output_manifest)
        stamped.save(output_manifest.with_suffix(".jsonl"))
        run_dir = RUNS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_review_audit_pseudo"
        record = register_manifest_output(
            output_manifest,
            catalog_dir=catalog_dir,
            pipeline="review.audit_pseudo",
            run_dir=run_dir,
            sample_count=len(stamped),
        )
        console.print(f"  Stamped Manifest: [cyan]{output_manifest}[/cyan]")
        console.print(f"  Artifact: [cyan]{record.artifact_id}[/cyan]")
    if not report.passed:
        raise typer.Exit(code=2)


@review_app.command("check-v3")
def review_check_v3(
    dataset: Path = typer.Argument(...),
    queue_meta: Path = typer.Option(..., "--queue-meta"),
) -> None:
    """DAG human checkpoint: exit 75 until every exported row has a reviewed outcome."""
    from audio_engine.core.annotation_v3.gold import has_formal_gold_evidence
    if not dataset.is_file():
        raise typer.Exit(code=75)
    meta = json.loads(queue_meta.read_text(encoding="utf-8"))
    members = meta.get("immutable_rows") or {}
    if not members:
        raise typer.BadParameter("queue metadata has no frozen membership")
    samples = {s.id: s for s in Manifest.load(dataset)}
    pending = []
    for sid, identity in members.items():
        sample = samples.get(sid)
        if sample is None:
            pending.append(sid)
            continue
        if (sample.labels.get("original_audio_sha256") or sample.sha256) != identity.get("original_audio_sha256"):
            raise typer.BadParameter(f"review audio hash mismatch: {sid}")
        dual = str(identity.get("requires_dual_review")).lower() == "true"
        if sample.labels.get("annotation_state") == "rejected":
            continue
        if (sample.labels.get("gold_kind") in {"invalid", "unintelligible", "ambiguous_target"}
            and sample.labels.get("annotation_state") in {"second_review", "adjudicated"}):
            continue  # A completed exclusion is an outcome; build enforces formal quotas.
        if not has_formal_gold_evidence(sample, require_dual=dual):
            pending.append(sid)
    if pending:
        console.print(f"WAITING_REVIEW: {len(pending)} pending rows")
        raise typer.Exit(code=75)
    console.print("Review gold evidence complete")


@review_app.command("plan-audit-pseudo")
def review_plan_audit_pseudo(
    dataset: str = typer.Argument(...),
    output: Path = typer.Option(..., "--output"),
    output_manifest: Path = typer.Option(..., "--output-manifest"),
    annotation_config: Path = typer.Option(Path("configs/annotation/zh_asr_v3.yaml"), "--annotation-config"),
) -> None:
    """Freeze group-balanced audit draws from the unannotated training candidate pool."""
    from audio_engine.core.annotation_v3 import AnnotationConfig
    from audio_engine.core.artifacts import atomic_write_json
    from audio_engine.core.dataset_v3.audit_plan import freeze_audit_plan, stamp_audit_draw
    samples = list(Manifest.load(_resolve_dataset(dataset)))
    plan = freeze_audit_plan(samples, AnnotationConfig.load(annotation_config))
    if output.exists():
        if json.loads(output.read_text(encoding="utf-8")) != plan:
            raise typer.BadParameter("audit plan exists with different content")
    else:
        atomic_write_json(output, plan)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    Manifest(stamp_audit_draw(samples, plan)).save(output_manifest)
    console.print(f"Frozen audit plan: {output}; digest={plan['digest']}")

def _write_xlsx_parts(
    rows: list[dict],
    output: Path,
    *,
    max_rows: int,
) -> list[Path]:
    """Write one xlsx, or stem-part-001.xlsx … when rows exceed max_rows."""
    import pandas as pd

    output.parent.mkdir(parents=True, exist_ok=True)
    limit = max(1, int(max_rows))
    if len(rows) <= limit:
        pd.DataFrame(rows).to_excel(output, index=False)
        return [output]
    stem = output.with_suffix("")
    written: list[Path] = []
    part = 0
    for start in range(0, len(rows), limit):
        part += 1
        path = Path(f"{stem}-part-{part:03d}.xlsx")
        pd.DataFrame(rows[start : start + limit]).to_excel(path, index=False)
        written.append(path)
    return written


@review_app.command("export-summary")
def review_export_summary(
    dataset: str = typer.Argument(
        ...,
        help="Reviewed or classified Manifest（path / name / artifact id）",
    ),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="汇总 xlsx；超过 --max-rows 时写成 stem-part-001.xlsx …",
    ),
    output_manifest: Optional[Path] = typer.Option(
        None,
        "--output-manifest",
        help="可选：写出带 labels.type 的全量 Manifest",
    ),
    max_rows: int = typer.Option(
        20000,
        "--max-rows",
        help="单个 xlsx 最大行数（默认 20000）",
    ),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    """Export full-batch summary xlsx with type=classification_bucket.

    工序金标汇总总表：type=classification_bucket（含 consensus_gold / qwen_missing 等）。
    输入一般为 review import 后的 reviewed_*.parquet；人审搁置时也可用 classified_*.
    """
    dataset_path = _resolve_dataset(dataset)
    manifest = Manifest.load(dataset_path)
    rows: list[dict] = []
    typed_samples: list = []
    missing_type: list[str] = []
    for sample in manifest:
        bucket = str(sample.labels.get("classification_bucket") or "").strip()
        if not bucket:
            missing_type.append(sample.id)
            continue
        copied = sample.model_copy(deep=True)
        copied.labels["type"] = bucket
        copied.labels["classification_bucket"] = bucket
        typed_samples.append(copied)
        row = {
            "sample_id": sample.id,
            "sha256": sample.sha256,
            "source_path": sample.source_path,
            "type": bucket,
            "classification_bucket": bucket,
            "category": sample.labels.get("category"),
            "semantic_subtype": sample.labels.get("semantic_subtype")
            or sample.labels.get("subtype")
            or "",
            "noise_kind": sample.labels.get("noise_kind") or "",
            "classification_reason": ",".join(
                str(code) for code in (sample.labels.get("classification_reason_codes") or [])
            ),
            "classification_source": sample.labels.get("classification_source") or "",
            "classification_confidence": sample.labels.get("classification_confidence") or "",
            "rule_version": sample.labels.get("rule_version")
            or sample.labels.get("selection_policy_version")
            or "",
            "label": str(sample.labels.get("label") or sample.labels.get("gold_text") or ""),
            "gold_text": str(sample.labels.get("gold_text") or ""),
            "gold_source": sample.labels.get("gold_source", ""),
            "annotation_state": sample.labels.get("annotation_state", ""),
            "annotation_reason": sample.labels.get("annotation_reason", ""),
            "selection_policy_version": sample.labels.get("selection_policy_version", ""),
            "stable_text_family_count": sample.labels.get("stable_text_family_count"),
            "stable_empty_family_count": sample.labels.get("stable_empty_family_count"),
            "unstable_family_count": sample.labels.get("unstable_family_count"),
            "unavailable_family_count": sample.labels.get("unavailable_family_count"),
            "family_state_by_name": str(sample.labels.get("family_state_by_name") or ""),
            "selected_family": sample.labels.get("selected_family") or "",
            "selected_run_id": sample.labels.get("selected_run_id") or "",
            "duration_ms": sample.labels.get("duration_ms"),
            "rms_dbfs": sample.labels.get("rms_dbfs"),
            "peak_dbfs": sample.labels.get("peak_dbfs"),
            "non_silent_ratio": sample.labels.get("non_silent_ratio"),
            "energy_state": sample.labels.get("energy_state") or "",
            "energy_policy_version": sample.labels.get("energy_policy_version") or "",
            "needs_review": sample.labels.get("needs_review"),
            "review_reason": sample.labels.get("review_reason") or "",
            "hardcase_reason": sample.labels.get("hardcase_reason") or "",
            "vad_speech_state": sample.labels.get("vad_speech_state")
            or (sample.quality or {}).get("vad_speech_state")
            or "",
            "speech_ratio": sample.labels.get("speech_ratio")
            if sample.labels.get("speech_ratio") is not None
            else (sample.quality or {}).get("speech_ratio"),
            "audio_event_state": sample.labels.get("audio_event_state")
            or (sample.quality or {}).get("audio_event_state")
            or "",
            "acoustic_state": sample.labels.get("acoustic_state")
            or (sample.quality or {}).get("acoustic_state")
            or "",
            "decision_evidence": str(sample.labels.get("decision_evidence") or ""),
            "dnsmos_sig": (sample.quality or {}).get("dnsmos_sig"),
            "dnsmos_bak": (sample.quality or {}).get("dnsmos_bak"),
            "dnsmos_ovrl": (sample.quality or {}).get("dnsmos_ovrl"),
            "dnsmos_status": sample.labels.get("dnsmos_status")
            or (sample.quality or {}).get("dnsmos_status")
            or "",
            "dnsmos_noise_state": sample.labels.get("dnsmos_noise_state")
            or (sample.quality or {}).get("dnsmos_noise_state")
            or "",
            "dnsmos_speech_state": sample.labels.get("dnsmos_speech_state")
            or (sample.quality or {}).get("dnsmos_speech_state")
            or "",
            "dnsmos_decision_policy_version": sample.labels.get(
                "dnsmos_decision_policy_version"
            )
            or (sample.quality or {}).get("dnsmos_decision_policy_version")
            or "",
            "background_quality_risk": sample.labels.get("background_quality_risk"),
            "quality_tag": sample.labels.get("quality_tag") or "",
            "evidence_sources": str(sample.labels.get("evidence_sources") or ""),
            "decision_trace": str(sample.labels.get("decision_trace") or ""),
            "v2_fallback": sample.labels.get("v2_fallback"),
            "borderline_resolved_by_dnsmos": sample.labels.get(
                "borderline_resolved_by_dnsmos"
            ),
        }
        row.update({f"{key}_text": sample.get_transcript_text(key) for key in sample.transcripts})
        rows.append(row)

    if missing_type:
        raise typer.BadParameter(
            f"{len(missing_type)} samples missing classification_bucket/type: "
            f"{missing_type[:10]}"
        )
    if not rows:
        raise typer.BadParameter("manifest is empty; nothing to export")

    written = _write_xlsx_parts(rows, output, max_rows=max_rows)
    if len(written) == 1:
        console.print(
            f"[green]OK[/green] exported {len(rows)} summary rows to [cyan]{written[0]}[/cyan]"
        )
    else:
        console.print(
            f"[green]OK[/green] exported {len(rows)} summary rows in {len(written)} files "
            f"(max_rows={max_rows})"
        )
        for path in written:
            console.print(f"  [cyan]{path}[/cyan]")

    from collections import Counter

    counts = Counter(row["type"] for row in rows)
    console.print(f"  type counts: {dict(sorted(counts.items()))}")
    category_rows = [row for row in rows if row.get("category")]
    if category_rows:
        cat_counts = Counter(str(row.get("category")) for row in category_rows)
        console.print(f"  category counts: {dict(sorted(cat_counts.items()))}")
        noise_counts = Counter(
            str(row.get("noise_kind") or "")
            for row in category_rows
            if row.get("category") == "environment_noise"
        )
        if any(noise_counts.values()):
            console.print(f"  noise_kind counts: {dict(sorted(noise_counts.items()))}")
        dnsmos_noise_counts = Counter(
            str(row.get("dnsmos_noise_state") or "")
            for row in category_rows
            if row.get("dnsmos_noise_state")
        )
        if any(dnsmos_noise_counts.values()):
            console.print(
                f"  dnsmos_noise_state counts: {dict(sorted(dnsmos_noise_counts.items()))}"
            )
        dnsmos_status_counts = Counter(
            str(row.get("dnsmos_status") or "") for row in rows if row.get("dnsmos_status")
        )
        if any(dnsmos_status_counts.values()):
            console.print(
                f"  dnsmos_status counts: {dict(sorted(dnsmos_status_counts.items()))}"
            )
        v2_fallback_n = sum(1 for row in rows if row.get("v2_fallback") is True)
        borderline_resolved_n = sum(
            1 for row in rows if row.get("borderline_resolved_by_dnsmos") is True
        )
        if v2_fallback_n or borderline_resolved_n or any(
            str(row.get("rule_version") or "").startswith("selection_five_class_v2_2")
            for row in rows
        ):
            console.print(f"  v2_fallback count: {v2_fallback_n}")
            console.print(
                f"  borderline_resolved_by_dnsmos count: {borderline_resolved_n}"
            )
        if any(
            str(row.get("rule_version") or "").startswith("selection_five_class_v2_3")
            for row in rows
        ):
            vad_counts = Counter(
                str(row.get("vad_speech_state") or "")
                for row in rows
                if row.get("vad_speech_state")
            )
            acoustic_counts = Counter(
                str(row.get("acoustic_state") or "")
                for row in rows
                if row.get("acoustic_state")
            )
            if any(vad_counts.values()):
                console.print(f"  vad_speech_state counts: {dict(sorted(vad_counts.items()))}")
            if any(acoustic_counts.values()):
                console.print(
                    f"  acoustic_state counts: {dict(sorted(acoustic_counts.items()))}"
                )

    if output_manifest is not None:
        typed = Manifest(typed_samples)
        output_manifest.parent.mkdir(parents=True, exist_ok=True)
        typed.save(output_manifest)
        typed.save(output_manifest.with_suffix(".jsonl"))
        run_dir = RUNS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_export_summary"
        record = register_manifest_output(
            output_manifest,
            catalog_dir=catalog_dir,
            pipeline="review.export_summary",
            run_dir=run_dir,
            sample_count=len(typed),
        )
        console.print(
            f"[green]OK[/green] wrote typed Manifest [cyan]{output_manifest}[/cyan] "
            f"({len(typed)} samples)"
        )
        console.print(f"  Artifact: [cyan]{record.artifact_id}[/cyan]")


eval_app = typer.Typer(help="Evaluation readiness check and helpers")
app.add_typer(eval_app, name="eval")


@eval_app.command("check")
def eval_check(
    dataset: str = typer.Argument(..., help="评测输入 Manifest（path / name / artifact id）"),
    gold_field: str = typer.Option("gold_text", "--gold-field"),
    type_field: str = typer.Option("type", "--type-field"),
    min_gold_ratio: float = typer.Option(
        0.0,
        "--min-gold-ratio",
        help="有金标样本占比下限；低于该值时退出码非 0（默认 0 只报告）",
    ),
    require_audio_key: str = typer.Option(
        "resampled_16k",
        "--require-audio-key",
        help="评测推理所需音频键；空字符串表示不检查",
    ),
    formal: bool = typer.Option(
        False,
        "--formal",
        help="正式评测门禁：拒绝伪金标 / 未验证自动金标",
    ),
    allow_pseudo_gold: bool = typer.Option(
        False,
        "--allow-pseudo-gold",
        help="调试：允许伪金标（报告头应视为 eval_trust=pseudo_debug）",
    ),
    train_dataset: Optional[str] = typer.Option(
        None,
        "--train-dataset",
        help="可选：对照 train Release，检查 audio_id / duplicate_group_id 泄漏",
    ),
) -> None:
    """检查 Manifest 是否满足进入评测流水线的条件（金标覆盖、id 唯一、音频键）。"""
    path = _resolve_dataset(dataset)
    train_path = _resolve_dataset(train_dataset) if train_dataset else None
    report = inspect_eval_manifest(
        path,
        gold_field=gold_field,
        type_field=type_field,
        min_gold_ratio=min_gold_ratio,
        require_audio_key=require_audio_key,
        require_formal_gold=formal and not allow_pseudo_gold,
        allow_pseudo_gold=allow_pseudo_gold,
        train_manifest=train_path,
    )
    if report.total == 0:
        raise typer.BadParameter(f"manifest is empty: {path}")

    console.print(f"Manifest: [cyan]{path}[/cyan]")
    console.print(f"  total:          {report.total}")
    console.print(f"  with_gold:      {len(report.with_gold)} ({report.gold_ratio:.2%})")
    console.print(f"  without_gold:   {len(report.without_gold)}")
    if report.without_gold:
        preview = ", ".join(report.without_gold[:10])
        more = "" if len(report.without_gold) <= 10 else f" ... (+{len(report.without_gold) - 10})"
        console.print(f"  without_gold_ids: {preview}{more}")
    console.print(f"  unique_ids:     {report.unique_ids}")
    console.print(f"  duplicate_ids:  {len(report.duplicates)}")
    if report.duplicates:
        console.print(f"  duplicate_preview: {report.duplicates[:10]}")
    console.print(f"  empty_ids:      {report.empty_ids}")
    console.print(f"  release_version:{report.release_version or '(无)'}")
    console.print(f"  eval_trust:     {report.eval_trust}")
    if require_audio_key:
        console.print(f"  missing_audio[{require_audio_key}]: {len(report.missing_audio)}")
        if report.missing_audio:
            console.print(f"  missing_audio_preview: {report.missing_audio[:10]}")
    console.print("  type / bucket counts:")
    for name in sorted(report.type_counts.keys(), key=lambda x: (x == "(空)", x)):
        console.print(f"    {name}: {report.type_counts[name]}")
    if any(k != "(空)" for k in report.subtype_counts):
        console.print("  subtype counts:")
        for name in sorted(report.subtype_counts.keys(), key=lambda x: (x == "(空)", x)):
            console.print(f"    {name}: {report.subtype_counts[name]}")
    console.print("  label_tier counts:")
    for name in sorted(report.label_tier_counts.keys(), key=lambda x: (x == "(空)", x)):
        console.print(f"    {name}: {report.label_tier_counts[name]}")
    console.print("  label_source counts:")
    for name in sorted(report.label_source_counts.keys(), key=lambda x: (x == "(空)", x)):
        console.print(f"    {name}: {report.label_source_counts[name]}")
    if report.pseudo_gold_ids:
        console.print(f"  pseudo_gold:    {len(report.pseudo_gold_ids)}")
    if report.leak_audio_ids or report.leak_duplicate_groups:
        console.print(f"  leak audio_ids: {len(report.leak_audio_ids)}")
        console.print(f"  leak dup groups:{len(set(report.leak_duplicate_groups))}")

    for item in report.warnings:
        console.print(f"[yellow]WARN[/yellow] {item}")
    if report.errors:
        for item in report.errors:
            console.print(f"[red]FAIL[/red] {item}")
        raise typer.Exit(code=1)
    console.print(
        "[green]OK[/green] eval readiness passed "
        f"(missing gold allowed; scored subset will be {len(report.with_gold)}/{report.total})"
    )


@eval_app.command("register")
def eval_register(
    dataset: str = typer.Argument(
        ...,
        help="评测源 Manifest（通常为冻结 eval Release / reviewed_ / classified_ 外源）",
    ),
    name: str = typer.Option(
        ...,
        "--name",
        help=(
            "评测集 stem，写入 datasets/stage3/eval_sets/<name>/<name>.parquet"
            "（兼容读取 datasets/manifests/；如 eval_core_v001）"
        ),
    ),
    force: bool = typer.Option(False, "--force", help="覆盖已存在的同名评测集"),
    min_gold_ratio: float = typer.Option(
        0.0,
        "--min-gold-ratio",
        help="有金标样本占比下限（默认 0 只报告）",
    ),
    require_audio_key: str = typer.Option(
        "resampled_16k",
        "--require-audio-key",
        help="评测推理所需音频键；空字符串表示不检查",
    ),
    formal: bool = typer.Option(
        True,
        "--formal/--legacy",
        help="正式评测门禁（默认开启）；--legacy 跳过伪金标准入校验",
    ),
    allow_pseudo_gold: bool = typer.Option(
        False,
        "--allow-pseudo-gold",
        help="调试：允许伪金标注册；产物不得冒充正式权威报告",
    ),
    train_dataset: Optional[str] = typer.Option(
        None,
        "--train-dataset",
        help="可选：对照 train Release，检查 audio_id / duplicate_group_id 泄漏",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        help="覆盖默认输出路径 datasets/stage3/eval_sets/<name>/<name>.parquet",
    ),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
) -> None:
    """把 summary/gold Manifest 注册为评测集快照，供 --eval-name 使用。

    正式模式（默认）拒绝 pseudo_gold / auto_gold / consensus_gold；
    外源金标或人审 human_accepted 可进正式评测。调试请显式 --allow-pseudo-gold。
    """
    try:
        eval_stem = validate_source_name(name)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    source_path = _resolve_dataset(dataset)
    dest = (
        Path(output)
        if output is not None
        else staged_manifest_path(eval_stem, ext=".parquet")
    )
    if dest.exists() and not force:
        raise typer.BadParameter(
            f"eval set already exists: {dest} (pass --force to overwrite)"
        )

    train_path = _resolve_dataset(train_dataset) if train_dataset else None
    require_formal = bool(formal) and not allow_pseudo_gold
    report = inspect_eval_manifest(
        source_path,
        min_gold_ratio=min_gold_ratio,
        require_audio_key=require_audio_key,
        require_formal_gold=require_formal,
        allow_pseudo_gold=allow_pseudo_gold,
        train_manifest=train_path,
    )
    if report.total == 0:
        raise typer.BadParameter(f"manifest is empty: {source_path}")
    for item in report.warnings:
        console.print(f"[yellow]WARN[/yellow] {item}")
    if report.errors:
        for item in report.errors:
            console.print(f"[red]FAIL[/red] {item}")
        raise typer.Exit(code=1)

    manifest = Manifest.load(source_path)
    # Stamp eval trust metadata onto samples for downstream reports.
    for sample in manifest:
        sample.labels.setdefault("eval_trust", report.eval_trust)
        if report.release_version:
            sample.labels.setdefault("release_version", report.release_version)
    dest.parent.mkdir(parents=True, exist_ok=True)
    manifest.save(dest)
    manifest.save(dest.with_suffix(".jsonl"))
    run_dir = RUNS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_eval_register"
    run_dir.mkdir(parents=True, exist_ok=True)
    artifact_id = _register_output(
        dest,
        pipeline="eval.register",
        run_dir=run_dir,
        catalog_dir=catalog_dir,
        sample_count=len(manifest),
    )
    console.print(f"[green]OK[/green] registered eval set [cyan]{eval_stem}[/cyan]")
    console.print(f"  Source:   [cyan]{source_path}[/cyan]")
    console.print(f"  Output:   [cyan]{dest}[/cyan]")
    console.print(f"  Samples:  {len(manifest)} (gold={len(report.with_gold)})")
    console.print(f"  eval_trust: [cyan]{report.eval_trust}[/cyan]")
    if report.release_version:
        console.print(f"  release:  [cyan]{report.release_version}[/cyan]")
    console.print(f"  Artifact: [cyan]{artifact_id}[/cyan]")
    console.print(
        f"  Next: audio-data pipeline run pipelines/qwen_asr_batch.yaml "
        f"--eval-name {eval_stem} --asr-run <alias>"
    )


task_app = typer.Typer(help="Resumable task DAG orchestration")
app.add_typer(task_app, name="task")


@task_app.command("run")
def task_run(
    config: Path = typer.Argument(..., help="Task DAG YAML"),
    runs_dir: Path = typer.Option(Path("runs/tasks"), "--runs-dir"),
) -> None:
    try:
        runner = TaskRunner(load_task(config), runs_dir=runs_dir)
        state = runner.run()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"task [cyan]{state.task_id}[/cyan] {state.status}")
    console.print(f"  Run dir: {runner.run_dir}")


@task_app.command("status")
def task_status(run_dir: Path = typer.Argument(..., help="Task run directory")) -> None:
    state_path = run_dir / "state.json"
    if not state_path.is_file():
        raise typer.BadParameter(f"task state not found: {state_path}")
    console.print_json(state_path.read_text(encoding="utf-8"))


@pipeline_app.command("progress")
def pipeline_progress(
    run_root: Path = typer.Argument(
        ...,
        help="Pipeline/tagging run directory, or a sharded run directory",
    ),
    follow: bool = typer.Option(
        False,
        "--follow",
        "-f",
        help="Keep printing live progress (Ctrl+C to stop)",
    ),
    interval: float = typer.Option(5.0, "--interval", help="Follow refresh seconds"),
) -> None:
    """Show aggregate progress / throughput for a sharded run.

    Read the batch snapshot for ingest and rebuild legacy counts from checkpoints
    and VAD ``vad_source_results`` on each refresh.
    """
    import time as _time

    from audio_engine.core.progress import (
        PROGRESS_JSON,
        PROGRESS_LOG,
        ProgressSnapshot,
        collect_sharded_progress,
        read_progress,
        shard_input_count,
    )

    root = run_root.resolve()
    if not root.is_dir():
        raise typer.BadParameter(f"run dir not found: {root}")

    follow_state: dict[str, float] = {"prev_done": -1.0, "prev_at": 0.0}

    def _resolve_shard_totals(stored: dict | None) -> dict[str, int]:
        shard_dir = root / "shards"
        shards = sorted(shard_dir.glob("shard-*.parquet")) if shard_dir.is_dir() else []
        if not shards:
            shards = sorted(root.glob("shard-*.parquet"))
        if shards:
            return {p.stem: shard_input_count(p) for p in shards}

        # Infer from shard run dirs / logs when parquet inputs are elsewhere.
        stems: set[str] = set()
        for path in root.iterdir():
            name = path.name
            if path.is_dir() and name.startswith("shard-"):
                stems.add(name)
            elif path.is_file() and name.startswith("shard-") and name.endswith(".log"):
                stems.add(Path(name).stem)
            elif path.is_file() and name.startswith("shard-") and name.endswith(".parquet"):
                stems.add(Path(name).stem)
        if stems and stored and stored.get("total"):
            # Evenly split stored total across discovered stems as last resort.
            total = int(stored["total"])
            ordered = sorted(stems)
            base, rem = divmod(total, len(ordered))
            return {
                stem: base + (1 if i < rem else 0) for i, stem in enumerate(ordered)
            }
        if stored and stored.get("total") and stored.get("config", {}).get("shards"):
            n = int(stored["config"]["shards"])
            total = int(stored["total"])
            base, rem = divmod(total, n)
            return {
                f"shard-{i:03d}": base + (1 if i < rem else 0) for i in range(n)
            }
        return {}

    def _print_once() -> None:
        production_view = root / "progress_view.json"
        if production_view.is_file():
            data = json.loads(production_view.read_text(encoding="utf-8"))
            if data.get("kind") == "production":
                console.print(
                    f"[PRODUCTION] status={data.get('status')} phase={data.get('phase')} "
                    f"running={data.get('running')} succeeded={data.get('succeeded')} "
                    f"failed={data.get('failed')} pending={data.get('pending')} "
                    f"asr∥dnsmos={data.get('asr_dnsmos_parallel_visible')} "
                    f"blocking_join={data.get('blocking_join')} "
                    f"updated_at={data.get('updated_at')}"
                )
                for node_id, info in (data.get("nodes") or {}).items():
                    console.print(
                        f"  {node_id}: status={info.get('status')} "
                        f"started={info.get('started_at')} finished={info.get('finished_at')} "
                        f"error={info.get('error')}"
                    )
                    if node_id == "ingest" and info.get("started_at"):
                        children = sorted((root / "nodes" / node_id / "work").glob("*/progress.json"))
                        if children:
                            child_progress = read_progress(children[-1].parent)
                            if child_progress is not None and (
                                child_progress.get("output_rows") is not None
                                or child_progress.get("phase") == "preparing"
                            ):
                                console.print(
                                    f"    {ProgressSnapshot(**child_progress).format_line()}",
                                    markup=False,
                                )
                overlap = root / "overlap_evidence.json"
                if overlap.is_file():
                    console.print(f"  Overlap evidence: [cyan]{overlap}[/cyan]")
                console.print(f"  View: [cyan]{production_view}[/cyan]")
                console.print(f"  Log:  [cyan]{root / 'PROGRESS.log'}[/cyan]")
                return
        tag_metrics = sorted((root / "tagging").glob("*/metrics.json"))
        if not tag_metrics and (root / "metrics.json").is_file():
            candidate = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
            if candidate.get("tagging_run_id"):
                tag_metrics = [root / "metrics.json"]
        if tag_metrics:
            for path in tag_metrics:
                data = json.loads(path.read_text(encoding="utf-8"))
                progress = data.get("progress") or {}
                console.print(
                    f"[TAGGING] step={data.get('step_name')} status={data.get('status')} "
                    f"stage={data.get('stage')} done={progress.get('processed', 0)}/{progress.get('total', 0)} "
                    f"committed={progress.get('committed', 0)} restored={progress.get('restored', 0)} "
                    f"rate={progress.get('rate_per_second', 0):.2f}/s "
                    f"eta={progress.get('eta_seconds')} updated_at={data.get('updated_at')}"
                )
                for engine, values in (data.get("engines") or {}).items():
                    console.print(
                        f"  {engine}: in_flight={values.get('in_flight', 0)} "
                        f"running={values.get('running')} queued={values.get('queued')} "
                        f"completed={values.get('completed', 0)} failed={values.get('failed', 0)} "
                        f"reused={values.get('reused', 0)} retries={values.get('retries', 0)} "
                        f"mean={values.get('mean_seconds', 0):.4f}s"
                    )
                console.print(f"  Metrics: [cyan]{path}[/cyan]")
                console.print(f"  Log: [cyan]{data.get('log_path')}[/cyan]")
            return

        progress_json = root / PROGRESS_JSON
        stored = read_progress(root)
        if stored is not None and (
            stored.get("output_rows") is not None or stored.get("phase") == "preparing"
        ):
            console.print(ProgressSnapshot(**stored).format_line(), markup=False)
            console.print(f"  Log:    [cyan]{root / PROGRESS_LOG}[/cyan]")
            return

        totals = _resolve_shard_totals(stored)
        if not totals:
            if stored is not None:
                # Last resort: print stored file when we cannot rebuild shard map.
                console.print(
                    f"[PROGRESS] done={stored.get('done')}/{stored.get('total')} "
                    f"({stored.get('pct', 0):.1f}%) "
                    f"rate={stored.get('rate_overall', 0):.2f} samples/s "
                    f"(window={stored.get('rate_window', 0):.2f}/s) "
                    f"elapsed={stored.get('elapsed_s', 0):.0f}s "
                    f"eta={stored.get('eta_s')} "
                    f"shards[run={stored.get('running')} done={stored.get('finished')} "
                    f"queue={stored.get('queued')}]"
                )
                console.print(f"  Source: [cyan]{progress_json}[/cyan] (stale file; no shard map)")
                console.print(f"  Log:    [cyan]{root / PROGRESS_LOG}[/cyan]")
                return
            raise typer.BadParameter(f"no shard map / progress.json under {root}")

        finished_stems = {stem for stem in totals if (root / f"{stem}.parquet").exists()}
        running = int(stored.get("running") or 0) if stored else 0
        finished = int(stored.get("finished") or len(finished_stems)) if stored else len(finished_stems)
        queued = int(stored.get("queued") or 0) if stored else 0
        # Approximate stem sets from counts when parent metadata is the only signal.
        running_stems = {s for s in totals if s not in finished_stems}
        if running and len(running_stems) > running:
            running_stems = set(sorted(running_stems)[:running])
        queued_stems = set()
        if queued:
            leftover = [s for s in totals if s not in finished_stems and s not in running_stems]
            queued_stems = set(leftover[:queued])

        now = _time.time()
        if stored and stored.get("elapsed_s") is not None:
            started_at = now - float(stored["elapsed_s"])
        else:
            started_at = now
        prev_done = int(follow_state["prev_done"])
        prev_at = float(follow_state["prev_at"])
        if prev_done < 0:
            prev_done = int(stored.get("done") or 0) if stored else 0
            prev_at = float(stored.get("updated_at") or now) if stored else now

        snapshot = collect_sharded_progress(
            run_root=root,
            shard_totals=totals,
            running_stems=running_stems,
            finished_stems=finished_stems,
            queued_stems=queued_stems,
            started_at=started_at,
            prev_done=prev_done,
            prev_at=prev_at,
            config=dict((stored or {}).get("config") or {}),
        )
        # Prefer live shard-role counts from stored parent when available.
        if stored is not None:
            snapshot.running = running
            snapshot.finished = finished
            snapshot.queued = queued
        follow_state["prev_done"] = float(snapshot.done)
        follow_state["prev_at"] = snapshot.updated_at

        console.print(snapshot.format_line(), markup=False)
        if progress_json.is_file():
            console.print(f"  Source: live scan (+ metadata from [cyan]{progress_json}[/cyan])")
        else:
            console.print("  Source: live scan (checkpoints / vad_source_results)")
        console.print(f"  Log:    [cyan]{root / PROGRESS_LOG}[/cyan]")

    try:
        _print_once()
        while follow:
            _time.sleep(max(interval, 0.5))
            console.print("---")
            _print_once()
    except KeyboardInterrupt:
        console.print("\nstopped")


@pipeline_app.command("clean-temp")
def pipeline_clean_temp(
    config_path: Path = typer.Argument(..., help="Pipeline YAML file"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Only list what would be removed"),
) -> None:
    """Remove orphaned `*.tmp*` files left behind when a run was hard-killed.

    Atomic writes clean up after themselves on exceptions, but a SIGKILL leaves
    the temp file in place. It is never read (only `<name>` is), so this is
    housekeeping rather than a correctness fix.
    """
    cfg = PipelineConfig.from_yaml(config_path)
    targets = [cfg.cache_dir, cfg.output_dir, cfg.runs_dir]
    removed = 0
    freed = 0
    for directory in targets:
        if not directory.exists():
            continue
        for leftover in directory.rglob("*.tmp*"):
            if not leftover.is_file():
                continue
            size = leftover.stat().st_size
            console.print(f"  {'would remove' if dry_run else 'removed'} {leftover} ({size} B)")
            if not dry_run:
                leftover.unlink(missing_ok=True)
            removed += 1
            freed += size

    verb = "would remove" if dry_run else "removed"
    console.print(f"[green]OK[/green] {verb} {removed} temp file(s), {freed} bytes")


@pipeline_app.command("run-shards")
def pipeline_run_shards(
    config_path: Path = typer.Argument(..., help="Pipeline YAML file"),
    shard_dir: Path = typer.Option(..., "--shard-dir", help="Directory with shard-*.parquet"),
    parallel_shards: int = typer.Option(
        2, "--parallel-shards", "-p", help="Shard pipelines running at the same time"
    ),
    workers: Optional[int] = typer.Option(
        None, "--workers", "-w", help="Workers per shard pipeline"
    ),
    executor: Optional[str] = typer.Option(
        None, "--executor", help=f"Override executor: {', '.join(EXECUTORS)}"
    ),
    gpus: Optional[str] = typer.Option(
        None,
        "--gpus",
        help="Comma-separated GPU ids assigned round-robin to shard processes (e.g. 0,1,2,3)",
    ),
    instances_per_gpu: int = typer.Option(
        1,
        "--instances-per-gpu",
        help="Max concurrent shard processes sharing one GPU (A800 80G ASR can use 2)",
    ),
    force: bool = typer.Option(False, "--force", help="Ignore cache"),
    run_root: Optional[Path] = typer.Option(None, "--run-root", help="Output root for this batch"),
) -> None:
    """Run one independent pipeline process per pre-built shard (compat path).

    Prefer ``pipeline run`` with YAML ``sharding:`` for split+run+merge in one command.
    Ingest steps are dropped: the shard manifest already lists the samples.
    """
    cfg = PipelineConfig.from_yaml(config_path)
    cfg.force = force or cfg.force
    if workers is not None or executor is not None:
        cfg.execution_override = _execution_override(workers, executor)

    gpu_ids = tuple(item.strip() for item in (gpus or "").split(",") if item.strip())
    try:
        override = ShardingConfig(
            shards=max(parallel_shards, 1),
            strategy="hash",
            parallel_shards=parallel_shards,
            gpus=gpu_ids,
            instances_per_gpu=instances_per_gpu,
            workers=workers,
            executor=executor,
        )
        override.validate_parallel()
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    # Compat: ensure an output path so the shared runner can merge shard parquets.
    if not cfg.output_manifest:
        root_for_out = run_root or RUNS_DIR
        cfg.output_manifest = str(Path(root_for_out) / f"{cfg.name}_merged.parquet")
        auto_output = True
    else:
        auto_output = False

    root = run_root or (RUNS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{cfg.name}_shards")
    try:
        result = run_sharded_pipeline(
            cfg,
            config_path=config_path.resolve(),
            run_root=root,
            shard_dir=shard_dir,
            sharding_override=override,
            log=lambda msg: console.print(msg, markup=False),
        )
    except ShardedRunError as exc:
        console.print(f"[red]{exc}[/red]")
        console.print(f"  Logs: [cyan]{exc.run_root}[/cyan]")
        raise typer.Exit(code=1) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    console.print(f"[green]OK[/green] all {result.shard_count} shards finished")
    console.print(f"  Run root: [cyan]{result.run_root}[/cyan]")
    console.print(f"  Output: [cyan]{cfg.output_manifest}[/cyan]")
    if auto_output:
        console.print(
            "  (compat) also: [cyan]audio-data manifest merge "
            f'"{result.run_root}/shard-*.parquet" --output <path>[/cyan]'
        )


manifest_app = typer.Typer(help="Manifest sharding and merging for large-scale runs")
app.add_typer(manifest_app, name="manifest")


@manifest_app.command("shard")
def manifest_shard(
    dataset: str = typer.Argument(..., help="Dataset name or manifest path"),
    shards: int = typer.Option(..., "--shards", "-n", help="Number of shards"),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Where to write the shards"),
    strategy: str = typer.Option(
        "hash",
        "--strategy",
        help="hash (stable content buckets) or duration-balanced (even total duration)",
    ),
) -> None:
    """Split a manifest into shards (hash or duration-balanced)."""
    manifest = Manifest.load(_resolve_dataset(dataset))
    try:
        parts = manifest.split(shards, strategy=strategy)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for idx, part in enumerate(parts):
        if not len(part):
            console.print(f"  shard-{idx:03d}: empty, skipped")
            continue
        out = output_dir / f"shard-{idx:03d}.parquet"
        part.save(out)
        written += 1
        total_dur = sum(s.duration or 0.0 for s in part.samples)
        console.print(f"  {out.name}: {len(part)} samples, {total_dur:.1f}s audio")

    console.print(
        f"[green]OK[/green] {len(manifest)} samples -> {written} shards "
        f"({strategy}) in [cyan]{output_dir}[/cyan]"
    )


@manifest_app.command("merge")
def manifest_merge(
    inputs: list[str] = typer.Argument(..., help="Shard manifest paths or globs"),
    output: Path = typer.Option(..., "--output", "-o", help="Merged manifest path"),
    expected_shards: Optional[int] = typer.Option(
        None, "--expected-shards", help="Fail unless this many shard files are found"
    ),
    keep_duplicates: bool = typer.Option(
        False, "--keep-duplicates", help="Keep repeated (sha256, id) instead of dropping them"
    ),
) -> None:
    """Merge shard outputs with completeness, duplicate and count checks."""
    paths: list[Path] = []
    for pattern in inputs:
        candidate = Path(pattern)
        matched = (
            [candidate]
            if candidate.exists()
            else sorted(Path(candidate.parent or ".").glob(candidate.name))
        )
        if not matched:
            raise typer.BadParameter(f"No manifest matched: {pattern}")
        paths.extend(matched)

    if expected_shards is not None and len(paths) != expected_shards:
        raise typer.BadParameter(
            f"Expected {expected_shards} shard files, found {len(paths)}: {[p.name for p in paths]}"
        )

    manifests = [Manifest.load(p) for p in paths]
    merged, report = Manifest.merge(manifests, keep_duplicates=keep_duplicates)

    output.parent.mkdir(parents=True, exist_ok=True)
    merged.save(output)
    merged.save(output.with_suffix(".jsonl"))

    console.print(f"[green]OK[/green] merged {report['inputs']} shard manifests")
    console.print(f"  In: {report['total_in']}, duplicates: {report['duplicates']}")
    console.print(f"  Out: {report['total_out']} -> [cyan]{output}[/cyan]")
    if report["duplicates"]:
        action = "kept" if keep_duplicates else "dropped"
        console.print(f"  [yellow]{report['duplicates']} duplicate (sha256, id) {action}[/yellow]")


@app.command("compare")
def compare(
    model_a: str = typer.Argument(..., help="First ASR model key, e.g. qwen or sensevoice"),
    model_b: str = typer.Argument(..., help="Second ASR model key"),
    dataset: str = typer.Option(..., "--dataset", "-d", help="Dataset with transcripts"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output run directory"),
) -> None:
    """Compare two ASR model transcripts and export badcases."""
    manifest_path = _resolve_dataset(dataset)
    manifest = Manifest.load(manifest_path)
    df = manifest.to_dataframe()

    key_a = model_a.split(".")[-1]
    key_b = model_b.split(".")[-1]
    col_a = f"{key_a}_text" if f"{key_a}_text" in df.columns else None
    col_b = f"{key_b}_text" if f"{key_b}_text" in df.columns else None

    if col_a is None:
        df[col_a := f"{key_a}_text"] = df["transcripts"].apply(
            lambda t: (t or {}).get(key_a, {}).get("text", "") if isinstance(t, dict) else ""
        )
    if col_b is None:
        df[col_b := f"{key_b}_text"] = df["transcripts"].apply(
            lambda t: (t or {}).get(key_b, {}).get("text", "") if isinstance(t, dict) else ""
        )

    df["match"] = df[col_a] == df[col_b]
    mismatches = df[~df["match"]]

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output or (RUNS_DIR / f"{ts}_{key_a}_vs_{key_b}")
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest.save(run_dir / "manifest.parquet")
    summary = {
        "model_a": key_a,
        "model_b": key_b,
        "total": len(df),
        "match": int(df["match"].sum()),
        "mismatch": int(len(mismatches)),
        "match_rate": round(float(df["match"].mean()), 4) if len(df) else 0,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if len(mismatches):
        badcases_path = run_dir / "badcases.xlsx"
        mismatches[["id", "source_path", col_a, col_b]].to_excel(badcases_path, index=False)
        console.print(f"Badcases exported: [cyan]{badcases_path}[/cyan]")

    console.print(
        f"[green]OK[/green] Compare finished: {summary['match']}/{summary['total']} match"
    )
    console.print(f"  Run dir: [cyan]{run_dir}[/cyan]")


@app.command("reconcile-transcripts")
def reconcile_transcript_files(
    xlsx: Path = typer.Option(..., "--xlsx", help="包含Qwen识别结果的Excel文件"),
    sensevoice_result: Path = typer.Option(
        ..., "--sensevoice-result", help="SenseVoice结果（fenp/JSONL/JSON/Parquet/Excel）"
    ),
    output: Path = typer.Option(..., "--output", "-o", help="清洗和比对后的Excel文件"),
    id_column: Optional[str] = typer.Option(None, "--id-column", help="Excel中的关联ID列"),
    sensevoice_id_column: Optional[str] = typer.Option(
        None, "--sensevoice-id-column", help="SenseVoice结果中的关联ID列"
    ),
    qwen_column: Optional[str] = typer.Option(None, "--qwen-column", help="Qwen文本列"),
    sensevoice_column: Optional[str] = typer.Option(
        None, "--sensevoice-column", help="SenseVoice文本列"
    ),
    threshold: float = typer.Option(
        0.9, "--threshold", min=0.0, max=1.0, help="可认为一致的最低字符相似度"
    ),
) -> None:
    """清洗SenseVoice控制字段，并与Qwen结果做字符级一致性比对。"""
    try:
        summary = reconcile_transcripts(
            xlsx,
            sensevoice_result,
            output,
            id_column=id_column,
            sensevoice_id_column=sensevoice_id_column,
            qwen_column=qwen_column,
            sensevoice_column=sensevoice_column,
            threshold=threshold,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"[green]OK[/green] 转写清洗和比对完成: [cyan]{output}[/cyan]")
    console.print(
        f"  一致: {summary['consistent']}/{summary['total']} "
        f"({summary['consistent_rate']:.2%}), 缺失SenseVoice: {summary['missing_sensevoice']}"
    )
    console.print(f"  汇总: [cyan]{summary_path}[/cyan]")


@app.command("operators")
def list_operators() -> None:
    """List all registered operators."""
    for name in OperatorRegistry.list_operators():
        console.print(f"  - {name}")


@app.command("export")
def export_dataset(
    dataset: str = typer.Argument(..., help="Dataset name"),
    format: str = typer.Option(
        "jsonl", "--format", "-f", help="Export format: jsonl, parquet, scp"
    ),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
    filter_expr: Optional[str] = typer.Option(None, "--filter"),
) -> None:
    """Export dataset to training-ready formats.

    061: multi_speaker / exclude_from_training samples are hard-excluded before write,
    same rule as assemble / dataset_v3 / release build (``human_category``).
    """
    from audio_engine.core import human_category as hc

    manifest_path = _resolve_dataset(dataset)
    manifest = Manifest.load(manifest_path)
    if filter_expr:
        manifest = manifest.filter(filter_expr)

    kept = [s for s in manifest.samples if not hc.training_exclusion_reasons(s.labels)]
    dropped = len(manifest.samples) - len(kept)
    if dropped:
        console.print(
            f"[yellow]WARN[/yellow] 061 training exclusion: dropped {dropped} "
            "multi_speaker/exclude_from_training samples from export"
        )
    manifest = Manifest(kept)

    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = output or (EXPORTS_DIR / f"{dataset}.{format}")

    if format == "jsonl":
        manifest.save(out)
    elif format == "parquet":
        manifest.save(out)
    elif format == "scp":
        lines = [f"{s.id} {s.audio_path()}" for s in manifest.samples]
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        raise typer.BadParameter(f"Unsupported format: {format}")

    console.print(f"[green]OK[/green] Exported to [cyan]{out}[/cyan] (n={len(kept)})")


stage1_app = typer.Typer(help="工序一编排（030）：runtime 配置与家族启动适配器")
app.add_typer(stage1_app, name="stage1")
stage1_serve_app = typer.Typer(help="三家族 ASR 服务启动 / 探针 / 释放")
stage1_app.add_typer(stage1_serve_app, name="serve")


def _load_stage1_runtime(runtime_config: Path):
    from audio_engine.core.stage1 import load_runtime_config

    return load_runtime_config(runtime_config)


@stage1_app.command("check-config")
def stage1_check_config(
    runtime_config: Path = typer.Option(
        Path("configs/stage1/server.yaml"),
        "--runtime-config",
        help="服务器 runtime YAML",
    ),
    family: Optional[str] = typer.Option(
        None,
        "--family",
        help="仅检查指定家族（qwen/glm/sensevoice）；默认全部",
    ),
) -> None:
    """部署前报缺：授权 GPU、解释器、家族权重/启动器、DNSMOS 等必填项。"""
    from audio_engine.core.stage1 import MissingConfigError
    from audio_engine.core.stage1.adapters import get_adapter, list_families

    cfg = _load_stage1_runtime(runtime_config)
    families = [family] if family else None
    missing = cfg.missing_fields(families=families, deploy=True)
    path_errors: list[str] = []
    for name in families or list_families():
        path_errors.extend(get_adapter(name).check_paths(cfg))

    payload = {
        "runtime_config": str(cfg.path),
        "ok": not missing and not path_errors,
        "missing": missing,
        "path_errors": path_errors,
        "authorized_gpus": list(cfg.authorized_gpus) if cfg.authorized_gpus else None,
    }
    console.print_json(json.dumps(payload, ensure_ascii=False))
    if missing:
        raise typer.Exit(code=2)
    if path_errors:
        raise typer.Exit(code=3)


@stage1_app.command("run")
def stage1_run(
    batch: str = typer.Option(..., "--batch", help="逻辑批次名（与来源目录分离保存）"),
    source: str = typer.Option(
        ...,
        "--source",
        help="本地源目录或 resources/manifest.yaml 中已登记的 source_id",
    ),
    model: list[str] = typer.Option(
        ...,
        "--model",
        help="家族权重，可重复：qwen=/path glm=/path sensevoice=/path",
    ),
    runtime_config: Path = typer.Option(
        Path("configs/stage1/server.yaml"),
        "--runtime-config",
    ),
    gpus: str = typer.Option(
        ...,
        "--gpus",
        help="授权 GPU 列表，逗号分隔；须属于 runtime authorized_gpus，禁止默认猜测",
    ),
    jobs_dir: Path = typer.Option(Path("runs/stage1/jobs"), "--jobs-dir"),
    catalog_dir: Path = typer.Option(CATALOG_DIR, "--catalog-dir"),
    max_rows: int = typer.Option(20000, "--max-rows", help="XLSX 单文件最大行数"),
    foreground: bool = typer.Option(
        False,
        "--foreground",
        help="前台执行（调试用）；默认后台，SSH 断开不中断",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="只创建 job、冻结配置并演练命令，不真正跑流水线；不能标正式成功",
    ),
    attach_existing: bool = typer.Option(
        False,
        "--attach-existing",
        help="若端口已有匹配身份的服务则接入，不新建",
    ),
) -> None:
    """提交工序一贯通任务：清洗→三族独立双跑→登记→v2.2 分类→导出→对账。

    打印 job_id 后立即返回（默认后台）。提交成功 ≠ 批次执行成功。
    """
    from audio_engine.core.stage1.daemon import spawn_job_worker
    from audio_engine.core.stage1.job import (
        Stage1JobRequest,
        create_job,
        parse_gpus_option,
        parse_model_option,
        resolve_source_arg,
    )
    from audio_engine.core.stage1.orchestrator import Stage1Orchestrator, plan_job_summary

    models: dict[str, str] = {}
    for item in model:
        family, path = parse_model_option(item)
        models[family] = path
    gpu_list = parse_gpus_option(gpus)
    source_kind, source_value = resolve_source_arg(source)

    # Validate GPUs against runtime before creating job.
    runtime = _load_stage1_runtime(runtime_config)
    runtime.require_ready(deploy=True)
    for gpu in gpu_list:
        token: int | str = int(gpu) if str(gpu).isdigit() else gpu
        runtime.require_authorized_gpu(token)

    request = Stage1JobRequest(
        batch=batch,
        source=source_value,
        source_kind=source_kind,
        models=models,
        runtime_config=str(runtime_config),
        gpus=gpu_list,
        jobs_root=str(jobs_dir),
        catalog_dir=str(catalog_dir),
        max_xlsx_rows=max_rows,
        attach_existing_services=attach_existing,
    )
    summary = plan_job_summary(request)
    try:
        job_root, state = create_job(request)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    payload = {
        **summary,
        "job_dir": str(job_root),
        "status_cmd": f"audio-data stage1 status {state.job_id}",
        "wait_cmd": f"audio-data stage1 wait {state.job_id}",
        "submitted": True,
        "batch_succeeded": False,
        "message": "任务已提交；请用 status/wait 查看。提交成功不等于批次执行成功。",
    }

    if dry_run or foreground:
        orch = Stage1Orchestrator(job_root, dry_run=dry_run)
        try:
            state = orch.run()
        except Exception as exc:  # noqa: BLE001
            payload.update(
                {
                    "status": "failed",
                    "error": str(exc),
                    "batch_succeeded": False,
                }
            )
            console.print_json(json.dumps(payload, ensure_ascii=False))
            raise typer.Exit(code=1) from exc
        payload.update(
            {
                "status": state.status,
                "batch_succeeded": state.status == "succeeded",
                "reconcile": state.reconcile,
                "outputs": state.outputs,
            }
        )
        console.print_json(json.dumps(payload, ensure_ascii=False))
        if state.status != "succeeded":
            raise typer.Exit(code=1)
        return

    pid = spawn_job_worker(job_root)
    state.pid = pid
    state.status = "running"
    from audio_engine.core.stage1.job import save_job_state

    save_job_state(job_root, state)
    payload.update({"status": "running", "worker_pid": pid, "batch_succeeded": False})
    console.print_json(json.dumps(payload, ensure_ascii=False))


@stage1_app.command("resume")
def stage1_resume(
    job_id: str = typer.Argument(..., help="已有 job_id"),
    jobs_dir: Path = typer.Option(Path("runs/stage1/jobs"), "--jobs-dir"),
    foreground: bool = typer.Option(
        False,
        "--foreground",
        help="前台执行；默认后台，SSH 断开不中断",
    ),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """从检查点续跑：跳过已成功产物，导出失败只恢复导出，不覆盖成功 ASR。"""
    from audio_engine.core.stage1.daemon import spawn_job_worker
    from audio_engine.core.stage1.job import job_dir, load_job_state, save_job_state
    from audio_engine.core.stage1.orchestrator import Stage1Orchestrator

    root = job_dir(jobs_dir, job_id)
    if not (root / "state.json").is_file():
        raise typer.BadParameter(f"job state not found: {root / 'state.json'}")
    state = load_job_state(root)
    payload = {
        "job_id": state.job_id,
        "batch": state.batch,
        "mode": "resume",
        "job_root": str(root),
        "status_cmd": f"audio-data stage1 status {state.job_id}",
        "wait_cmd": f"audio-data stage1 wait {state.job_id}",
        "note": "续跑保留成功产物；提交成功≠批次成功",
    }
    if dry_run or foreground:
        orch = Stage1Orchestrator(root, dry_run=dry_run)
        state = orch.resume()
        payload.update(
            {
                "status": state.status,
                "batch_succeeded": bool(
                    state.status == "succeeded" and (state.reconcile or {}).get("ok")
                ),
                "error": state.error,
                "reconcile": state.reconcile,
            }
        )
        console.print_json(json.dumps(payload, ensure_ascii=False))
        if state.status != "succeeded":
            raise typer.Exit(code=3 if state.status == "needs_attention" else 1)
        return

    pid = spawn_job_worker(root, mode="resume")
    state.pid = pid
    state.status = "running"
    save_job_state(root, state)
    payload.update({"status": "running", "worker_pid": pid, "batch_succeeded": False})
    console.print_json(json.dumps(payload, ensure_ascii=False))


@stage1_app.command("retry")
def stage1_retry(
    job_id: str = typer.Argument(..., help="已有 job_id"),
    jobs_dir: Path = typer.Option(Path("runs/stage1/jobs"), "--jobs-dir"),
    family: Optional[str] = typer.Option(
        None, "--family", help="限定家族：qwen / glm / sensevoice"
    ),
    run: Optional[str] = typer.Option(
        None, "--run", help="限定路次编号（1 或 2），须配合 --family"
    ),
    failed_only: bool = typer.Option(
        True,
        "--failed-only/--all",
        help="默认只重置失败/缺失；--all 重置目标范围内全部阶段",
    ),
    export_only: bool = typer.Option(
        False,
        "--export-only",
        help="仅恢复 export/reconcile，绝不重跑 ASR",
    ),
    foreground: bool = typer.Option(False, "--foreground"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """精准补跑：指定 family/run 的 failed-only，或仅导出恢复。"""
    from audio_engine.core.stage1.daemon import spawn_job_worker
    from audio_engine.core.stage1.job import job_dir, load_job_state, save_job_state
    from audio_engine.core.stage1.orchestrator import Stage1Orchestrator

    if run is not None and family is None:
        raise typer.BadParameter("--run 须配合 --family 使用")
    root = job_dir(jobs_dir, job_id)
    if not (root / "state.json").is_file():
        raise typer.BadParameter(f"job state not found: {root / 'state.json'}")
    state = load_job_state(root)
    payload = {
        "job_id": state.job_id,
        "batch": state.batch,
        "mode": "retry",
        "family": family,
        "run": run,
        "failed_only": failed_only,
        "export_only": export_only,
        "job_root": str(root),
        "status_cmd": f"audio-data stage1 status {state.job_id}",
        "wait_cmd": f"audio-data stage1 wait {state.job_id}",
        "note": "补跑保留真实 execution；导出失败不得重跑 ASR",
    }
    if dry_run or foreground:
        orch = Stage1Orchestrator(root, dry_run=dry_run)
        state = orch.retry(
            family=family,
            run=run,
            failed_only=failed_only,
            export_only=export_only,
        )
        payload.update(
            {
                "status": state.status,
                "batch_succeeded": bool(
                    state.status == "succeeded" and (state.reconcile or {}).get("ok")
                ),
                "error": state.error,
                "reconcile": state.reconcile,
            }
        )
        console.print_json(json.dumps(payload, ensure_ascii=False))
        if state.status != "succeeded":
            raise typer.Exit(code=3 if state.status == "needs_attention" else 1)
        return

    pid = spawn_job_worker(
        root,
        mode="retry",
        family=family,
        run=run,
        failed_only=failed_only,
        export_only=export_only,
    )
    state.pid = pid
    state.status = "running"
    save_job_state(root, state)
    payload.update({"status": "running", "worker_pid": pid, "batch_succeeded": False})
    console.print_json(json.dumps(payload, ensure_ascii=False))


@stage1_app.command("status")
def stage1_status(
    job_id: str = typer.Argument(..., help="stage1 run 返回的 job_id"),
    jobs_dir: Path = typer.Option(Path("runs/stage1/jobs"), "--jobs-dir"),
    json_out: bool = typer.Option(
        False,
        "--json/--no-json",
        help="输出 JSON（默认终端视图；与 --watch 联用时每次刷新打印 JSON）",
    ),
    watch: bool = typer.Option(
        False,
        "--watch",
        "-w",
        help="每 --interval 秒刷新；状态变化去重显示",
    ),
    interval: float = typer.Option(5.0, "--interval", help="watch 刷新秒数（默认 5）"),
    stall_timeout: float = typer.Option(
        300.0,
        "--stall-timeout",
        help="进程存活但无进展超过该秒数则标记 stalled",
    ),
) -> None:
    """统一进度：活动阶段、各族双路覆盖率、GPU 快照、吞吐/ETA、停滞与缺口。

    对账通过前不显示完成（progress 上限 99%）；batch_succeeded 仅在 reconcile.ok。
    """
    import time as _time

    from audio_engine.core.stage1.job import job_dir
    from audio_engine.core.stage1.status_view import build_status_view, format_status_text

    root = job_dir(jobs_dir, job_id)
    if not (root / "state.json").is_file():
        raise typer.BadParameter(f"job state not found: {root / 'state.json'}")

    last_fingerprint: str | None = None
    last_summary_at = 0.0

    def _fingerprint(view_dict: dict) -> str:
        slim = {
            "display_status": view_dict.get("display_status"),
            "progress_pct": view_dict.get("progress_pct"),
            "active_stages": view_dict.get("active_stages"),
            "asr_coverage_pct": view_dict.get("asr_coverage_pct"),
            "family_coverage": {
                fam: {
                    "success_runs": (info or {}).get("success_runs"),
                    "complete": (info or {}).get("complete"),
                }
                for fam, info in (view_dict.get("family_coverage") or {}).items()
            },
            "stall": (view_dict.get("stall") or {}).get("stalled"),
            "block_reason": view_dict.get("block_reason"),
            "batch_succeeded": view_dict.get("batch_succeeded"),
        }
        return json.dumps(slim, ensure_ascii=False, sort_keys=True)

    while True:
        view = build_status_view(root, stall_timeout_s=stall_timeout)
        payload = view.to_dict()
        fp = _fingerprint(payload)
        now = _time.time()
        changed = fp != last_fingerprint
        # Dedup: print on change, or force summary every 60s while watching.
        force_summary = watch and (now - last_summary_at) >= 60.0
        if changed or force_summary or not watch:
            if json_out:
                console.print_json(json.dumps(payload, ensure_ascii=False))
            else:
                if watch and changed and last_fingerprint is not None:
                    console.print(f"[dim]--- status changed {_time.strftime('%H:%M:%S')} ---[/dim]")
                console.print(format_status_text(view))
            last_fingerprint = fp
            last_summary_at = now
            # Persist latest view for external tools.
            try:
                from audio_engine.core.stage1.digests import write_json

                write_json(root / "status_view.json", payload)
            except Exception:
                pass
        if not watch:
            # Non-zero if failed terminal without success — status itself stays 0
            # unless user asks; keep 0 for query. wait owns exit codes.
            return
        if view.batch_succeeded or view.display_status == "failed":
            return
        _time.sleep(max(0.5, interval))


@stage1_app.command("wait")
def stage1_wait(
    job_id: str = typer.Argument(...),
    jobs_dir: Path = typer.Option(Path("runs/stage1/jobs"), "--jobs-dir"),
    interval: float = typer.Option(5.0, "--interval"),
    timeout: float = typer.Option(0.0, "--timeout", help="秒；0 表示不限制"),
    stall_timeout: float = typer.Option(300.0, "--stall-timeout"),
    json_out: bool = typer.Option(True, "--json/--no-json"),
) -> None:
    """阻塞直到终态；仅对账通过才以 0 退出（完成前绝不成功退出）。"""
    import time as _time

    from audio_engine.core.stage1.job import job_dir, load_job_state, save_job_state
    from audio_engine.core.stage1.process import pid_is_alive
    from audio_engine.core.stage1.status_view import build_status_view, wait_exit_code

    root = job_dir(jobs_dir, job_id)
    started = _time.time()
    last_fp = None
    while True:
        # Heal zombie running state.
        state = load_job_state(root)
        if state.pid and not pid_is_alive(int(state.pid)) and state.status == "running":
            state.status = "failed"
            state.error = f"worker pid={state.pid} 已退出但状态仍为 running"
            save_job_state(root, state)

        view = build_status_view(root, stall_timeout_s=stall_timeout)
        code = wait_exit_code(view)
        fp = json.dumps(
            {
                "display_status": view.display_status,
                "progress_pct": view.progress_pct,
                "active": view.active_stages,
                "stall": view.stall.get("stalled"),
            },
            ensure_ascii=False,
        )
        if fp != last_fp:
            if json_out:
                console.print_json(
                    json.dumps(
                        {
                            "job_id": view.job_id,
                            "display_status": view.display_status,
                            "progress_pct": view.progress_pct,
                            "batch_succeeded": view.batch_succeeded,
                            "block_reason": view.block_reason,
                            "asr_coverage_pct": view.asr_coverage_pct,
                            "eta": view.eta,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                console.print(
                    f"wait {view.job_id} {view.display_status} "
                    f"progress={view.progress_pct}% asr={view.asr_coverage_pct}"
                )
            last_fp = fp

        if code is not None:
            final = {
                "job_id": view.job_id,
                "status": view.status,
                "display_status": view.display_status,
                "batch_succeeded": view.batch_succeeded,
                "reconcile": view.reconcile,
                "error": view.block_reason,
                "outputs": view.outputs,
                "exit_code": code,
                "note": "仅 reconcile.ok 时 exit=0；对账前不能成功退出",
            }
            console.print_json(json.dumps(final, ensure_ascii=False))
            raise typer.Exit(code=code)

        if timeout > 0 and (_time.time() - started) > timeout:
            console.print_json(
                json.dumps(
                    {
                        "job_id": view.job_id,
                        "status": view.status,
                        "display_status": view.display_status,
                        "batch_succeeded": False,
                        "error": f"wait timeout after {timeout}s",
                        "exit_code": 2,
                    },
                    ensure_ascii=False,
                )
            )
            raise typer.Exit(code=2)
        _time.sleep(max(0.5, interval))


@stage1_app.command("classify")
def stage1_classify(
    batch: str = typer.Option(..., "--batch", help="与各家族推理时同一 batch / source-name"),
    rule_version: str = typer.Option(
        "v3",
        "--rule-version",
        help="默认 v3（五类按需声学）；legacy: v2_4_on_demand_acoustic / v2_3_min_acoustic / v2_2_auto_noise",
    ),
    source_dir: Optional[Path] = typer.Option(
        None,
        "--source-dir",
        "--source_dir",
        help="可选；仅做目录存在性提示，不会重扫/重洗音频",
    ),
    family: Optional[list[str]] = typer.Option(
        None,
        "--family",
        help="例如 qwen=qwen_1,qwen_2；可重复三次。优先于 dataset YAML 与 stage1 默认别名",
    ),
    dataset_config: Optional[Path] = typer.Option(
        None, "--dataset-config", help="显式批次 YAML（只读 model_families）"
    ),
    cleaned: Optional[Path] = typer.Option(None, "--cleaned", help="完整 cleaned 底表"),
    asr_dir: Path = typer.Option(Path("datasets/stage1/asr"), "--asr-dir"),
    dnsmos_config: Path = typer.Option(
        Path("configs/quality/dnsmos_p835.yaml"),
        "--dnsmos-config",
        help="v2.4 按需 DNSMOS 与 legacy v2.2 使用；v2.3 不跑 DNSMOS",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        help="默认 data/exports/summary_five_class_v3_<batch>.xlsx",
    ),
    classified_output: Optional[Path] = typer.Option(
        None,
        "--classified-output",
        help="默认 datasets/stage1/derived/<batch>/classified_five_class_v3_<batch>.parquet",
    ),
    no_classified_parquet: bool = typer.Option(
        False, "--no-classified-parquet", help="仅交付 XLSX，不写正式 classified parquet"
    ),
    energy_workers: int = typer.Option(
        1,
        "--energy-workers",
        "--workers",
        help="仅加速按需/全量音频能量步线程并发（默认 1）",
    ),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """六路 ASR 已齐后的统一五类分类入口；默认五类 v3（按需声学）。

    复用 ``scripts/classify_asr_to_xlsx.py`` 同一实现；不伪造 register/reservation/release。
    与 ``pipelines/classify_dataset_five_class_v3.yaml`` 语义等价。
    """
    import importlib.util

    script_path = None
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "scripts" / "classify_asr_to_xlsx.py"
        if candidate.is_file():
            script_path = candidate
            break
    if script_path is None:
        console.print("[red]错误: 找不到 scripts/classify_asr_to_xlsx.py[/red]")
        raise typer.Exit(code=2)

    spec = importlib.util.spec_from_file_location("classify_asr_to_xlsx", script_path)
    if spec is None or spec.loader is None:
        raise typer.Exit(code=2)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    argv: list[str] = ["--batch", batch, "--rule-version", rule_version]
    if source_dir is not None:
        argv.extend(["--source-dir", str(source_dir)])
    if family:
        for item in family:
            argv.extend(["--family", item])
    if dataset_config is not None:
        argv.extend(["--dataset-config", str(dataset_config)])
    if cleaned is not None:
        argv.extend(["--cleaned", str(cleaned)])
    argv.extend(["--asr-dir", str(asr_dir)])
    argv.extend(["--dnsmos-config", str(dnsmos_config)])
    argv.extend(["--energy-workers", str(energy_workers)])
    if output is not None:
        argv.extend(["--output", str(output)])
    if classified_output is not None:
        argv.extend(["--classified-output", str(classified_output)])
    if no_classified_parquet:
        argv.append("--no-classified-parquet")
    if overwrite:
        argv.append("--overwrite")

    try:
        module.main(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        if code:
            raise typer.Exit(code=code) from exc


@stage1_serve_app.command("plan")
def stage1_serve_plan(
    family: str = typer.Argument(..., help="qwen / glm / sensevoice"),
    gpu: str = typer.Option(..., "--gpu", help="授权 GPU 编号或 UUID（须在 runtime 配置内）"),
    runtime_config: Path = typer.Option(
        Path("configs/stage1/server.yaml"),
        "--runtime-config",
    ),
    port: Optional[int] = typer.Option(None, "--port", help="覆盖配置端口（SenseVoice 忽略）"),
) -> None:
    """只打印启动命令 / 环境，不拉起进程（可在无服务器权重时验证构造）。"""
    from audio_engine.core.stage1.adapters import get_adapter
    from audio_engine.core.stage1.adapters.base import dump_plan

    cfg = _load_stage1_runtime(runtime_config)
    gpu_token: int | str = int(gpu) if gpu.isdigit() else gpu
    plan = get_adapter(family).plan(cfg, gpu=gpu_token, port=port)
    console.print_json(json.dumps(dump_plan(plan), ensure_ascii=False))


@stage1_serve_app.command("start")
def stage1_serve_start(
    family: str = typer.Argument(..., help="qwen / glm / sensevoice"),
    gpu: str = typer.Option(..., "--gpu", help="授权 GPU 编号或 UUID"),
    runtime_config: Path = typer.Option(
        Path("configs/stage1/server.yaml"),
        "--runtime-config",
    ),
    port: Optional[int] = typer.Option(None, "--port"),
    session_dir: Optional[Path] = typer.Option(
        None,
        "--session-dir",
        help="会话目录（默认 runs/stage1/serve/<family>-gpu<gpu>-<ts>）",
    ),
    attach_existing: bool = typer.Option(
        False,
        "--attach-existing",
        help="核验已有服务身份后接入，不新建进程、停止时不杀",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="只落盘 session 与命令，不启动进程",
    ),
    probe_audio: Optional[Path] = typer.Option(
        None,
        "--probe",
        help="启动成功后立即用该音频探测；默认可用配置 probe.audio_path",
    ),
) -> None:
    """启动或显式接入一个家族实例；仅清理 owned 会话进程。"""
    from datetime import datetime as _dt

    from audio_engine.core.stage1.adapters import get_adapter

    cfg = _load_stage1_runtime(runtime_config)
    gpu_token: int | str = int(gpu) if gpu.isdigit() else gpu
    adapter = get_adapter(family)
    if session_dir is None:
        stamp = _dt.now().strftime("%Y%m%d-%H%M%S")
        session_dir = cfg.session_root / f"{adapter.family}-gpu{gpu_token}-{stamp}"
    session = adapter.start(
        cfg,
        gpu=gpu_token,
        port=port,
        session_dir=session_dir,
        attach_existing=attach_existing,
        dry_run=dry_run,
    )
    audio = probe_audio or cfg.probe_audio_path
    probe_payload = None
    if audio and not dry_run:
        result = adapter.probe(cfg, session=session, audio_path=audio, gpu=gpu_token)
        probe_payload = {
            "ok": result.ok,
            "text": result.text,
            "audio": result.audio_path,
        }
        if not result.ok:
            if session.owned and session.kind == "vllm":
                adapter.stop(session)
            raise typer.BadParameter(f"探针失败（空转写）: {result.audio_path}")
    console.print_json(
        json.dumps(
            {
                "session_dir": str(session_dir),
                "family": session.family,
                "gpu": session.gpu,
                "port": session.port,
                "api_base": session.api_base,
                "owned": session.owned,
                "attached": session.attached,
                "pid": session.pid,
                "client_env": session.client_env,
                "argv": session.argv,
                "probe": probe_payload,
            },
            ensure_ascii=False,
        )
    )


@stage1_serve_app.command("stop")
def stage1_serve_stop(
    session_dir: Path = typer.Argument(..., help="start 输出的 session 目录"),
) -> None:
    """仅停止本任务 owned 进程；attached / dry-run 会话不会杀外部服务。"""
    from audio_engine.core.stage1.adapters import get_adapter
    from audio_engine.core.stage1.process import ServiceSession

    state_path = session_dir / "session.json"
    if not state_path.is_file():
        raise typer.BadParameter(f"session 不存在: {state_path}")
    session = ServiceSession.load(state_path)
    adapter = get_adapter(session.family)
    adapter.stop(session)
    console.print(
        f"[green]OK[/green] stopped family={session.family} owned={session.owned} "
        f"pid={session.pid}"
    )


@stage1_serve_app.command("probe")
def stage1_serve_probe(
    family: str = typer.Argument(..., help="qwen / glm / sensevoice"),
    audio: Path = typer.Option(..., "--audio", help="短 WAV 探针"),
    runtime_config: Path = typer.Option(
        Path("configs/stage1/server.yaml"),
        "--runtime-config",
    ),
    api_base: Optional[str] = typer.Option(None, "--api-base", help="vLLM 服务地址"),
    gpu: Optional[str] = typer.Option(
        None,
        "--gpu",
        help="SenseVoice 必填：约束 CUDA_VISIBLE_DEVICES",
    ),
    session_dir: Optional[Path] = typer.Option(None, "--session-dir"),
) -> None:
    """模型身份检查 + 短音频推理探针。"""
    from audio_engine.core.stage1.adapters import get_adapter
    from audio_engine.core.stage1.process import ServiceSession

    cfg = _load_stage1_runtime(runtime_config)
    adapter = get_adapter(family)
    session = None
    if session_dir is not None:
        session = ServiceSession.load(session_dir / "session.json")
    gpu_token: int | str | None = None
    if gpu is not None:
        gpu_token = int(gpu) if gpu.isdigit() else gpu
        cfg.require_authorized_gpu(gpu_token)
    result = adapter.probe(
        cfg,
        session=session,
        api_base=api_base,
        audio_path=audio,
        gpu=gpu_token,
    )
    console.print_json(
        json.dumps(
            {
                "ok": result.ok,
                "family": result.family,
                "audio": result.audio_path,
                "text": result.text,
                "detail": result.detail,
            },
            ensure_ascii=False,
        )
    )
    if not result.ok:
        raise typer.Exit(code=2)


@stage1_serve_app.command("identity")
def stage1_serve_identity(
    api_base: str = typer.Option(..., "--api-base"),
    expected: str = typer.Option(..., "--expected", help="期望的 served-model-name"),
) -> None:
    """查询 /v1/models 并核验 served-model-name。"""
    from audio_engine.core.stage1.identity import assert_served_model

    identity = assert_served_model(api_base, expected)
    console.print_json(
        json.dumps(
            {
                "ok": True,
                "api_base": identity.api_base,
                "model_ids": list(identity.model_ids),
                "expected": expected,
            },
            ensure_ascii=False,
        )
    )


tags_app = typer.Typer(help="Composable multi-tag management (040/042)")
app.add_typer(tags_app, name="tags")


def _tagging_service(config: Path):
    from audio_engine.core.tagging.service import TaggingService

    return TaggingService.from_path(config)


def _tagging_engine_limits(value: Optional[str], option: str) -> dict[str, int]:
    if not value:
        return {}
    try:
        limits = json.loads(value)
    except json.JSONDecodeError as exc:
        raise typer.BadParameter("Expected a JSON object", param_hint=option) from exc
    if (not isinstance(limits, dict) or set(limits) - {"vad", "energy", "dnsmos"}
            or any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in limits.values())):
        raise typer.BadParameter("Use positive integer limits for vad, energy and dnsmos", param_hint=option)
    return limits


@tags_app.command("list")
def tags_list(
    library: Path = typer.Option(
        Path("configs/tagging/library"),
        "--library",
        "-L",
        help="Tag definition library directory",
    ),
    include_disabled: bool = typer.Option(
        True, "--include-disabled/--enabled-only", help="Include disabled/archived"
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Optional run config; when set, mark which tags are selected",
    ),
) -> None:
    """List all tag definitions in the library (no ASR / acoustic)."""
    from audio_engine.core.tagging.config import load_tagging_config
    from audio_engine.core.tagging.library import load_tag_library

    lib = load_tag_library(library)
    selected: set[str] = set()
    if config is not None:
        cfg = load_tagging_config(config)
        selected = set(cfg.tags)
    rows = []
    for entry in lib.list_entries(include_disabled=include_disabled):
        rows.append(
            {
                "tag_id": entry.tag.tag_id,
                "name": entry.tag.name,
                "version": entry.tag.version,
                "status": entry.tag.status_label(),
                "rule_count": len(entry.rules),
                "selected_in_config": entry.tag.tag_id in selected if config else None,
                "definition_path": entry.source_path,
            }
        )
    console.print_json(
        json.dumps(
            {"ok": True, "count": len(rows), "tags": rows, "asr_or_acoustic_invoked": False},
            ensure_ascii=False,
        )
    )


@tags_app.command("show")
def tags_show(
    tag_id: str = typer.Argument(..., help="tag_id to show"),
    library: Path = typer.Option(
        Path("configs/tagging/library"),
        "--library",
        "-L",
    ),
    fragments: Path = typer.Option(
        Path("configs/tagging/fragments_v1.yaml"),
        "--fragments",
        help="Shared fragments YAML for expanding conditions",
    ),
    snapshot: Optional[Path] = typer.Option(
        None,
        "--snapshot",
        help="definition_snapshot.json from a past run (view historical definition)",
    ),
    expand: bool = typer.Option(True, "--expand/--no-expand", help="Expand fragment refs"),
) -> None:
    """Show one tag definition with full conditions/examples (no ASR / acoustic)."""
    from audio_engine.core.tagging.config import _load_fragments
    from audio_engine.core.tagging.library import (
        TagLibraryError,
        expand_condition_fragments,
        load_definition_snapshot,
        load_tag_library,
    )

    if snapshot is not None:
        if not snapshot.is_file():
            raise typer.BadParameter(
                f"definition snapshot missing: {snapshot}. "
                "Historical run without full definition_snapshot cannot be fully restored; "
                "refusing to substitute current library definitions."
            )
        snap = load_definition_snapshot(snapshot)
        if snap.get("schema") != "tagging_definition_snapshot_v1" and "tags" not in snap:
            raise typer.BadParameter(
                f"snapshot {snapshot} is not a full definition snapshot; "
                "cannot fully restore historical tag definitions "
                "(refuse to pretend current library is the historical one)."
            )
        tags = snap.get("tags") or {}
        rules = snap.get("rules") or []
        if tag_id not in tags:
            raise typer.BadParameter(
                f"tag_id {tag_id} not in snapshot (historical snapshot cannot invent current defs)"
            )
        tag = tags[tag_id]
        rule_rows = []
        frag_map = {}
        for fid, f in (snap.get("fragments") or {}).items():
            from audio_engine.core.tagging.config import FragmentDef

            frag_map[fid] = FragmentDef(
                fragment_id=str(f.get("fragment_id") or fid),
                version=str(f.get("version") or "1"),
                condition=dict(f.get("condition") or {}),
                description=str(f.get("description") or ""),
            )
        for r in rules:
            if str(r.get("tag_id")) != tag_id:
                continue
            row = dict(r)
            if expand:
                row["condition"] = expand_condition_fragments(row.get("condition"), frag_map)
            rule_rows.append(row)
        console.print_json(
            json.dumps(
                {
                    "ok": True,
                    "source": "snapshot",
                    "snapshot_path": str(snapshot.as_posix()),
                    "content_fingerprint": snap.get("content_fingerprint"),
                    "tag": tag,
                    "rules": rule_rows,
                    "lexicons": {
                        lid: snap.get("lexicons", {}).get(lid)
                        for lid in (tag.get("dependency_lexicons") or [])
                    },
                    "asr_or_acoustic_invoked": False,
                },
                ensure_ascii=False,
                default=str,
            )
        )
        return

    lib = load_tag_library(library)
    try:
        entry = lib.get(tag_id)
    except TagLibraryError as exc:
        raise typer.BadParameter(str(exc)) from exc
    frag_defs = _load_fragments({"path": str(fragments)}, base_dir=Path.cwd())
    payload = entry.as_view_dict(expand_fragments=frag_defs if expand else None)
    console.print_json(
        json.dumps(
            {"ok": True, "source": "library", "tag": payload, "asr_or_acoustic_invoked": False},
            ensure_ascii=False,
            default=str,
        )
    )


@tags_app.command("docs")
def tags_docs(
    generate: bool = typer.Option(False, "--generate", help="Generate docs/02-规范规则/tag规则库.md"),
    check: bool = typer.Option(False, "--check", help="Check whether generated doc is stale"),
    library: Path = typer.Option(Path("configs/tagging/library"), "--library", "-L"),
    fragments: Path = typer.Option(
        Path("configs/tagging/fragments_v1.yaml"), "--fragments"
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Override doc output path"
    ),
) -> None:
    """Generate or check the human-readable tag library document (no ASR / acoustic)."""
    from audio_engine.core.tagging.docs_gen import (
        check_tag_library_docs,
        generate_tag_library_docs,
    )

    if generate == check:
        raise typer.BadParameter("specify exactly one of --generate or --check")
    if generate:
        result = generate_tag_library_docs(
            library_dir=library, fragments_path=fragments, output=output
        )
    else:
        result = check_tag_library_docs(
            library_dir=library, fragments_path=fragments, doc_path=output
        )
        if result.get("stale"):
            raise typer.Exit(code=2)
    console.print_json(json.dumps(result, ensure_ascii=False))


@tags_app.command("validate")
def tags_validate(
    config: Path = typer.Option(
        Path("configs/tagging/zh_asr_multi_tag_v1.yaml"),
        "--config",
        "-c",
        help="Tagging config YAML",
    ),
) -> None:
    """Validate tags/rules/fragments/lexicons (library or inline)."""
    service = _tagging_service(config)
    console.print_json(json.dumps(service.validate(), ensure_ascii=False))


@tags_app.command("preview")
def tags_preview(
    batch: str = typer.Option(..., "--batch", help="Batch / source name"),
    config: Path = typer.Option(
        Path("configs/tagging/zh_asr_multi_tag_v1.yaml"),
        "--config",
        "-c",
    ),
    input_manifest: Optional[Path] = typer.Option(
        None, "--input", help="Input Manifest; default prepared_asr_v3_<batch>"
    ),
    evidence_mode: Optional[str] = typer.Option(
        None, "--evidence-mode", help="existing | compute_acoustic"
    ),
    work_root: Optional[Path] = typer.Option(None, "--work-root"),
    workers: Optional[int] = typer.Option(None, "--workers", "-w", min=1),
    executor: str = typer.Option("auto", "--executor", help="auto | sequential | thread | process"),
    max_in_flight: Optional[int] = typer.Option(None, "--max-in-flight", min=1),
    batch_size: int = typer.Option(32, "--batch-size", min=1),
) -> None:
    """Dry-run tagging without publishing formal snapshots."""
    from audio_engine.core.manifest import Manifest
    from audio_engine.core.source_naming import manifest_stem, resolve_existing_manifest
    from audio_engine.core.tagging.service import TaggingRunRequest

    service = _tagging_service(config)
    if input_manifest is None:
        input_manifest = Path(resolve_existing_manifest(manifest_stem("prepared_asr_v3", batch)))
    samples = list(Manifest.load(input_manifest))
    result = service.run(
        TaggingRunRequest(
            batch_id=batch,
            config_path=config,
            samples=samples,
            evidence_mode=evidence_mode,
            work_root=work_root,
            preview=True,
            publish=False,
            workers=workers,
            executor=executor,
            max_in_flight=max_in_flight,
            batch_size=batch_size,
        )
    )
    matched = sum(
        1
        for r in result.results
        for rr in r.rule_results
        if rr.ternary.value == "matched"
    )
    console.print_json(
        json.dumps(
            {
                "preview": True,
                "batch_id": batch,
                "sample_count": len(samples),
                "matched_rule_judgements": matched,
                "stats": result.stats,
                "messages": result.messages,
                "note": "preview does not write formal tag state",
            },
            ensure_ascii=False,
        )
    )


@tags_app.command("explain")
def tags_explain(
    sample_id: str = typer.Option(..., "--sample-id"),
    batch: str = typer.Option(..., "--batch"),
    config: Path = typer.Option(
        Path("configs/tagging/zh_asr_multi_tag_v1.yaml"),
        "--config",
        "-c",
    ),
    input_manifest: Optional[Path] = typer.Option(None, "--input"),
    rule_id: Optional[str] = typer.Option(None, "--rule-id"),
) -> None:
    """Explain rule judgements for one sample."""
    from audio_engine.core.manifest import Manifest
    from audio_engine.core.source_naming import manifest_stem, resolve_existing_manifest

    service = _tagging_service(config)
    if input_manifest is None:
        input_manifest = Path(resolve_existing_manifest(manifest_stem("prepared_asr_v3", batch)))
    samples = {s.id: s for s in Manifest.load(input_manifest)}
    sample = samples.get(sample_id)
    if sample is None:
        raise typer.BadParameter(f"sample not found: {sample_id}")
    console.print_json(json.dumps(service.explain(sample, rule_id=rule_id), ensure_ascii=False))


@tags_app.command("add")
def tags_add(
    batch: str = typer.Option(..., "--batch"),
    sample_id: str = typer.Option(..., "--sample-id"),
    tag_id: str = typer.Option(..., "--tag-id"),
    sha256: str = typer.Option("", "--sha256", help="Audio identity; recommended"),
    actor: str = typer.Option("cli", "--actor"),
    reason: str = typer.Option("", "--reason"),
    config: Path = typer.Option(
        Path("configs/tagging/zh_asr_multi_tag_v1.yaml"),
        "--config",
        "-c",
    ),
    work_root: Optional[Path] = typer.Option(None, "--work-root"),
) -> None:
    service = _tagging_service(config)
    console.print_json(
        json.dumps(
            service.add_tag(
                batch_id=batch,
                sample_id=sample_id,
                tag_id=tag_id,
                audio_sha256=sha256,
                actor=actor,
                reason=reason,
                work_root=work_root,
            ),
            ensure_ascii=False,
        )
    )


@tags_app.command("remove")
def tags_remove(
    batch: str = typer.Option(..., "--batch"),
    sample_id: str = typer.Option(..., "--sample-id"),
    tag_id: str = typer.Option(..., "--tag-id"),
    sha256: str = typer.Option("", "--sha256"),
    actor: str = typer.Option("cli", "--actor"),
    reason: str = typer.Option("", "--reason"),
    config: Path = typer.Option(
        Path("configs/tagging/zh_asr_multi_tag_v1.yaml"),
        "--config",
        "-c",
    ),
    work_root: Optional[Path] = typer.Option(None, "--work-root"),
) -> None:
    """Remove manual add and create persistent block."""
    service = _tagging_service(config)
    console.print_json(
        json.dumps(
            service.remove_tag(
                batch_id=batch,
                sample_id=sample_id,
                tag_id=tag_id,
                audio_sha256=sha256,
                actor=actor,
                reason=reason,
                work_root=work_root,
            ),
            ensure_ascii=False,
        )
    )


@tags_app.command("restore")
def tags_restore(
    batch: str = typer.Option(..., "--batch"),
    sample_id: str = typer.Option(..., "--sample-id"),
    tag_id: str = typer.Option(..., "--tag-id"),
    sha256: str = typer.Option("", "--sha256"),
    actor: str = typer.Option("cli", "--actor"),
    reason: str = typer.Option("", "--reason"),
    config: Path = typer.Option(
        Path("configs/tagging/zh_asr_multi_tag_v1.yaml"),
        "--config",
        "-c",
    ),
    work_root: Optional[Path] = typer.Option(None, "--work-root"),
) -> None:
    """Clear manual block so auto sources can show again."""
    service = _tagging_service(config)
    console.print_json(
        json.dumps(
            service.restore_tag(
                batch_id=batch,
                sample_id=sample_id,
                tag_id=tag_id,
                audio_sha256=sha256,
                actor=actor,
                reason=reason,
                work_root=work_root,
            ),
            ensure_ascii=False,
        )
    )


@tags_app.command("retract-manual")
def tags_retract_manual(
    batch: str = typer.Option(..., "--batch"),
    sample_id: str = typer.Option(..., "--sample-id"),
    tag_id: str = typer.Option(..., "--tag-id"),
    sha256: str = typer.Option("", "--sha256"),
    actor: str = typer.Option("cli", "--actor"),
    reason: str = typer.Option("", "--reason"),
    config: Path = typer.Option(
        Path("configs/tagging/zh_asr_multi_tag_v1.yaml"),
        "--config",
        "-c",
    ),
    work_root: Optional[Path] = typer.Option(None, "--work-root"),
) -> None:
    """Retract manual add only (no block)."""
    service = _tagging_service(config)
    console.print_json(
        json.dumps(
            service.retract_manual(
                batch_id=batch,
                sample_id=sample_id,
                tag_id=tag_id,
                audio_sha256=sha256,
                actor=actor,
                reason=reason,
                work_root=work_root,
            ),
            ensure_ascii=False,
        )
    )


@tags_app.command("export")
def tags_export(
    input_manifest: Path = typer.Option(..., "--input", help="Tagged Manifest"),
    output: Path = typer.Option(..., "--output", "-o"),
    config: Path = typer.Option(
        Path("configs/tagging/zh_asr_multi_tag_v1.yaml"),
        "--config",
        "-c",
    ),
    include_all: Optional[list[str]] = typer.Option(
        None, "--include-all", help="Must contain all of these tags"
    ),
    include_any: Optional[list[str]] = typer.Option(
        None, "--include-any", help="Must contain any of these tags"
    ),
    exclude_tag: Optional[list[str]] = typer.Option(
        None, "--exclude", help="Exclude samples with any of these tags"
    ),
    require_unknown: bool = typer.Option(False, "--require-unknown"),
    require_manual_block: bool = typer.Option(False, "--require-manual-block"),
    sort_by_dnsmos_sig: bool = typer.Option(
        False,
        "--sort-by-dnsmos-sig",
        help="Sort by successful finite DNSMOS SIG ascending; keep unavailable scores last",
    ),
) -> None:
    from audio_engine.core.manifest import Manifest

    service = _tagging_service(config)
    samples = list(Manifest.load(input_manifest))
    console.print_json(
        json.dumps(
            service.export_filtered(
                samples,
                output=output,
                include_all=include_all,
                include_any=include_any,
                exclude_tags=exclude_tag,
                require_unknown=require_unknown,
                require_manual_block=require_manual_block,
                sort_by_dnsmos_sig=sort_by_dnsmos_sig,
            ),
            ensure_ascii=False,
        )
    )


@tags_app.command("run")
def tags_run(
    batch: str = typer.Option(..., "--batch"),
    config: Path = typer.Option(
        Path("configs/tagging/zh_asr_multi_tag_v1.yaml"),
        "--config",
        "-c",
    ),
    input_manifest: Optional[Path] = typer.Option(None, "--input"),
    evidence_mode: Optional[str] = typer.Option(None, "--evidence-mode"),
    resume_run_id: Optional[str] = typer.Option(None, "--resume-run-id"),
    work_root: Optional[Path] = typer.Option(None, "--work-root"),
    rule_id: Optional[list[str]] = typer.Option(None, "--rule-id"),
    sample_id: Optional[list[str]] = typer.Option(None, "--sample-id"),
    workers: Optional[int] = typer.Option(None, "--workers", "-w", min=1),
    executor: str = typer.Option("auto", "--executor", help="auto | sequential | thread | process"),
    max_in_flight: Optional[int] = typer.Option(None, "--max-in-flight", min=1),
    checkpoint_every: int = typer.Option(100, "--checkpoint-every", min=1),
    batch_size: int = typer.Option(32, "--batch-size", min=1),
    engine_workers: Optional[str] = typer.Option(None, "--engine-workers", help='JSON mapping: {"vad":4,"dnsmos":4,"energy":8}'),
    engine_max_in_flight: Optional[str] = typer.Option(None, "--engine-max-in-flight", help="JSON mapping of per-engine in-flight limits"),
    engine_retries: int = typer.Option(0, "--engine-retries", min=0),
) -> None:
    """Service-layer tagging run (same logic as pipeline). Prefer pipeline for production."""
    from audio_engine.core.manifest import Manifest
    from audio_engine.core.source_naming import manifest_stem, resolve_existing_manifest
    from audio_engine.core.tagging.service import TaggingRunRequest

    service = _tagging_service(config)
    if input_manifest is None:
        input_manifest = Path(resolve_existing_manifest(manifest_stem("prepared_asr_v3", batch)))
    samples = list(Manifest.load(input_manifest))
    result = service.run(
        TaggingRunRequest(
            batch_id=batch,
            config_path=config,
            samples=samples,
            evidence_mode=evidence_mode,
            work_root=work_root,
            resume_run_id=resume_run_id,
            rule_ids=rule_id,
            sample_ids=sample_id,
            workers=workers,
            executor=executor,
            max_in_flight=max_in_flight,
            checkpoint_every=checkpoint_every,
            batch_size=batch_size,
            engine_workers=_tagging_engine_limits(engine_workers, "--engine-workers"),
            engine_max_in_flight=_tagging_engine_limits(engine_max_in_flight, "--engine-max-in-flight"),
            engine_retries=engine_retries,
            retain_results=False,
            preview=False,
            publish=True,
            summary_xlsx=Path(f"data/exports/summary_multi_tag_v1_{batch}.xlsx"),
            output_manifest=manifest_path("tagged_multi_tag_v1", batch),
        )
    )
    console.print_json(
        json.dumps(
            {
                "batch_id": result.batch_id,
                "run_id": result.run_id,
                "snapshot_id": result.snapshot_id,
                "sample_count": len(result.samples),
                "stats": result.stats,
                "published": result.published,
                "work_dir": result.work_dir,
                "tagging_run_dir": result.run_dir,
            },
            ensure_ascii=False,
        )
    )


tagging_app = typer.Typer(help="Tagging migration and free_tags_v2 scaffolding (044)")
app.add_typer(tagging_app, name="tagging")


@tagging_app.command("migrate-config")
def tagging_migrate_config(
    from_path: Path = typer.Option(
        ...,
        "--from",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Legacy tagging YAML with selection_config",
    ),
    to_path: Path = typer.Option(
        ...,
        "--to",
        help="Output free_tags_v2 tagging YAML path",
    ),
    evidence_out: Optional[Path] = typer.Option(
        None,
        "--evidence-out",
        help="Evidence YAML path (default: configs/tagging/evidence/zh_asr_families_v2.yaml)",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Preview migration without writing files",
    ),
) -> None:
    """Migrate selection-coupled tagging config to independent free_tags_v2 layout."""
    from audio_engine.core.tagging.migrate import migrate_tagging_config

    report = migrate_tagging_config(
        from_path,
        to_path,
        dry_run=dry_run,
        evidence_out=evidence_out,
    )
    console.print_json(json.dumps(report, ensure_ascii=False, default=str))


@tagging_app.command("migrate-state")
def tagging_migrate_state(
    from_work: Path = typer.Option(
        ...,
        "--from-work",
        exists=True,
        file_okay=False,
        help="Source runs/tagging/<batch>/<policy>/ work directory",
    ),
    to_work: Path = typer.Option(
        ...,
        "--to-work",
        help="Target free_tags_v2 work directory",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Preview file copies only",
    ),
) -> None:
    """Copy tag_state / manual_ops between policy work directories."""
    from audio_engine.core.tagging.migrate import migrate_manual_tag_state

    report = migrate_manual_tag_state(from_work, to_work, dry_run=dry_run)
    console.print_json(json.dumps(report, ensure_ascii=False, default=str))


def main() -> None:
    """Console entry point for setuptools / typer."""
    load_dotenv()
    app()


if __name__ == "__main__":
    main()
