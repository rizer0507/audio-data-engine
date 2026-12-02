#!/usr/bin/env python3
"""把已切段入库清单写成 045 默认会认的 segments_*（不重跑 VAD）。

适用：源 wav 已经是 VAD 切段，只跑过 ``audio_ingest``，希望
``qwen_asr_batch --source-name <BATCH>`` 能解析到
``datasets/stage1/segments/<BATCH>/segments_<BATCH>.parquet``。

行为：
- 保留 ``sample.id`` 与 ``audio.ingested``（不复制 / 重切 wav；旧数据可回退 resampled_16k）
- ``labels.source_audio_id = sample.id``
- ``labels.is_vad_segment = True``
- ``labels.vad_processing_version = presegmented_passthrough/v1``
  （明示非 FSMN 真实切段产物）
- 缺 ``original_audio_sha256`` 时用 ``sample.sha256`` 补齐

不覆盖 DNSMOS / evidence_join 正式契约；那些链路需要真实 VAD 字段时请另跑切段。

示例::

    python scripts/promote_ingested_to_segments.py --source-name "$BATCH"
    python scripts/promote_ingested_to_segments.py --source-name "$BATCH" --dry-run
    python scripts/promote_ingested_to_segments.py --source-name "$BATCH" --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from audio_engine.core.manifest import Manifest  # noqa: E402
from audio_engine.core.sample import Sample  # noqa: E402
from audio_engine.core.source_naming import (  # noqa: E402
    manifest_path,
    manifest_stem,
    resolve_existing_manifest,
    validate_source_name,
)

PASS_THROUGH_VERSION = "presegmented_passthrough/v1"
SCRIPT_NAME = "promote_ingested_to_segments"
SCRIPT_VERSION = "1.0.0"


def _resolve_input(batch: str, override: Path | None) -> Path:
    if override is not None:
        path = Path(override)
        if not path.is_file():
            raise FileNotFoundError(f"--input-manifest not found: {path}")
        return path.resolve()
    return resolve_existing_manifest(manifest_stem("ingested", batch)).resolve()


def _resolve_output(batch: str, override: Path | None) -> Path:
    if override is not None:
        return Path(override).resolve()
    return Path(manifest_path("segments", batch)).resolve()


def _promote_sample(sample: Sample) -> Sample:
    out = sample.model_copy(deep=True)
    audio = out.audio if isinstance(out.audio, dict) else {}
    if not isinstance(out.audio, dict):
        raise ValueError(f"sample {out.id}: audio must be object, got {type(out.audio)}")
    playable = str(audio.get("ingested") or audio.get("resampled_16k") or "").strip()
    if not playable:
        raise ValueError(f"sample {out.id}: missing audio.ingested (and no resampled_16k fallback)")
    audio["ingested"] = playable

    labels = dict(out.labels) if isinstance(out.labels, dict) else {}
    existing_parent = labels.get("source_audio_id")
    if existing_parent is not None and str(existing_parent).strip():
        if str(existing_parent).strip() != str(out.id):
            raise ValueError(
                f"sample {out.id}: labels.source_audio_id={existing_parent!r} "
                f"differs from sample.id; refusing silent rewrite"
            )
    labels["source_audio_id"] = str(out.id)
    labels["is_vad_segment"] = True
    labels["vad_processing_version"] = PASS_THROUGH_VERSION
    if not str(labels.get("original_audio_sha256") or "").strip():
        if not str(out.sha256 or "").strip():
            raise ValueError(
                f"sample {out.id}: missing sha256 and labels.original_audio_sha256"
            )
        labels["original_audio_sha256"] = str(out.sha256)
    out.labels = labels
    out.audio = audio
    out.add_lineage(
        SCRIPT_NAME,
        SCRIPT_VERSION,
        {
            "note": "ingested pre-segmented wav promoted to segments_* path; no FSMN cut",
            "vad_processing_version": PASS_THROUGH_VERSION,
        },
        input_key="ingested",
        output_key="ingested",
        output_path=playable,
    )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--source-name", required=True, help="批次名，与 ingest 时一致")
    parser.add_argument(
        "--input-manifest",
        type=Path,
        default=None,
        help="覆盖默认 ingested_<BATCH>.parquet",
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=None,
        help="覆盖默认 segments_<BATCH>.parquet",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印路径与行数，不写盘",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="输出已存在时覆盖",
    )
    args = parser.parse_args(argv)

    batch = validate_source_name(args.source_name)
    try:
        input_path = _resolve_input(batch, args.input_manifest)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    output_path = _resolve_output(batch, args.output_manifest)

    manifest = Manifest.load(input_path)
    if not manifest.samples:
        print(f"[ERROR] empty ingest manifest: {input_path}", file=sys.stderr)
        return 1

    try:
        promoted = [_promote_sample(sample) for sample in manifest.samples]
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(f"batch={batch}")
    print(f"input={input_path}")
    print(f"output={output_path}")
    print(f"rows={len(promoted)}")
    print(f"vad_processing_version={PASS_THROUGH_VERSION}")

    if args.dry_run:
        print("dry-run: not written")
        return 0

    if output_path.is_file() and not args.force:
        print(
            f"[ERROR] output exists (pass --force to overwrite): {output_path}",
            file=sys.stderr,
        )
        return 1

    Manifest(promoted).save(output_path)
    print(f"wrote {len(promoted)} samples -> {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
