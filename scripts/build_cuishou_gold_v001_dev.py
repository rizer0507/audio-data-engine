#!/usr/bin/env python3
# coding=utf-8
"""从 0521-eval ingested parquet 抽样写出 cuishou gold_dev_v001。

口径（与既定方案一致）:
  - 源: ingested_0521-eval.parquet（label_gold_text，已补标点）
  - 过滤: 0 < duration < 10 且非空金标
  - 排除: trial_cuishou_v005 的 3000 条 train-time eval（sample_map split=dev）
  - 抽样: 10000，种子 42:cuishou:gold_dev_v001
  - 产出: datasets/stage1/derived/gold_cuishou_dev_v001.parquet
  - 分类: 全部 auto_gold（本池不含空金标）

供:
  bash scripts/run_asr_eval.sh cuishou lora v001

服务器示例（audio-data-engine 仓库根）:
  python scripts/build_cuishou_gold_v001_dev.py
  python scripts/build_cuishou_gold_v001_dev.py --parquet /path/to/ingested_0521-eval.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audio_engine.core.eval_ready import inspect_eval_manifest  # noqa: E402
from audio_engine.core.manifest import Manifest  # noqa: E402
from audio_engine.core.sample import LineageEntry, Sample  # noqa: E402

TRAIN_REPO = Path(
    os.environ.get(
        "CUISHOU_TRAIN_REPO",
        str(ROOT.parent / "audio-qwen3-asr-train"),
    )
).expanduser()
DEFAULT_PARQUET = Path(
    os.environ.get(
        "CUISHOU_EVAL_PARQUET",
        str(Path(r"F:/daily/1130/ingested_0521-eval.parquet")),
    )
).expanduser()
DEFAULT_EXCLUDE_MAP = Path(
    os.environ.get(
        "CUISHOU_EXCLUDE_SAMPLE_MAP",
        str(
            TRAIN_REPO
            / "data"
            / "training_sets"
            / "exploratory"
            / "cuishou"
            / "train_v005"
            / "sample_map.jsonl"
        ),
    )
).expanduser()

DERIVED = ROOT / "datasets" / "stage1" / "derived"
OUT = DERIVED / "gold_cuishou_dev_v001.parquet"
XLSX = ROOT / "tmp" / "1130" / "gold_cuishou_dev_v001.xlsx"
THEME = "cuishou"
DATASET_ID = "cuishou_0521_eval_gold_dev_v001"
SPLIT = "dev"
DEV_SIZE = 10000
DEV_SEED = 42
DEV_SEED_LABEL = "42:cuishou:gold_dev_v001"
MIN_DURATION_S = 0.0
MAX_DURATION_S = 10.0


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cell(value: Any) -> str:
    if value is None:
        return ""
    try:
        if value != value:  # NaN
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if text.lower() in {"nan", "none"}:
        return ""
    return text


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    text = _cell(value)
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _audio_path(raw_audio: Any, source_path: str) -> str:
    obj = _as_dict(raw_audio)
    for key in ("pcm_wav", "resampled_16k", "raw"):
        value = _cell(obj.get(key))
        if value:
            return value
    source = _cell(source_path)
    if source:
        return source
    raise ValueError("missing audio path")


def _load_xlsx_module():
    path = ROOT / "scripts" / "eval_asr_xlsx.py"
    spec = importlib.util.spec_from_file_location("eval_asr_xlsx", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_exclude_ids(path: Path) -> set[str]:
    if not path.is_file():
        raise SystemExit(f"[ERROR] 缺少排除用 sample_map: {path}")
    out: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if _cell(row.get("split")) != "dev":
            continue
        sid = _cell(row.get("sample_id"))
        if sid:
            out.add(sid)
    if not out:
        raise SystemExit(f"[ERROR] sample_map 无 dev 可排除: {path}")
    return out


def _stable_rng(seed_label: str) -> random.Random:
    digest = hashlib.sha256(seed_label.encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _select_pool(
    parquet_path: Path,
    exclude_ids: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    table = pq.read_table(
        parquet_path,
        columns=["id", "source_path", "sha256", "duration", "audio", "label_gold_text"],
    )
    pool: list[dict[str, Any]] = []
    stats = {
        "parquet_rows": table.num_rows,
        "empty_gold": 0,
        "duration_filtered": 0,
        "excluded_v005_dev": 0,
    }
    for i in range(table.num_rows):
        gold = _cell(table.column("label_gold_text")[i].as_py())
        if not gold:
            stats["empty_gold"] += 1
            continue
        duration = table.column("duration")[i].as_py()
        try:
            duration_f = float(duration) if duration not in (None, "") else None
        except (TypeError, ValueError):
            duration_f = None
        if duration_f is None or not (MIN_DURATION_S < duration_f < MAX_DURATION_S):
            stats["duration_filtered"] += 1
            continue
        source_path = _cell(table.column("source_path")[i].as_py())
        sample_id = Path(source_path).stem if source_path else _cell(table.column("id")[i].as_py())
        if sample_id in exclude_ids:
            stats["excluded_v005_dev"] += 1
            continue
        pool.append(
            {
                "id": _cell(table.column("id")[i].as_py()) or sample_id,
                "sample_id": sample_id,
                "source_path": source_path,
                "sha256": _cell(table.column("sha256")[i].as_py()),
                "duration": duration_f,
                "audio": table.column("audio")[i].as_py(),
                "gold_text": gold,
            }
        )
    stats["pool_size"] = len(pool)
    return pool, stats


def build_gold(args: argparse.Namespace) -> None:
    parquet_path = Path(args.parquet)
    exclude_map = Path(args.exclude_sample_map)
    if not parquet_path.is_file():
        raise SystemExit(f"[ERROR] 缺少 parquet: {parquet_path}")

    exclude_ids = _load_exclude_ids(exclude_map)
    pool, pool_stats = _select_pool(parquet_path, exclude_ids)
    if len(pool) < DEV_SIZE:
        raise SystemExit(f"[ERROR] 合格池不足: {len(pool)} < {DEV_SIZE}; stats={pool_stats}")

    rng = _stable_rng(DEV_SEED_LABEL)
    chosen = rng.sample(pool, DEV_SIZE)
    chosen = sorted(chosen, key=lambda item: item["sample_id"])

    xlsx_mod = _load_xlsx_module()
    samples: list[Sample] = []
    bucket_counts: dict[str, int] = {}
    seen: set[str] = set()

    for row in chosen:
        sample_id = row["sample_id"]
        if sample_id in seen:
            raise SystemExit(f"[ERROR] 重复 sample_id: {sample_id}")
        seen.add(sample_id)
        audio_path = _audio_path(row["audio"], row["source_path"])
        gold = row["gold_text"]
        bucket = "auto_gold"
        labels: dict[str, Any] = {
            "gold_text": gold,
            "label": gold,
            "decision": "accept",
            "annotation_state": "human_accepted",
            "is_human_verified": True,
            "label_tier": "gold",
            "label_source": "human",
            "gold_source": "paired_txt_punctuated",
            "source_gold_kind": "speech",
            "type": "speech",
            "eval_type": bucket,
            "eval_type_split": True,
            "exclude_from_training": False,
            "eval_split": SPLIT,
            "eval_origin": "0521_eval_random_10k_excl_v005_dev",
            "export_id": "gold_dev_v001",
            "source_component": "paired_speech",
            "selection_bucket": bucket,
            "noise_kind": "",
        }
        samples.append(
            Sample(
                id=sample_id,
                source_path=audio_path,
                sha256=row["sha256"],
                sample_rate=16000,
                channels=1,
                duration=row["duration"],
                audio={"resampled_16k": audio_path},
                transcripts={
                    "qwen_1": {
                        "text": gold,
                        "model": "qwen3-asr",
                        "version": "label_gold_text_punctuated",
                    }
                },
                labels=labels,
                lineage=[
                    LineageEntry(
                        operator="build_cuishou_gold_v001_dev",
                        version="v1",
                        params={
                            "dataset": DATASET_ID,
                            "theme": THEME,
                            "parquet": str(parquet_path),
                            "exclude_sample_map": str(exclude_map),
                            "exclude_count": len(exclude_ids),
                            "seed": DEV_SEED_LABEL,
                            "dev_size": DEV_SIZE,
                            "duration": f"{MIN_DURATION_S} < d < {MAX_DURATION_S}",
                            "eval_type": bucket,
                        },
                    )
                ],
            )
        )
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(samples)
    manifest.save(OUT)
    manifest.save(OUT.with_suffix(".jsonl"))

    report = inspect_eval_manifest(OUT, require_formal_gold=True)
    if report.errors:
        raise SystemExit("[ERROR] 正式评测门禁未过:\n" + "\n".join(report.errors))

    gold_rows = xlsx_mod.load_gold_rows(OUT)
    type_counts = Counter(row["type"] for row in gold_rows)
    if type_counts.get("") or set(type_counts) - {"auto_gold", "hardcase", "non_speech"}:
        raise SystemExit(f"[ERROR] 评测金标分类异常: {dict(type_counts)}")
    if dict(type_counts) != dict(bucket_counts):
        raise SystemExit(
            f"[ERROR] 写出分类不一致: gold={dict(type_counts)} expected={bucket_counts}"
        )
    empty_refs = sum(not row["reference"] for row in gold_rows)
    if empty_refs != 0:
        raise SystemExit(f"[ERROR] 本版不应有空参考，实际 {empty_refs}")

    detail = pd.DataFrame(
        [
            {
                "id": row["id"],
                "type": row["type"],
                "gold_text": row["label"],
                "candidate_text": row["candidate_text"],
                "wav_path": row["wav_path"],
            }
            for row in gold_rows
        ]
    )
    summary_rows = [
        {"项": "评测条数", "值": len(samples)},
        {"项": "auto_gold", "值": bucket_counts.get("auto_gold", 0)},
        {"项": "non_speech", "值": 0},
        {"项": "种子", "值": DEV_SEED_LABEL},
        {"项": "排除 v005 train-eval", "值": pool_stats["excluded_v005_dev"]},
        {"项": "合格池", "值": pool_stats["pool_size"]},
    ]
    notes = pd.DataFrame(
        [
            ("金标", str(OUT)),
            ("来源", str(parquet_path)),
            ("排除", str(exclude_map)),
            ("命令", "bash scripts/run_asr_eval.sh cuishou lora v001"),
            (
                "范围",
                f"0521-eval 随机 {DEV_SIZE}；0<duration<10；排除 train_v005 的 {len(exclude_ids)} 条 dev。",
            ),
            ("分类", "label_eval_type_split=true；本版全为 auto_gold。"),
            ("金标文本", "label_gold_text（已补标点）。"),
            ("音频", "audio.resampled_16k / pcm_wav 绝对路径。"),
        ],
        columns=["字段/口径", "说明"],
    )
    XLSX.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(XLSX, engine="openpyxl") as writer:
        pd.DataFrame(summary_rows).to_excel(writer, index=False, sheet_name="汇总")
        detail.to_excel(writer, index=False, sheet_name="明细")
        notes.to_excel(writer, index=False, sheet_name="说明")

    meta = {
        "created_at": _now_iso(),
        "name": "cuishou_dev_v001",
        "theme": THEME,
        "purpose": "eval_source",
        "sample_count": len(samples),
        "bucket_counts": bucket_counts,
        "empty_reference_count": empty_refs,
        "eval_type_split": True,
        "seed": DEV_SEED_LABEL,
        "numeric_seed_note": DEV_SEED,
        "source": {
            "parquet": str(parquet_path),
            "exclude_sample_map": str(exclude_map),
            "exclude_ids": len(exclude_ids),
            "pool_stats": pool_stats,
            "split": SPLIT,
        },
        "type_policy": "全部 speech/auto_gold；字准表可按 auto_gold 划分。",
        "next": "bash scripts/run_asr_eval.sh cuishou lora v001",
    }
    OUT.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] samples={len(samples)} buckets={bucket_counts} empty_ref={empty_refs}")
    print(f"[OK] pool_stats={pool_stats}")
    print(f"[OK] gold {OUT}")
    print(f"[OK] xlsx {XLSX}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build gold_cuishou_dev_v001")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--exclude-sample-map", type=Path, default=DEFAULT_EXCLUDE_MAP)
    args = parser.parse_args()
    build_gold(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
