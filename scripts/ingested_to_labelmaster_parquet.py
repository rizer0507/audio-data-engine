#!/usr/bin/env python3
# coding=utf-8
"""把 ingested（或同类引擎）parquet 转成 audio-label-master 可「转换 parquet」导入的包。

避免平台报错：
  source_audio_id must not equal child sample_id

规则：
- 真 VAD 切段（is_vad_segment=true 且 source_audio_id 存在且 ≠ sample.id）：
  保留切段标记；补顶层 business_record_id=source_audio_id；播放靠 audio.resampled_16k。
- 父源 / 预切通配 / id 与 source_audio_id 相同：
  降为 legacy 整段：is_vad_segment=false（扁平列 + labels JSON）；
  source_path 改为 audio.resampled_16k（避免 .pcm 被当成播放路径）；
  business_record_id = source_audio_id 或 id。

示例::

  python scripts/ingested_to_labelmaster_parquet.py \\
    --input datasets/stage1/ingested/cuishou-13-19/ingested_cuishou-13-19.parquet

  python scripts/ingested_to_labelmaster_parquet.py \\
    --input /path/to/ingested_xxx.parquet \\
    --output /path/to/ingested_xxx_labelmaster.parquet \\
    --batch cuishou-13-19
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value != value:  # NaN
        return ""
    text = str(value)
    return text


def _parse_obj(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        text = value.strip()
        if not text or text in ("{}", "null", "None"):
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


def _as_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "null", "none"):
            return None
        if text == "true":
            return True
        if text == "false":
            return False
    return None


def _resampled_path(row: dict[str, Any]) -> str:
    audio = _parse_obj(row.get("audio"))
    for key in ("ingested", "resampled_16k", "resampled_8k", "pcm_wav"):
        path = _cell(audio.get(key))
        if path:
            return path
    for flat in (
        "audio.ingested",
        "audio.resampled_16k",
        "audio.resampled_8k",
        "audio.pcm_wav",
    ):
        path = _cell(row.get(flat))
        if path:
            return path
    return ""


def _source_audio_id(row: dict[str, Any], labels: dict[str, Any]) -> str:
    for key in ("label_source_audio_id", "source_audio_id"):
        text = _cell(row.get(key))
        if text:
            return text
    return _cell(labels.get("source_audio_id"))


def _is_vad_segment(row: dict[str, Any], labels: dict[str, Any]) -> bool:
    for key in ("label_is_vad_segment", "is_vad_segment"):
        flag = _as_bool(row.get(key))
        if flag is not None:
            return flag
    flag = _as_bool(labels.get("is_vad_segment"))
    return bool(flag)


def convert_row(row: dict[str, Any], *, batch: str | None) -> dict[str, Any]:
    out = dict(row)
    sample_id = _cell(out.get("id") or out.get("sample_id"))
    if not sample_id:
        raise ValueError("row missing id/sample_id")

    labels = _parse_obj(out.get("labels"))
    audio = _parse_obj(out.get("audio"))
    wav = _resampled_path(out)
    if not wav:
        raise ValueError(f"{sample_id}: missing audio.ingested (and no legacy resampled_*/pcm_wav)")

    parent_id = _source_audio_id(out, labels)
    is_segment = _is_vad_segment(out, labels)
    true_child = bool(is_segment and parent_id and parent_id != sample_id)

    if true_child:
        # Real VAD child: keep segment contract; parent key for context.
        labels["is_vad_segment"] = True
        if parent_id:
            labels["source_audio_id"] = parent_id
        out["label_is_vad_segment"] = True
        if "label_source_audio_id" in out or parent_id:
            out["label_source_audio_id"] = parent_id
        out["business_record_id"] = parent_id
        # Do not point source_path at playable child; convert defaults to audio.resampled_16k.
    else:
        # Parent / presegmented / id==source_audio_id → legacy whole-file unit.
        labels["is_vad_segment"] = False
        out["label_is_vad_segment"] = False
        out["source_path"] = wav
        brid = parent_id or sample_id
        out["business_record_id"] = brid
        if brid and not _cell(labels.get("source_audio_id")):
            labels["source_audio_id"] = brid
        if "label_source_audio_id" in out and not _cell(out.get("label_source_audio_id")):
            out["label_source_audio_id"] = brid

    if audio.get("ingested") != wav:
        audio["ingested"] = wav
    # Keep legacy key for older label-master importers that still look up resampled_16k.
    if audio.get("resampled_16k") != wav:
        audio["resampled_16k"] = wav
    out["audio"] = json.dumps(audio, ensure_ascii=False)
    out["labels"] = json.dumps(labels, ensure_ascii=False)

    if batch is not None:
        out["batch"] = batch

    return out


def default_output_path(input_path: Path) -> Path:
    stem = input_path.stem
    if stem.endswith("_labelmaster"):
        return input_path
    return input_path.with_name(f"{stem}_labelmaster.parquet")


def convert_table(
    table: pa.Table,
    *,
    batch: str | None,
) -> tuple[pa.Table, dict[str, int]]:
    rows = table.to_pylist()
    stats = {
        "rows": len(rows),
        "legacy": 0,
        "vad_segment": 0,
    }
    out_rows: list[dict[str, Any]] = []
    for i, row in enumerate(rows, 1):
        try:
            converted = convert_row(row, batch=batch)
        except ValueError as exc:
            raise ValueError(f"row {i}: {exc}") from exc
        if converted.get("label_is_vad_segment") is True:
            stats["vad_segment"] += 1
        else:
            stats["legacy"] += 1
        out_rows.append(converted)

    # Keep stable column order: original cols, then any new ones (business_record_id/batch).
    original = list(table.schema.names)
    extra = [c for c in ("business_record_id", "batch") if any(c in r for r in out_rows)]
    ordered: list[str] = []
    if "id" in original:
        ordered.append("id")
        if "business_record_id" in extra:
            ordered.append("business_record_id")
        ordered.extend(c for c in original if c != "id" and c not in ordered)
    else:
        ordered = list(original)
    for c in extra:
        if c not in ordered:
            ordered.append(c)
    # from_pylist may widen types; fine for label-master convert.
    new_table = pa.Table.from_pylist(out_rows)
    # Reorder when possible
    present = [c for c in ordered if c in new_table.schema.names]
    rest = [c for c in new_table.schema.names if c not in present]
    new_table = new_table.select(present + rest)
    return new_table, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert ingested parquet to audio-label-master import package"
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="ingested_*.parquet")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="default: <input_stem>_labelmaster.parquet beside input",
    )
    parser.add_argument(
        "--batch",
        default=None,
        help="optional unified batch column for single-pool convert",
    )
    parser.add_argument("--dry-run", action="store_true", help="print stats only")
    args = parser.parse_args(argv)

    src = args.input.expanduser().resolve()
    if not src.is_file():
        print(f"ERROR: input not found: {src}", file=sys.stderr)
        return 2
    out = (args.output.expanduser().resolve() if args.output else default_output_path(src))

    table = pq.read_table(src)
    new_table, stats = convert_table(table, batch=args.batch)
    print(f"input:  {src}")
    print(f"rows:   {stats['rows']}")
    print(f"legacy: {stats['legacy']}  (is_vad_segment=false; avoids id==source_audio_id)")
    print(f"vad:    {stats['vad_segment']}  (true child segments kept)")
    if args.batch:
        print(f"batch:  {args.batch}")
    if args.dry_run:
        print("dry-run: not writing")
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(new_table, out)
    print(f"wrote:  {out}")
    print(
        "import tip: 转换 parquet；legacy 行用整段/legacy；"
        "真切段行用 vad_segment + audio.resampled_16k；预标注选自 transcripts.*"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
