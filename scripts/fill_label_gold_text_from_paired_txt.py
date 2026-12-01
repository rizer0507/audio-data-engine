#!/usr/bin/env python3
# coding=utf-8
"""把同名 txt 金标写入 ingested 验证集 parquet 的 label_gold_text。

默认面向 cuishou 0521-eval：
  parquet : /data2/data-cp/lizi/audio-data-engine/datasets/stage1/ingested/0521-eval/ingested_0521-eval.parquet
  media   : /data2/data-cp/datasets/asr_datasets/cuishou/0521-eval   （*.wav + 同名 *.txt）

对齐键（按行依次尝试，直到命中同名 txt）：
  1) id
  2) Path(source_path).stem
  3) Path(audio.resampled_16k).stem（audio 可为 dict 或 JSON 字符串）

只改写 label_gold_text；若表内有 labels 列，则同步 labels.gold_text，
保证与扁平列一致。不改其他 label_*。缺同名 txt 则报错退出。

服务器示例（仓库根）:
  python scripts/fill_label_gold_text_from_paired_txt.py

可用环境变量覆盖路径:
  EVAL_PARQUET=/path/to/ingested_0521-eval.parquet
  MEDIA_DIR=/path/to/wav_txt_dir
  OUT_PARQUET=/path/to/output.parquet   # 省略则原地覆盖（先备份）
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

CST = timezone(timedelta(hours=8))

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[1]

DEFAULT_PARQUET = Path(
    "/data2/data-cp/lizi/audio-data-engine/datasets/stage1/ingested/0521-eval/"
    "ingested_0521-eval.parquet"
)
DEFAULT_MEDIA_DIR = Path("/data2/data-cp/datasets/asr_datasets/cuishou/0521-eval")


def _now_stamp() -> str:
    return datetime.now(CST).strftime("%Y%m%dT%H%M%S")


def _log(msg: str) -> None:
    print(msg, flush=True)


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


def _stem(path_like: Any) -> str:
    text = _cell(path_like)
    if not text:
        return ""
    return Path(text).stem


def _read_label(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    return raw.lstrip("\ufeff").strip()


def _index_txt(media_dir: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    scanned = 0
    for path in media_dir.iterdir():
        scanned += 1
        if scanned == 1 or scanned % 5000 == 0:
            _log(f"[progress] 扫描 media: scanned={scanned} txt={len(mapping)}")
        if not path.is_file() or path.suffix.lower() != ".txt":
            continue
        stem = path.stem
        if stem in mapping:
            raise SystemExit(f"[ERROR] media 目录重复 txt stem: {stem}")
        mapping[stem] = path
    _log(f"[progress] media 扫描完成: scanned={scanned} txt={len(mapping)}")
    return mapping


def _candidate_stems(row: dict[str, Any]) -> list[tuple[str, str]]:
    """Ordered (stem, how) candidates; duplicates kept only once."""
    ordered: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(stem: str, how: str) -> None:
        if not stem or stem in seen:
            return
        seen.add(stem)
        ordered.append((stem, how))

    _add(_cell(row.get("id")), "id")
    _add(_stem(row.get("source_path")), "source_path")
    audio = _as_dict(row.get("audio"))
    _add(_stem(audio.get("resampled_16k")), "audio.resampled_16k")
    return ordered


def _match_txt(
    row: dict[str, Any],
    txt_by_stem: dict[str, Path],
) -> tuple[str, str, Path] | None:
    for stem, how in _candidate_stems(row):
        txt_path = txt_by_stem.get(stem)
        if txt_path is not None:
            return stem, how, txt_path
    return None


def _prompt_path(label: str, default: Path) -> Path:
    print(f"{label}")
    print(f"  默认: {default}")
    typed = input("  回车沿用 / 或输入新绝对路径: ").strip().strip('"')
    if not typed:
        return default
    return Path(typed).expanduser()


def _confirm(
    parquet_path: Path,
    media_dir: Path,
    out_path: Path,
) -> tuple[Path, Path, Path]:
    while True:
        inplace = out_path.resolve() == parquet_path.resolve()
        print("=" * 72)
        print("即将把同名 txt 写入 parquet 的 label_gold_text")
        print(f"  仓库根           : {REPO_ROOT}")
        print(f"  本脚本           : {SCRIPT_PATH}")
        print(f"  输入 parquet     : {parquet_path}")
        print(f"  media 目录       : {media_dir}")
        print(f"  输出 parquet     : {out_path}")
        print(f"  写出方式         : {'原地覆盖(+备份)' if inplace else '另写新文件'}")
        print("  只改写           : label_gold_text（嵌套 labels.gold_text 同步）")
        print("  缺同名 txt       : 报错退出，不写文件")
        print("=" * 72)
        answer = input("确认无误并开始？[y=确认 / n=改路径 / q=退出]: ").strip().lower()
        if answer in {"y", "yes"}:
            return parquet_path, media_dir, out_path
        if answer in {"q", "quit"}:
            raise SystemExit("用户取消，未修改任何文件。")
        if answer in {"n", "no"}:
            parquet_path = _prompt_path("输入 parquet", parquet_path)
            media_dir = _prompt_path("media 目录（wav+同名 txt）", media_dir)
            typed_out = _prompt_path(
                "输出 parquet（回车且与输入相同=原地覆盖）",
                out_path if out_path != parquet_path else parquet_path,
            )
            out_path = typed_out
            continue
        print("请输入 y / n / q")


def main() -> int:
    parquet_path = Path(
        os.environ.get("EVAL_PARQUET", str(DEFAULT_PARQUET))
    ).expanduser()
    media_dir = Path(os.environ.get("MEDIA_DIR", str(DEFAULT_MEDIA_DIR))).expanduser()
    out_env = os.environ.get("OUT_PARQUET")
    out_path = Path(out_env).expanduser() if out_env else parquet_path

    parquet_path, media_dir, out_path = _confirm(parquet_path, media_dir, out_path)
    _log("[progress] 已确认，开始处理")

    if not parquet_path.is_file():
        raise SystemExit(f"[ERROR] parquet 不存在: {parquet_path}")
    if not media_dir.is_dir():
        raise SystemExit(f"[ERROR] media 目录不存在: {media_dir}")

    _log(f"[progress] 索引 media txt: {media_dir}")
    txt_by_stem = _index_txt(media_dir)
    if not txt_by_stem:
        raise SystemExit(f"[ERROR] media 目录下没有 txt: {media_dir}")

    _log(f"[progress] 读取 parquet: {parquet_path}")
    table = pq.read_table(parquet_path)
    _log(
        f"[progress] parquet 已读入: rows={table.num_rows} cols={table.num_columns} "
        f"转 pylist 中..."
    )
    rows = table.to_pylist()
    _log(f"[progress] pylist 完成: rows={len(rows)}")
    if not rows:
        raise SystemExit(f"[ERROR] parquet 为空: {parquet_path}")

    missing: list[str] = []
    empty_gold = 0
    nonempty_gold = 0
    match_how: dict[str, int] = {}
    used_stems: set[str] = set()

    golds: list[str] = []
    labels_out: list[Any] = []
    touch_labels = "labels" in table.schema.names
    total = len(rows)
    progress_every = max(1, min(1000, total // 20 or 1))

    _log(f"[progress] 开始对齐并读取 txt: total={total} every={progress_every}")
    for idx, row in enumerate(rows):
        if idx == 0 or (idx + 1) % progress_every == 0 or idx + 1 == total:
            _log(
                f"[progress] 对齐 {idx + 1}/{total} "
                f"ok={nonempty_gold + empty_gold} missing={len(missing)}"
            )
        matched = _match_txt(row, txt_by_stem)
        if matched is None:
            tried = ",".join(f"{how}:{stem}" for stem, how in _candidate_stems(row)) or "none"
            missing.append(
                f"row={idx} id={_cell(row.get('id'))!r} tried=[{tried}] missing_txt"
            )
            golds.append("")
            labels_out.append(row.get("labels"))
            continue

        stem, how, txt_path = matched
        gold = _read_label(txt_path)
        golds.append(gold)
        if touch_labels:
            labels = _as_dict(row.get("labels"))
            labels["gold_text"] = gold
            if isinstance(row.get("labels"), str):
                labels_out.append(json.dumps(labels, ensure_ascii=False))
            else:
                labels_out.append(labels)
        else:
            labels_out.append(row.get("labels"))
        if gold:
            nonempty_gold += 1
        else:
            empty_gold += 1
        match_how[how] = match_how.get(how, 0) + 1
        used_stems.add(stem)

    if missing:
        preview = "\n".join(f"  {item}" for item in missing[:30])
        more = "" if len(missing) <= 30 else f"\n  ... 另有 {len(missing) - 30} 条"
        raise SystemExit(
            f"[ERROR] {len(missing)} 行无法对齐同名 txt，已中止，未写文件。\n"
            f"{preview}{more}"
        )

    unused_txt = sorted(set(txt_by_stem) - used_stems)
    _log(
        f"统计: rows={len(rows)} nonempty_gold={nonempty_gold} "
        f"empty_gold={empty_gold} match_how={match_how} "
        f"unused_txt={len(unused_txt)}"
    )
    if unused_txt:
        _log("未使用的 txt stem（最多 20）:")
        for stem in unused_txt[:20]:
            _log(f"  {stem}")

    answer = input("对齐完成，写入 parquet？[y=写入 / q=退出]: ").strip().lower()
    if answer not in {"y", "yes"}:
        raise SystemExit("用户取消，未修改任何文件。")

    _log("[progress] 组装输出列...")
    gold_array = pa.array(golds, type=pa.string())
    if "label_gold_text" in table.schema.names:
        out_table = table.set_column(
            table.schema.get_field_index("label_gold_text"),
            "label_gold_text",
            gold_array,
        )
    else:
        out_table = table.append_column("label_gold_text", gold_array)

    if touch_labels:
        _log("[progress] 更新 labels 列...")
        labels_field = table.schema.field("labels")
        out_table = out_table.set_column(
            out_table.schema.get_field_index("labels"),
            "labels",
            pa.array(labels_out, type=labels_field.type),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.resolve() == parquet_path.resolve():
        backup = parquet_path.with_name(f"{parquet_path.name}.bak.{_now_stamp()}")
        _log(f"[progress] 备份原文件 -> {backup}")
        shutil.copy2(parquet_path, backup)
        _log("[progress] 备份完成")

    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{_now_stamp()}")
    _log(f"[progress] 写入临时文件 -> {tmp_path}")
    pq.write_table(out_table, tmp_path)
    _log(f"[progress] 替换目标 -> {out_path}")
    tmp_path.replace(out_path)
    _log(f"wrote  -> {out_path}")
    _log(f"rows   -> {len(rows)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n用户中断，未保证写出完成。", file=sys.stderr)
        raise SystemExit(130)
