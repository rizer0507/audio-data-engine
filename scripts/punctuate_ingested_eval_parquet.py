#!/usr/bin/env python3
# coding=utf-8
"""给 ingested 评测 parquet 的全量 label_gold_text 补标点。

对齐 fill_label_gold_text_from_paired_txt.py 的回写约定：
  - 改写扁平列 label_gold_text
  - 若有 labels 列，同步 labels.gold_text
  - 不改其他列

标点接口（与 cuishou punctuate_cuishou_v003 相同）:
  POST http://127.0.0.1:18085/api/punc
  {"texts": ["..."], "request_id": "..."}

用法（仓库根，需能访问标点服务）:
  python scripts/punctuate_ingested_eval_parquet.py --parquet /path/to/ingested_0521-eval.parquet --test 5
  python scripts/punctuate_ingested_eval_parquet.py --parquet /path/to/ingested_0521-eval.parquet --punctuate-only
  python scripts/punctuate_ingested_eval_parquet.py --parquet /path/to/ingested_0521-eval.parquet --apply
  python scripts/punctuate_ingested_eval_parquet.py --parquet /path/in.parquet --out /path/out.parquet --apply

空金标跳过不请求；缓存按行 id 断点续跑。
"""
from __future__ import annotations

import argparse
import json
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib import request

import pyarrow as pa
import pyarrow.parquet as pq

CST = timezone(timedelta(hours=8))

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[1]

DEFAULT_URL = "http://127.0.0.1:18085/api/punc"
DEFAULT_CACHE = REPO_ROOT / "tmp" / "cuishou_0521_eval_punct" / "punct_cache.jsonl"
DEFAULT_BATCH_SIZE = 32
DEFAULT_WORKERS = 32
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_RETRIES = 3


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


def _pct(part: int, whole: int) -> str:
    if whole == 0:
        return "0.00%"
    return f"{(100.0 * part / whole):.2f}%"


def _chunk(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _load_cache(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        sid = str(obj.get("id") or obj.get("sample_id") or "")
        text = obj.get("punct_text")
        if sid and isinstance(text, str):
            out[sid] = text
    return out


class CacheWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fh = self.path.open("a", encoding="utf-8", newline="\n")

    def append_many(self, items: list[dict[str, Any]]) -> None:
        if not items:
            return
        with self._lock:
            for item in items:
                self._fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            self._fh.close()


def _extract_texts(payload: Any, expected: int) -> list[str]:
    if isinstance(payload, list) and len(payload) == expected and all(
        isinstance(x, str) for x in payload
    ):
        return list(payload)

    if not isinstance(payload, dict):
        raise ValueError(f"unexpected response type: {type(payload)}")

    for key in ("texts", "results", "data", "outputs", "output"):
        value = payload.get(key)
        if isinstance(value, list) and len(value) == expected:
            if all(isinstance(x, str) for x in value):
                return list(value)
            if all(isinstance(x, dict) for x in value):
                texts: list[str] = []
                for item in value:
                    for field in ("text", "punct_text", "output", "result"):
                        if isinstance(item.get(field), str):
                            texts.append(item[field])
                            break
                    else:
                        raise ValueError(f"cannot parse item fields: {item!r}")
                if len(texts) == expected:
                    return texts

    data = payload.get("data")
    if isinstance(data, dict):
        return _extract_texts(data, expected)

    raise ValueError(f"cannot parse punct response keys={list(payload.keys())}")


def call_punc(
    *,
    url: str,
    texts: list[str],
    request_id: str,
    timeout_s: float,
    retries: int,
) -> list[str]:
    body = json.dumps(
        {"texts": texts, "request_id": request_id},
        ensure_ascii=False,
    ).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        req = request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            payload = json.loads(raw)
            return _extract_texts(payload, len(texts))
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries:
                time.sleep(min(2.0 * attempt, 8.0))
                continue
            break
    assert last_err is not None
    raise last_err


def _read_gold_rows(parquet_path: Path) -> list[dict[str, Any]]:
    table = pq.read_table(parquet_path, columns=["id", "label_gold_text"])
    if "label_gold_text" not in table.schema.names:
        raise SystemExit(f"[ERROR] parquet 缺少 label_gold_text: {parquet_path}")
    rows: list[dict[str, Any]] = []
    for i in range(table.num_rows):
        sid = _cell(table.column("id")[i].as_py())
        gold = _cell(table.column("label_gold_text")[i].as_py())
        if not sid:
            raise SystemExit(f"[ERROR] 第 {i} 行缺少 id")
        rows.append({"id": sid, "gold_text": gold, "row_index": i})
    return rows


def run_test(args: argparse.Namespace) -> int:
    parquet_path = Path(args.parquet)
    if not parquet_path.is_file():
        raise SystemExit(f"[ERROR] parquet 不存在: {parquet_path}")
    rows = [r for r in _read_gold_rows(parquet_path) if r["gold_text"]]
    if not rows:
        raise SystemExit("[ERROR] 没有非空金标可测")
    sample = rows[: max(1, int(args.test))]
    texts = [r["gold_text"] for r in sample]
    _log(f"请求 {args.url}")
    _log(f"测试条数={len(texts)}")
    t0 = time.time()
    try:
        outs = call_punc(
            url=args.url,
            texts=texts,
            request_id=f"eval-parquet-test-{uuid.uuid4().hex[:12]}",
            timeout_s=args.timeout,
            retries=args.retries,
        )
    except Exception as exc:  # noqa: BLE001
        _log(f"[ERROR] 接口调用失败: {type(exc).__name__}: {exc}")
        _log("请在能访问标点服务的机器上执行。")
        return 1
    _log(f"耗时 {time.time() - t0:.2f}s")
    _log("-" * 72)
    for i, (row, before, after) in enumerate(zip(sample, texts, outs), start=1):
        _log(f"[{i}] id={row['id']}")
        _log(f"    前  : {before}")
        _log(f"    后  : {after}")
    _log("-" * 72)
    return 0


def punctuate_all(args: argparse.Namespace) -> dict[str, str]:
    parquet_path = Path(args.parquet)
    cache_path = Path(args.cache)
    if not parquet_path.is_file():
        raise SystemExit(f"[ERROR] parquet 不存在: {parquet_path}")

    rows = _read_gold_rows(parquet_path)
    cache = _load_cache(cache_path)
    todo: list[dict[str, Any]] = []
    empty_skip = 0
    for row in rows:
        if not row["gold_text"]:
            empty_skip += 1
            continue
        if row["id"] in cache:
            continue
        todo.append(row)

    _log(
        f"total={len(rows)} empty_skip={empty_skip} cached={len(cache)} "
        f"todo={len(todo)} batch={args.batch_size} workers={args.workers} url={args.url}"
    )
    if not todo:
        _log("无需请求，缓存已覆盖全部非空金标。")
        return cache

    batches = _chunk(todo, int(args.batch_size))
    writer = CacheWriter(cache_path)
    done = 0
    fail = 0
    lock = threading.Lock()
    t0 = time.time()

    def _one(batch_rows: list[dict[str, Any]]) -> int:
        texts = [r["gold_text"] for r in batch_rows]
        outs = call_punc(
            url=args.url,
            texts=texts,
            request_id=f"eval-parquet-{uuid.uuid4().hex[:16]}",
            timeout_s=args.timeout,
            retries=args.retries,
        )
        items = []
        for row, before, after in zip(batch_rows, texts, outs):
            items.append(
                {
                    "id": row["id"],
                    "gold_text": before,
                    "punct_text": after,
                    "request_ts": datetime.now(CST).isoformat(),
                }
            )
        writer.append_many(items)
        return len(items)

    try:
        with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
            futures = {pool.submit(_one, batch): batch for batch in batches}
            for fut in as_completed(futures):
                try:
                    ok_n = fut.result()
                    with lock:
                        done += ok_n
                        elapsed = time.time() - t0
                        rate = done / elapsed if elapsed > 0 else 0.0
                        _log(
                            f"progress done={done}/{len(todo)} "
                            f"fail_batches={fail} "
                            f"{_pct(done, len(todo))} "
                            f"{rate:.1f} samples/s"
                        )
                except Exception as exc:  # noqa: BLE001
                    with lock:
                        fail += 1
                    batch = futures[fut]
                    _log(
                        f"[FAIL] batch_size={len(batch)} "
                        f"first={batch[0].get('id')} err={exc}"
                    )
    finally:
        writer.close()

    cache = _load_cache(cache_path)
    _log(
        f"完成: cache_size={len(cache)} elapsed={time.time() - t0:.1f}s "
        f"fail_batches={fail}"
    )
    if fail:
        raise SystemExit(f"有 {fail} 个 batch 失败，请重跑以续写缓存。")
    return cache


def apply_punct(args: argparse.Namespace, cache: dict[str, str]) -> int:
    parquet_path = Path(args.parquet)
    out_path = Path(args.out) if args.out else parquet_path

    _log(f"[progress] 读取全表: {parquet_path}")
    table = pq.read_table(parquet_path)
    if "label_gold_text" not in table.schema.names:
        raise SystemExit(f"[ERROR] parquet 缺少 label_gold_text: {parquet_path}")

    rows = table.to_pylist()
    touch_labels = "labels" in table.schema.names
    golds: list[str] = []
    labels_out: list[Any] = []
    missing: list[str] = []
    changed = 0
    empty_keep = 0

    for idx, row in enumerate(rows):
        sid = _cell(row.get("id"))
        before = _cell(row.get("label_gold_text"))
        if not before:
            empty_keep += 1
            golds.append("" if row.get("label_gold_text") is None else str(row.get("label_gold_text") or ""))
            # normalize empty to ""
            golds[-1] = before
            if touch_labels:
                labels_out.append(row.get("labels"))
            continue
        if sid not in cache:
            missing.append(sid)
            golds.append(before)
            if touch_labels:
                labels_out.append(row.get("labels"))
            continue
        after = str(cache[sid]).strip()
        if after != before:
            changed += 1
        golds.append(after)
        if touch_labels:
            labels = _as_dict(row.get("labels"))
            labels["gold_text"] = after
            if isinstance(row.get("labels"), str):
                labels_out.append(json.dumps(labels, ensure_ascii=False))
            else:
                labels_out.append(labels)

    if missing:
        preview = ", ".join(missing[:5])
        raise SystemExit(
            f"[ERROR] 缓存缺少 {len(missing)} 条 id，请先跑完标点。示例: {preview}"
        )

    _log(
        f"[progress] 组装写出: rows={len(rows)} changed={changed} "
        f"empty_keep={empty_keep} touch_labels={touch_labels}"
    )
    gold_field = table.schema.field("label_gold_text")
    gold_array = pa.array(golds, type=gold_field.type)
    out_table = table.set_column(
        table.schema.get_field_index("label_gold_text"),
        "label_gold_text",
        gold_array,
    )
    if touch_labels:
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

    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{_now_stamp()}")
    _log(f"[progress] 写入临时文件 -> {tmp_path}")
    pq.write_table(out_table, tmp_path)
    tmp_path.replace(out_path)
    _log(f"[OK] wrote -> {out_path}")
    _log(f"  rows={len(rows)} changed={changed} empty_keep={empty_keep}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ingested eval parquet 全量补标点")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", type=int, nargs="?", const=5, help="测试 N 条（默认 5）")
    mode.add_argument("--punctuate-only", action="store_true", help="只写标点缓存")
    mode.add_argument("--apply", action="store_true", help="请求缺失缓存后回写 parquet")
    p.add_argument("--parquet", required=True, help="输入 ingested_*.parquet")
    p.add_argument("--out", default="", help="输出路径；省略则原地覆盖（先备份）")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--cache", default=str(DEFAULT_CACHE))
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    p.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.test is not None:
        return run_test(args)
    if args.punctuate_only:
        punctuate_all(args)
        return 0
    if args.apply:
        cache = punctuate_all(args)
        return apply_punct(args, cache)
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n用户中断，未保证写出完成。", flush=True)
        raise SystemExit(130)
