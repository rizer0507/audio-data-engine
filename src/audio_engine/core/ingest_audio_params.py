"""Explicit ingest rate helpers (no audio-scene routing)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from audio_engine.core.manifest import AUDIO_EXTENSIONS, PCM_EXTENSIONS

ALLOWED_TARGET_RATES = frozenset({8000, 16000})


def detect_source_ext_stats(
    source_dir: str | Path,
    *,
    recursive: bool = True,
) -> dict[str, Any]:
    """Count headerless PCM vs container audio under ``source_dir``."""
    root = Path(source_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"source_dir is not a directory: {source_dir}")
    pattern = "**/*" if recursive else "*"
    pcm_files: list[str] = []
    wav_files: list[str] = []
    other_files: list[str] = []
    for path in sorted(p for p in root.glob(pattern) if p.is_file()):
        suffix = path.suffix.lower()
        if suffix in PCM_EXTENSIONS:
            pcm_files.append(str(path.resolve()))
        elif suffix in AUDIO_EXTENSIONS:
            wav_files.append(str(path.resolve()))
        else:
            continue
    return {
        "source_dir": str(root.resolve()),
        "pcm_count": len(pcm_files),
        "wav_count": len(wav_files),
        "other_audio_count": len(other_files),
        "has_pcm": bool(pcm_files),
        "has_wav": bool(wav_files),
        "pcm_files": pcm_files,
        "wav_files": wav_files,
    }


def resampled_key_for_rate(sample_rate: int) -> str:
    """Map target rate to operation evidence key ``resampled_8k`` / ``resampled_16k``."""
    rate = int(sample_rate)
    if rate not in ALLOWED_TARGET_RATES:
        allowed = ", ".join(str(x) for x in sorted(ALLOWED_TARGET_RATES))
        raise ValueError(f"target sample rate must be one of: {allowed} (got {rate})")
    return f"resampled_{rate // 1000}k"


def parse_resample_flag(value: Any) -> bool:
    """Parse required ``--resample`` flag into bool."""
    if isinstance(value, bool):
        return value
    if value is None:
        raise ValueError("--resample is required (true|false)")
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"--resample must be true|false (got {value!r})")


def validate_ingest_cli_rates(
    *,
    source_dir: str | Path | None,
    pcm_sample_rate: int | None,
    resample: Any,
    target_sample_rate: int | None,
    recursive: bool = True,
) -> dict[str, Any]:
    """Gate CLI rates against directory contents. Returns normalized params + stats."""
    do_resample = parse_resample_flag(resample)
    if source_dir is None:
        raise ValueError("ingest rate params require --source-dir")
    stats = detect_source_ext_stats(source_dir, recursive=recursive)
    if stats["has_pcm"] and pcm_sample_rate is None:
        raise ValueError(
            "--pcm-sample-rate is required when source-dir contains .pcm/.raw files"
        )
    pcm_rate = int(pcm_sample_rate) if pcm_sample_rate is not None else None
    if pcm_rate is not None and pcm_rate <= 0:
        raise ValueError(f"--pcm-sample-rate must be positive (got {pcm_rate})")

    target_rate: int | None = None
    output_key: str | None = None
    if do_resample:
        if target_sample_rate is None:
            raise ValueError("--target-sample-rate is required when --resample true")
        target_rate = int(target_sample_rate)
        output_key = resampled_key_for_rate(target_rate)
    elif target_sample_rate is not None:
        raise ValueError("--target-sample-rate must not be set when --resample false")

    return {
        "resample": do_resample,
        "pcm_sample_rate": pcm_rate,
        "target_sample_rate": target_rate,
        "resampled_output_key": output_key,
        "stats": stats,
    }
