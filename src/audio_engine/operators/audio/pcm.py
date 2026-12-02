from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from loguru import logger

from audio_engine.core.artifacts import atomic_path, derived_audio_path
from audio_engine.core.audio_normalize import (
    TARGET_SR,
    NormalizeMeta,
    format_rate_alert,
    is_non_target_rate,
    resolve_headerless_rate,
    take_channel_0,
    validate_headerless_pcm_bytes,
    write_pcm16_wav,
)
from audio_engine.core.operator import BaseOperator, OperatorConfig
from audio_engine.core.registry import register_operator
from audio_engine.core.sample import Sample

# Already a container format — probe the header instead of assuming a rate.
_CONTAINER_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}
_PCM_EXTS = {".pcm", ".raw"}
_RIFF_MAGIC = b"RIFF"
_WAVE_MAGIC = b"WAVE"

# Isolate wrap recipe from historical auto-16k convert WAVs.
_PCM_TO_WAV_SUBDIR = "pcm_to_wav_v3"


def looks_like_wav(path: Path) -> bool:
    """True when the file has a RIFF/WAVE header, regardless of extension."""
    try:
        with path.open("rb") as f:
            header = f.read(12)
    except OSError:
        return False
    return len(header) >= 12 and header[:4] == _RIFF_MAGIC and header[8:12] == _WAVE_MAGIC


def _append_run_alert(config: OperatorConfig, record: dict[str, Any]) -> None:
    """Append one normalize alert into run_dir for final summary aggregation."""
    if not config.run_dir:
        return
    path = Path(config.run_dir) / "normalize_alerts.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


@register_operator
class PcmToWavOperator(BaseOperator):
    """Wrap headerless PCM to mono PCM16 WAV at the declared source rate.

    Container WAV/FLAC/etc. samples are skipped (no ``pcm_wav`` key). This
    operator does **not** resample to a different target rate; use
    ``audio.resample`` when ``--resample true``.
    """

    name = "pcm_to_wav"
    version = "2.0.0"
    category = "audio"

    def compute_cache_key(self, sample: Sample, config: OperatorConfig) -> str:
        effective_sr, _ = resolve_headerless_rate(
            config.params,
            default_sr=TARGET_SR,
            labels=sample.labels,
        )
        payload = {
            "sha256": sample.sha256,
            "sample_id": sample.id,
            "operator": self.full_name,
            "version": self.version,
            "params": config.params,
            "effective_source_sample_rate": effective_sr,
            "recipe": _PCM_TO_WAV_SUBDIR,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _execute(self, sample: Sample, config: OperatorConfig) -> dict[str, Any]:
        input_key = config.params.get("input_audio_key", "raw")
        output_key = config.params.get("output_audio_key", "pcm_wav")
        declared_channels = int(config.params.get("channels", 1))
        dtype = config.params.get("dtype", "int16")

        input_path = Path(sample.audio_path(input_key))
        suffix = input_path.suffix.lower()
        headered = suffix in _CONTAINER_EXTS or looks_like_wav(input_path)

        # Container inputs are not packaged here; downstream may resample or publish raw.
        if headered and suffix not in _PCM_EXTS:
            return {
                "quality": {"pcm_to_wav": "skipped_container"},
                "labels": {"pcm_converted": False},
                "lineage_entry": {
                    "operator": self.full_name,
                    "version": self.version,
                    "params": dict(config.params),
                    "input_key": input_key,
                    "output_key": input_key,
                    "output_path": str(input_path.resolve()),
                    "note": "container_skip",
                },
            }

        if headered and suffix in _PCM_EXTS:
            raise ValueError(
                f"audio.pcm_to_wav: {input_path} has RIFF/WAVE header under PCM "
                "extension; reject in validate_batch_audio before wrap"
            )

        if suffix not in _PCM_EXTS:
            raise ValueError(
                f"audio.pcm_to_wav: unsupported format '{suffix}' for {input_path}"
            )

        source_sr, rate_source, mono, source_channels, channel_policy = self._load_headerless(
            input_path, config, sample, declared_channels, dtype
        )
        # Same-rate wrap only — never resample in this operator.
        target_sr = source_sr
        duration_src = float(len(mono) / source_sr) if source_sr else float(sample.duration or 0)

        output_path = derived_audio_path(config.output_dir, _PCM_TO_WAV_SUBDIR, sample)
        with atomic_path(output_path) as tmp:
            arr = np.asanyarray(mono)
            if np.issubdtype(arr.dtype, np.integer) and arr.dtype == np.int16:
                sf.write(str(tmp), arr, target_sr, subtype="PCM_16")
            else:
                write_pcm16_wav(str(tmp), arr, target_sr)

        meta = NormalizeMeta(
            source_sample_rate=source_sr,
            target_sample_rate=target_sr,
            source_channels=source_channels,
            selected_channel=0,
            channel_policy=channel_policy,
            sample_rate_source=rate_source,
            resampled=False,
            duration_source_sec=duration_src,
            duration_target_sec=duration_src,
        )
        return self._result(
            sample,
            config,
            input_key,
            output_key,
            str(output_path.resolve()),
            meta,
            quality_status="converted",
            pcm_converted=True,
        )

    def _load_headerless(
        self,
        input_path: Path,
        config: OperatorConfig,
        sample: Sample,
        declared_channels: int,
        dtype: str,
    ) -> tuple[int, str, np.ndarray, int, str]:
        source_sr, rate_source = resolve_headerless_rate(
            config.params,
            default_sr=TARGET_SR,
            labels=sample.labels,
        )
        channels = max(1, int(declared_channels))
        raw = np.fromfile(input_path, dtype=dtype)
        validate_headerless_pcm_bytes(len(raw), channels=channels)
        if channels == 1:
            mono = raw
            source_channels = 1
            channel_policy = "mono_passthrough"
        else:
            shaped = raw.reshape(-1, channels)
            mono, source_channels, channel_policy = take_channel_0(shaped)
        return source_sr, rate_source, mono, source_channels, channel_policy

    def _result(
        self,
        sample: Sample,
        config: OperatorConfig,
        input_key: str,
        output_key: str,
        output_path: str,
        meta: NormalizeMeta,
        *,
        quality_status: str,
        pcm_converted: bool,
    ) -> dict[str, Any]:
        if is_non_target_rate(meta.source_sample_rate, meta.target_sample_rate):
            msg = format_rate_alert(
                sample_id=sample.id,
                path=str(Path(sample.audio_path(input_key))),
                source_sr=meta.source_sample_rate,
                target_sr=meta.target_sample_rate,
                source_channels=meta.source_channels,
                selected_channel=meta.selected_channel,
            )
            print(msg, flush=True)
            logger.warning(msg)
            _append_run_alert(
                config,
                {
                    "sample_id": sample.id,
                    "path": str(Path(sample.audio_path(input_key))),
                    "source_sample_rate": meta.source_sample_rate,
                    "target_sample_rate": meta.target_sample_rate,
                    "source_channels": meta.source_channels,
                    "selected_channel": meta.selected_channel,
                    "channel_policy": meta.channel_policy,
                    "sample_rate_source": meta.sample_rate_source,
                    "resampled": meta.resampled,
                    "duration_source_sec": meta.duration_source_sec,
                    "duration_target_sec": meta.duration_target_sec,
                },
            )

        if meta.channel_policy == "take_channel_0":
            ch_msg = (
                f"[AUDIO-NORMALIZE] multi-channel→ch0: id={sample.id} "
                f"source_channels={meta.source_channels}"
            )
            print(ch_msg, flush=True)
            logger.info(ch_msg)

        quality = {
            "pcm_to_wav": quality_status,
            "probed": meta.sample_rate_source == "file_header",
            **meta.as_quality(),
        }
        labels = {
            "pcm_converted": pcm_converted,
            **meta.as_labels(),
        }
        return {
            "audio": {output_key: output_path},
            "sample_rate": meta.target_sample_rate,
            "channels": 1,
            "duration": meta.duration_target_sec,
            "labels": labels,
            "quality": quality,
            "lineage_entry": {
                "operator": self.full_name,
                "version": self.version,
                "params": dict(config.params),
                "input_key": input_key,
                "output_key": output_key,
                "output_path": output_path,
            },
        }
