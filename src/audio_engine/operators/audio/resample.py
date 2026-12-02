from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from loguru import logger
from scipy import signal

from audio_engine.core.artifacts import atomic_path, derived_audio_path
from audio_engine.core.audio_normalize import (
    pcm_array_to_float32,
    resolve_headerless_rate,
    take_channel_0,
    validate_headerless_pcm_bytes,
    write_pcm16_wav,
)
from audio_engine.core.ingest_audio_params import resampled_key_for_rate
from audio_engine.core.operator import BaseOperator, OperatorConfig
from audio_engine.core.registry import register_operator
from audio_engine.core.sample import Sample
from audio_engine.operators.audio.pcm import looks_like_wav

DEFAULT_SAMPLE_RATE = 16000
_RESAMPLE_SUBDIR_PREFIX = "resample_v3_"
_PCM_EXTS = {".pcm", ".raw"}
_CONTAINER_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}


def resample_audio(data: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    """Resample a 1-D or 2-D signal. No-op when rates already match."""
    if source_sr == target_sr:
        return data
    if source_sr <= 0 or target_sr <= 0:
        raise ValueError(f"invalid sample rate: source={source_sr} target={target_sr}")
    n_out = int(len(data) * target_sr / source_sr)
    if n_out < 1:
        n_out = 1
    if data.ndim > 1:
        return np.column_stack(
            [signal.resample(data[:, ch], n_out) for ch in range(data.shape[1])]
        )
    return signal.resample(data, n_out)


def _original_source_rate(sample: Sample, fallback: int | None) -> int | None:
    """Prefer labels/quality original rate over the already-normalized WAV header."""
    for bag in (sample.labels, sample.quality):
        value = bag.get("source_sample_rate")
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return int(fallback) if fallback is not None else None


@register_operator
class ResampleOperator(BaseOperator):
    """Resample WAV or headerless PCM to an explicit target rate."""

    name = "resample"
    version = "2.0.0"
    category = "audio"

    def compute_cache_key(self, sample: Sample, config: OperatorConfig) -> str:
        input_key = str(config.params.get("input_audio_key", "raw"))
        input_path = sample.audio.get(input_key) or ""
        payload = {
            "sha256": sample.sha256,
            "sample_id": sample.id,
            "operator": self.full_name,
            "version": self.version,
            "params": config.params,
            "input_audio_path": str(input_path),
            "labels_source_sample_rate": sample.labels.get("source_sample_rate"),
            "recipe": "resample_v3",
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _execute(self, sample: Sample, config: OperatorConfig) -> dict[str, Any]:
        input_key = config.params.get("input_audio_key", "raw")
        target_sr = int(config.params.get("sample_rate", DEFAULT_SAMPLE_RATE))
        output_key = str(
            config.params.get("output_audio_key") or resampled_key_for_rate(target_sr)
        )
        dtype = config.params.get("dtype", "int16")
        declared_channels = int(config.params.get("channels", 1))

        input_path = Path(sample.audio_path(input_key))
        suffix = input_path.suffix.lower()
        headered = suffix in _CONTAINER_EXTS or looks_like_wav(input_path)

        if (not headered) and suffix in _PCM_EXTS:
            return self._resample_headerless_pcm(
                sample,
                config,
                input_key=input_key,
                input_path=input_path,
                output_key=output_key,
                target_sr=target_sr,
                dtype=dtype,
                declared_channels=declared_channels,
            )

        return self._resample_container(
            sample,
            config,
            input_key=input_key,
            input_path=input_path,
            output_key=output_key,
            target_sr=target_sr,
        )

    def _resample_headerless_pcm(
        self,
        sample: Sample,
        config: OperatorConfig,
        *,
        input_key: str,
        input_path: Path,
        output_key: str,
        target_sr: int,
        dtype: str,
        declared_channels: int,
    ) -> dict[str, Any]:
        source_sr, _rate_source = resolve_headerless_rate(
            {
                **config.params,
                "source_sample_rate": config.params.get("headerless_sample_rate")
                or config.params.get("source_sample_rate"),
            },
            default_sr=DEFAULT_SAMPLE_RATE,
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

        float_mono = pcm_array_to_float32(np.asanyarray(mono))
        if source_sr == target_sr:
            to_write = float_mono
            resampled_flag = False
            quality_status = "passthrough"
        else:
            to_write = resample_audio(float_mono, source_sr, target_sr)
            resampled_flag = True
            quality_status = "converted"

        out_path = derived_audio_path(
            config.output_dir, f"{_RESAMPLE_SUBDIR_PREFIX}{target_sr // 1000}k", sample
        )
        with atomic_path(out_path) as tmp:
            write_pcm16_wav(str(tmp), to_write, target_sr)

        duration = len(to_write) / target_sr if target_sr else sample.duration
        msg = (
            f"[INGEST-RESAMPLE] pcm source_rate={source_sr} → {target_sr}: "
            f"id={sample.id} path={input_path}"
        )
        print(msg, flush=True)
        logger.info(msg)
        return {
            "audio": {output_key: str(out_path.resolve())},
            "sample_rate": target_sr,
            "channels": 1,
            "duration": duration,
            "labels": {
                "resampled": resampled_flag,
                "source_sample_rate": source_sr,
                "normalized_sample_rate": target_sr,
            },
            "quality": {
                "resample": quality_status,
                "source_sample_rate": source_sr,
                "target_sample_rate": target_sr,
                "source_channels": source_channels,
                "selected_channel": 0,
                "channel_policy": channel_policy,
                "input_format": "pcm",
            },
            "lineage_entry": {
                "operator": self.full_name,
                "version": self.version,
                "params": dict(config.params),
                "input_key": input_key,
                "output_key": output_key,
                "output_path": str(out_path.resolve()),
            },
        }

    def _resample_container(
        self,
        sample: Sample,
        config: OperatorConfig,
        *,
        input_key: str,
        input_path: Path,
        output_key: str,
        target_sr: int,
    ) -> dict[str, Any]:
        data, sr = sf.read(str(input_path), always_2d=True)
        sr = int(sr)
        original_sr = _original_source_rate(sample, sr) or sr
        msg = (
            f"[INGEST-RESAMPLE] wav source_rate={sr} → {target_sr}: "
            f"id={sample.id} path={input_path}"
        )
        print(msg, flush=True)
        logger.info(msg)

        mono, source_channels, channel_policy = take_channel_0(data)
        if sr == target_sr and channel_policy == "mono_passthrough":
            out_path = input_path
            to_write = mono
            resampled_flag = False
            quality_status = "passthrough"
            write_file = False
        else:
            float_mono = pcm_array_to_float32(mono)
            to_write = (
                float_mono if sr == target_sr else resample_audio(float_mono, sr, target_sr)
            )
            out_path = derived_audio_path(
                config.output_dir, f"{_RESAMPLE_SUBDIR_PREFIX}{target_sr // 1000}k", sample
            )
            write_file = True
            resampled_flag = sr != target_sr
            quality_status = "converted" if resampled_flag else "channel_extract"

        if write_file:
            with atomic_path(out_path) as tmp:
                write_pcm16_wav(str(tmp), to_write, target_sr)

        duration = len(to_write) / target_sr if target_sr else sample.duration
        return {
            "audio": {output_key: str(Path(out_path).resolve())},
            "sample_rate": target_sr,
            "channels": 1,
            "duration": duration,
            "labels": {
                "resampled": resampled_flag,
                "source_sample_rate": int(original_sr),
                "normalized_sample_rate": target_sr,
            },
            "quality": {
                "resample": quality_status,
                "source_sample_rate": int(original_sr),
                "target_sample_rate": target_sr,
                "source_channels": source_channels,
                "selected_channel": 0,
                "channel_policy": channel_policy,
                "input_format": "wav",
            },
            "lineage_entry": {
                "operator": self.full_name,
                "version": self.version,
                "params": dict(config.params),
                "input_key": input_key,
                "output_key": output_key,
                "output_path": str(Path(out_path).resolve()),
            },
        }
