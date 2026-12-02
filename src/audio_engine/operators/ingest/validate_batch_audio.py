"""Validate ingest batch formats and print WAV header rates before convert."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import soundfile as sf
from loguru import logger

from audio_engine.core.artifacts import atomic_write_json
from audio_engine.core.manifest import AUDIO_EXTENSIONS, PCM_EXTENSIONS
from audio_engine.core.operator import ManifestOperator, OperatorConfig
from audio_engine.core.registry import register_operator
from audio_engine.core.sample import Sample
from audio_engine.operators.audio.pcm import looks_like_wav

_PCM_EXTS = PCM_EXTENSIONS
_WAV_EXTS = AUDIO_EXTENSIONS


def _reject(sample: Sample, reason: str) -> Sample:
    updated = sample.model_copy(deep=True)
    updated.labels["ingest_rejected"] = True
    updated.labels["ingest_reject_reason"] = reason
    updated.labels["audio_pass"] = False
    updated.quality["broken"] = True
    updated.quality["ingest_reject_reason"] = reason
    return updated


@register_operator
class ValidateBatchAudioOperator(ManifestOperator):
    """Attach batch rate params; reject .pcm with RIFF header; log WAV source rates."""

    name = "validate_batch_audio"
    version = "1.0.0"
    category = "ingest"

    def run(self, samples: list[Sample], config: OperatorConfig) -> list[Sample]:
        params = config.params or {}
        pcm_rate = params.get("pcm_sample_rate")
        do_resample = bool(params.get("resample", False))
        target_rate = params.get("target_sample_rate")
        drop_rejected = bool(params.get("drop_rejected", True))

        stats: dict[str, Any] = {
            "total": 0,
            "pcm": 0,
            "wav": 0,
            "rejected": 0,
            "reject_reasons": {},
            "wav_source_rates": {},
            "resample": do_resample,
            "pcm_sample_rate": int(pcm_rate) if pcm_rate is not None else None,
            "target_sample_rate": int(target_rate) if target_rate is not None else None,
        }
        kept: list[Sample] = []
        for sample in samples:
            stats["total"] += 1
            raw_path: Path | None = None
            try:
                raw_path = Path(sample.audio_path("raw"))
            except Exception:
                raw_path = Path(sample.source_path) if sample.source_path else None
            if raw_path is None or not raw_path.is_file():
                updated = _reject(sample, "raw_missing")
                stats["rejected"] += 1
                stats["reject_reasons"]["raw_missing"] = (
                    stats["reject_reasons"].get("raw_missing", 0) + 1
                )
                if not drop_rejected:
                    kept.append(updated)
                continue

            suffix = raw_path.suffix.lower()
            updated = sample.model_copy(deep=True)
            if pcm_rate is not None:
                updated.labels["pcm_sample_rate"] = int(pcm_rate)
            updated.labels["ingest_resample"] = do_resample
            if target_rate is not None:
                updated.labels["target_sample_rate"] = int(target_rate)

            if suffix in _PCM_EXTS:
                stats["pcm"] += 1
                if pcm_rate is None:
                    updated = _reject(updated, "pcm_sample_rate_missing")
                    stats["rejected"] += 1
                    stats["reject_reasons"]["pcm_sample_rate_missing"] = (
                        stats["reject_reasons"].get("pcm_sample_rate_missing", 0) + 1
                    )
                    if not drop_rejected:
                        kept.append(updated)
                    continue
                if looks_like_wav(raw_path):
                    updated = _reject(updated, "pcm_container_header_as_pcm")
                    stats["rejected"] += 1
                    stats["reject_reasons"]["pcm_container_header_as_pcm"] = (
                        stats["reject_reasons"].get("pcm_container_header_as_pcm", 0) + 1
                    )
                    if not drop_rejected:
                        kept.append(updated)
                    continue
                updated.labels["source_sample_rate"] = int(pcm_rate)
                updated.labels["sample_rate_source"] = "pcm_cli"
                updated.add_lineage(
                    operator=self.full_name,
                    version=self.version,
                    params={
                        "kind": "pcm",
                        "pcm_sample_rate": int(pcm_rate),
                        "resample": do_resample,
                        "target_sample_rate": (
                            int(target_rate) if target_rate is not None else None
                        ),
                    },
                )
                updated.mark_completed(self.full_name)
                kept.append(updated)
                continue

            if suffix in _WAV_EXTS or looks_like_wav(raw_path):
                stats["wav"] += 1
                try:
                    info = sf.info(str(raw_path))
                    source_sr = int(info.samplerate)
                except Exception as exc:
                    updated = _reject(updated, f"wav_probe_failed:{exc}")
                    stats["rejected"] += 1
                    stats["reject_reasons"]["wav_probe_failed"] = (
                        stats["reject_reasons"].get("wav_probe_failed", 0) + 1
                    )
                    if not drop_rejected:
                        kept.append(updated)
                    continue
                rate_key = str(source_sr)
                stats["wav_source_rates"][rate_key] = (
                    stats["wav_source_rates"].get(rate_key, 0) + 1
                )
                msg = (
                    f"[INGEST-VALIDATE] wav source_rate={source_sr}: "
                    f"id={sample.id} path={raw_path}"
                )
                print(msg, flush=True)
                logger.info(msg)
                updated.labels["source_sample_rate"] = source_sr
                updated.labels["sample_rate_source"] = "file_header"
                if updated.sample_rate is None:
                    updated.sample_rate = source_sr
                if updated.channels is None:
                    updated.channels = int(info.channels)
                if updated.duration is None:
                    updated.duration = float(info.duration)
                updated.add_lineage(
                    operator=self.full_name,
                    version=self.version,
                    params={
                        "kind": "wav",
                        "source_sample_rate": source_sr,
                        "resample": do_resample,
                        "target_sample_rate": (
                            int(target_rate) if target_rate is not None else None
                        ),
                    },
                )
                updated.mark_completed(self.full_name)
                kept.append(updated)
                continue

            updated = _reject(updated, f"unsupported_suffix:{suffix or 'none'}")
            stats["rejected"] += 1
            stats["reject_reasons"]["unsupported_suffix"] = (
                stats["reject_reasons"].get("unsupported_suffix", 0) + 1
            )
            if not drop_rejected:
                kept.append(updated)

        if config.run_dir:
            atomic_write_json(
                Path(config.run_dir) / "ingest_validate_stats.json",
                {**stats, "kept": len(kept)},
            )
        logger.info(
            "ingest.validate_batch_audio: total={} kept={} rejected={} "
            "pcm={} wav={} resample={} pcm_rate={} target_rate={}",
            stats["total"],
            len(kept),
            stats["rejected"],
            stats["pcm"],
            stats["wav"],
            do_resample,
            pcm_rate if pcm_rate is not None else "-",
            target_rate if target_rate is not None else "-",
        )
        return kept
