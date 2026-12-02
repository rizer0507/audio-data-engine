"""Publish stable audio.ingested delivery key after convert/resample."""

from __future__ import annotations

from pathlib import Path

import soundfile as sf

from audio_engine.core.ingest_audio_params import ALLOWED_TARGET_RATES, resampled_key_for_rate
from audio_engine.core.operator import BaseOperator, OperatorConfig
from audio_engine.core.registry import register_operator
from audio_engine.core.sample import Sample
from audio_engine.operators.audio.pcm import looks_like_wav


def _pick_product_path(sample: Sample, preferred_resampled_key: str | None) -> tuple[str, str]:
    """Return (audio_key, path) for ingest delivery."""
    audio = sample.audio if isinstance(sample.audio, dict) else {}
    if preferred_resampled_key and audio.get(preferred_resampled_key):
        return preferred_resampled_key, str(audio[preferred_resampled_key])
    for rate in sorted(ALLOWED_TARGET_RATES):
        key = resampled_key_for_rate(rate)
        if audio.get(key):
            return key, str(audio[key])
    if audio.get("pcm_wav"):
        return "pcm_wav", str(audio["pcm_wav"])
    raw = audio.get("raw") or sample.source_path
    if not raw:
        raise ValueError(f"sample {sample.id}: no audio path for ingested publish")
    raw_path = Path(raw)
    if raw_path.suffix.lower() in {".pcm", ".raw"} and not looks_like_wav(raw_path):
        raise ValueError(
            f"sample {sample.id}: raw is still headerless PCM; "
            "need pcm_wav or resampled_* before publish_ingested"
        )
    return "raw", str(raw_path.resolve())


@register_operator
class PublishIngestedOperator(BaseOperator):
    """Set audio.ingested to the final playable WAV for downstream stages."""

    name = "publish_ingested"
    version = "1.0.0"
    category = "ingest"

    def _execute(self, sample: Sample, config: OperatorConfig) -> dict:
        preferred = config.params.get("resampled_output_key")
        if preferred is not None:
            preferred = str(preferred)
        source_key, path = _pick_product_path(sample, preferred)
        resolved = str(Path(path).resolve())
        info = sf.info(resolved)
        return {
            "audio": {"ingested": resolved},
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "duration": float(info.duration),
            "labels": {
                "ingest_audio_key": "ingested",
                "ingest_product_from": source_key,
            },
            "quality": {
                "ingest_product_sample_rate": int(info.samplerate),
                "ingest_product_from": source_key,
            },
            "lineage_entry": {
                "operator": self.full_name,
                "version": self.version,
                "params": {
                    "from_key": source_key,
                    "resampled_output_key": preferred,
                },
                "input_key": source_key,
                "output_key": "ingested",
                "output_path": resolved,
            },
        }
