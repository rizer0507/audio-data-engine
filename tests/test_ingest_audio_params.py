from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import typer

import audio_engine.operators  # noqa: F401
from audio_engine.cli.main import _apply_ingest_audio_params
from audio_engine.core.ingest_audio_params import (
    detect_source_ext_stats,
    resampled_key_for_rate,
    validate_ingest_cli_rates,
)
from audio_engine.core.operator import OperatorConfig
from audio_engine.core.pipeline import PipelineConfig
from audio_engine.core.registry import OperatorRegistry
from audio_engine.core.sample import Sample


def _sine(sr: int, seconds: float = 0.25, freq: float = 440.0) -> np.ndarray:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    return (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_resampled_key_for_rate():
    assert resampled_key_for_rate(8000) == "resampled_8k"
    assert resampled_key_for_rate(16000) == "resampled_16k"
    with pytest.raises(ValueError):
        resampled_key_for_rate(22050)


def test_detect_and_validate_cli_rates(tmp_path: Path):
    pcm = tmp_path / "a.pcm"
    wav = tmp_path / "b.wav"
    (_sine(8000) * 32767).astype(np.int16).tofile(pcm)
    sf.write(str(wav), _sine(16000), 16000)

    stats = detect_source_ext_stats(tmp_path)
    assert stats["pcm_count"] == 1
    assert stats["wav_count"] == 1

    with pytest.raises(ValueError, match="--pcm-sample-rate is required"):
        validate_ingest_cli_rates(
            source_dir=tmp_path,
            pcm_sample_rate=None,
            resample="false",
            target_sample_rate=None,
        )

    resolved = validate_ingest_cli_rates(
        source_dir=tmp_path,
        pcm_sample_rate=8000,
        resample="true",
        target_sample_rate=16000,
    )
    assert resolved["resample"] is True
    assert resolved["resampled_output_key"] == "resampled_16k"


def test_apply_ingest_params_resample_true_skips_pcm_to_wav(tmp_path: Path):
    sf.write(str(tmp_path / "a.wav"), _sine(8000), 8000)
    cfg = PipelineConfig.from_yaml(Path("pipelines/audio_ingest.yaml"))
    resolved = _apply_ingest_audio_params(
        cfg,
        source_dir=tmp_path,
        pcm_sample_rate=None,
        resample="true",
        target_sample_rate=16000,
    )
    assert resolved["resample"] is True
    ops = [str(step.operator) for step in cfg.steps]
    assert "audio.pcm_to_wav" not in ops
    assert "audio.resample" in ops
    by_op = {str(step.operator): step.params for step in cfg.steps}
    assert by_op["audio.resample"]["sample_rate"] == 16000
    assert by_op["audio.resample"]["output_audio_key"] == "resampled_16k"
    assert by_op["quality.probe"]["input_audio_key"] == "ingested"
    assert by_op["ingest.publish_ingested"]["resampled_output_key"] == "resampled_16k"


def test_apply_ingest_params_resample_false_skips_resample(tmp_path: Path):
    pcm = tmp_path / "a.pcm"
    (_sine(8000) * 32767).astype(np.int16).tofile(pcm)
    cfg = PipelineConfig.from_yaml(Path("pipelines/audio_ingest.yaml"))
    _apply_ingest_audio_params(
        cfg,
        source_dir=tmp_path,
        pcm_sample_rate=8000,
        resample="false",
        target_sample_rate=None,
    )
    ops = [str(step.operator) for step in cfg.steps]
    assert "audio.resample" not in ops
    assert "audio.pcm_to_wav" in ops
    by_op = {str(step.operator): step.params for step in cfg.steps}
    assert by_op["audio.pcm_to_wav"]["source_sample_rate"] == 8000
    assert by_op["quality.probe"]["input_audio_key"] == "ingested"


def test_apply_ingest_params_requires_resample(tmp_path: Path):
    sf.write(str(tmp_path / "a.wav"), _sine(16000), 16000)
    cfg = PipelineConfig.from_yaml(Path("pipelines/audio_ingest.yaml"))
    with pytest.raises(typer.BadParameter, match="--resample is required"):
        _apply_ingest_audio_params(
            cfg,
            source_dir=tmp_path,
            pcm_sample_rate=None,
            resample=None,
            target_sample_rate=None,
        )


def test_direct_pcm_resample_and_publish_ingested(tmp_path: Path):
    pcm_path = tmp_path / "demo.pcm"
    (_sine(8000) * 32767).astype(np.int16).tofile(pcm_path)
    sample = Sample(
        id="demo",
        source_path=str(pcm_path),
        sha256="deadbeef",
        audio={"raw": str(pcm_path)},
        labels={"source_sample_rate": 8000},
    )
    derived = tmp_path / "derived"
    cache = tmp_path / "cache"

    resampled = OperatorRegistry.get("audio.resample").process(
        sample,
        OperatorConfig(
            params={
                "input_audio_key": "raw",
                "output_audio_key": "resampled_16k",
                "sample_rate": 16000,
                "headerless_sample_rate": 8000,
            },
            output_dir=derived,
            cache_dir=cache,
        ),
    ).sample
    assert "resampled_16k" in resampled.audio
    assert "pcm_wav" not in resampled.audio
    assert sf.info(resampled.audio["resampled_16k"]).samplerate == 16000
    assert resampled.duration == pytest.approx(0.25, abs=0.05)

    published = OperatorRegistry.get("ingest.publish_ingested").process(
        resampled,
        OperatorConfig(
            params={"resampled_output_key": "resampled_16k"},
            output_dir=derived,
            cache_dir=cache,
        ),
    ).sample
    assert published.audio["ingested"] == resampled.audio["resampled_16k"]
    assert published.labels["ingest_product_from"] == "resampled_16k"


def test_wav_resample_prints_and_writes_resampled_16k(tmp_path: Path, capsys):
    wav_path = tmp_path / "narrow.wav"
    sf.write(str(wav_path), _sine(8000), 8000)
    sample = Sample(
        id="narrow",
        source_path=str(wav_path),
        sha256="beef",
        audio={"raw": str(wav_path)},
        sample_rate=8000,
    )
    out = OperatorRegistry.get("audio.resample").process(
        sample,
        OperatorConfig(
            params={
                "input_audio_key": "raw",
                "output_audio_key": "resampled_16k",
                "sample_rate": 16000,
            },
            output_dir=tmp_path / "derived",
            cache_dir=tmp_path / "cache",
        ),
    ).sample
    captured = capsys.readouterr()
    assert "source_rate=8000" in captured.out
    assert sf.info(out.audio["resampled_16k"]).samplerate == 16000


def test_publish_ingested_from_pcm_wav_when_no_resample(tmp_path: Path):
    pcm_path = tmp_path / "wrap.pcm"
    (_sine(8000) * 32767).astype(np.int16).tofile(pcm_path)
    sample = Sample(
        id="wrap",
        source_path=str(pcm_path),
        sha256="cafe",
        audio={"raw": str(pcm_path)},
        labels={"source_sample_rate": 8000},
    )
    wrapped = OperatorRegistry.get("audio.pcm_to_wav").process(
        sample,
        OperatorConfig(
            params={
                "input_audio_key": "raw",
                "output_audio_key": "pcm_wav",
                "source_sample_rate": 8000,
            },
            output_dir=tmp_path / "derived",
            cache_dir=tmp_path / "cache",
        ),
    ).sample
    published = OperatorRegistry.get("ingest.publish_ingested").process(
        wrapped,
        OperatorConfig(params={}, output_dir=tmp_path / "derived", cache_dir=tmp_path / "cache"),
    ).sample
    assert published.audio["ingested"] == wrapped.audio["pcm_wav"]
    assert published.sample_rate == 8000
    assert "resampled_8k" not in published.audio
    assert "resampled_16k" not in published.audio
