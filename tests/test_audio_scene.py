from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import audio_engine.operators  # noqa: F401
from audio_engine.cli.main import _apply_audio_scene_force
from audio_engine.core.audio_scene import (
    FORCE_SCENE_PRODUCT_AUDIO_KEY,
    FORCE_SCENE_PRODUCT_RATE,
    SCENE_CUISHOU,
    SCENE_FENSHEN,
    SCENE_SHENPI_INTERVIEW,
    SCENE_SHENPI_OUTBOUND,
    SCENE_UNKNOWN,
    force_audio_scene,
    infer_legacy_fenshen_scene,
    parse_force_scene,
    requires_reingest_for_shenpi,
    resolve_audio_scene,
)
from audio_engine.core.operator import OperatorConfig
from audio_engine.core.pipeline import PipelineConfig
from audio_engine.core.registry import OperatorRegistry
from audio_engine.core.sample import Sample


@pytest.mark.parametrize(
    "stem,scene,rate",
    [
        ("fenshen-276cc46a-bf3387be", SCENE_FENSHEN, 16000),
        ("fenshen276cc46a", SCENE_FENSHEN, 16000),
        ("cuishou-8954c68f-2ab22138", SCENE_CUISHOU, 8000),
        ("cuishou8954c68f", SCENE_CUISHOU, 8000),
        ("shenpi_ai-c24b27s-V2610091", SCENE_SHENPI_INTERVIEW, 8000),
        ("shepi_ai-h726h9999-Ph829888", SCENE_SHENPI_INTERVIEW, 8000),
        ("shepi_ai-V726-8jP29887", SCENE_SHENPI_INTERVIEW, 8000),
        ("shepi_ai-7jsn7288-8j22j987", SCENE_SHENPI_OUTBOUND, 16000),
        ("shepi_ai-V726-8j229887", SCENE_SHENPI_OUTBOUND, 16000),
        ("other_file", SCENE_UNKNOWN, None),
    ],
)
def test_resolve_audio_scene_happy(stem, scene, rate):
    result = resolve_audio_scene(stem)
    assert result.scene == scene
    assert result.source_sample_rate == rate
    assert result.rejected is False


def test_resolve_rejects_malformed_shenpi():
    missing = resolve_audio_scene("shenpi_ai-onlymid")
    assert missing.rejected is True
    assert missing.reject_reason == "shenpi_missing_second_separator"

    empty = resolve_audio_scene("shepi_ai--V123")
    assert empty.rejected is True
    assert empty.reject_reason == "shenpi_empty_mid_or_suffix"


def test_legacy_helpers():
    assert infer_legacy_fenshen_scene("fenshen-1", {}) == SCENE_FENSHEN
    assert infer_legacy_fenshen_scene("other", {}) is None
    assert requires_reingest_for_shenpi("shenpi_ai-a-b", {}) is True
    assert requires_reingest_for_shenpi("shenpi_ai-a-b", {"audio_scene": "shenpi_outbound"}) is False


@pytest.mark.parametrize(
    "scene,rate",
    [
        (SCENE_FENSHEN, 16000),
        (SCENE_CUISHOU, 8000),
        (SCENE_SHENPI_INTERVIEW, 8000),
        (SCENE_SHENPI_OUTBOUND, 16000),
    ],
)
def test_force_audio_scene(scene, rate):
    result = force_audio_scene(scene)
    assert result.scene == scene
    assert result.source_sample_rate == rate
    assert result.rejected is False
    assert result.matched_prefix == f"force:{scene}"


def test_parse_force_scene_rejects_unknown_and_alias():
    assert parse_force_scene(None) is None
    assert parse_force_scene("  cuishou ") == SCENE_CUISHOU
    with pytest.raises(ValueError, match="force_scene must be one of"):
        parse_force_scene("shenpi")
    with pytest.raises(ValueError, match="force_scene must be one of"):
        parse_force_scene("unknown")


def test_force_scene_product_override_only_cuishou():
    assert FORCE_SCENE_PRODUCT_RATE[SCENE_CUISHOU] == 8000
    assert FORCE_SCENE_PRODUCT_AUDIO_KEY[SCENE_CUISHOU] == "resampled_8k"
    assert SCENE_FENSHEN not in FORCE_SCENE_PRODUCT_RATE
    assert SCENE_SHENPI_INTERVIEW not in FORCE_SCENE_PRODUCT_AUDIO_KEY


def test_apply_audio_scene_force_cuishou_retargets_ingest_steps():
    cfg = PipelineConfig.from_yaml(Path("pipelines/audio_ingest.yaml"))
    _apply_audio_scene_force(cfg, "cuishou")
    by_op = {str(step.operator): step.params for step in cfg.steps}
    assert by_op["ingest.resolve_audio_scene"]["force_scene"] == SCENE_CUISHOU
    assert by_op["audio.pcm_to_wav"]["sample_rate"] == 8000
    assert by_op["audio.pcm_to_wav"]["source_sample_rate"] == 8000
    assert by_op["audio.resample"]["sample_rate"] == 8000
    assert by_op["audio.resample"]["output_audio_key"] == "resampled_8k"
    assert by_op["quality.probe"]["input_audio_key"] == "resampled_8k"


def test_apply_audio_scene_force_fenshen_keeps_16k_product_keys():
    cfg = PipelineConfig.from_yaml(Path("pipelines/audio_ingest.yaml"))
    _apply_audio_scene_force(cfg, "fenshen")
    by_op = {str(step.operator): step.params for step in cfg.steps}
    assert by_op["ingest.resolve_audio_scene"]["force_scene"] == SCENE_FENSHEN
    assert by_op["audio.pcm_to_wav"]["sample_rate"] == 16000
    assert by_op["audio.resample"]["sample_rate"] == 16000
    assert by_op["audio.resample"]["output_audio_key"] == "resampled_16k"
    assert by_op["quality.probe"]["input_audio_key"] == "resampled_16k"


def test_cuishou_force_pcm_and_resample_stay_8k(tmp_path: Path):
    """Headerless 8 kHz PCM → pcm_to_wav(target 8k) → resample(8k) → resampled_8k."""
    pcm_path = tmp_path / "cuishou-demo.pcm"
    t = np.linspace(0, 0.25, int(8000 * 0.25), endpoint=False)
    samples = (0.2 * np.sin(2 * np.pi * 440.0 * t) * 32767).astype(np.int16)
    samples.tofile(pcm_path)

    sample = Sample(
        id="cuishou-demo",
        source_path=str(pcm_path),
        sha256="deadbeef",
        audio={"raw": str(pcm_path)},
        labels={
            "audio_scene": SCENE_CUISHOU,
            "source_sample_rate": 8000,
        },
    )
    derived = tmp_path / "derived"
    cache = tmp_path / "cache"

    pcm_op = OperatorRegistry.get("audio.pcm_to_wav")
    pcm_result = pcm_op.process(
        sample,
        OperatorConfig(
            params={
                "input_audio_key": "raw",
                "output_audio_key": "pcm_wav",
                "sample_rate": 8000,
                "source_sample_rate": 8000,
                "channels": 1,
            },
            output_dir=derived,
            cache_dir=cache,
        ),
    )
    mid = pcm_result.sample
    assert mid.sample_rate == 8000
    assert sf.info(mid.audio["pcm_wav"]).samplerate == 8000

    resample_op = OperatorRegistry.get("audio.resample")
    out = resample_op.process(
        mid,
        OperatorConfig(
            params={
                "input_audio_key": "pcm_wav",
                "output_audio_key": "resampled_8k",
                "sample_rate": 8000,
            },
            output_dir=derived,
            cache_dir=cache,
        ),
    ).sample
    assert "resampled_8k" in out.audio
    assert "resampled_16k" not in out.audio
    assert out.sample_rate == 8000
    assert sf.info(out.audio["resampled_8k"]).samplerate == 8000
