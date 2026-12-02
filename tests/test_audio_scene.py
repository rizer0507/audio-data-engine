from __future__ import annotations

import pytest

from audio_engine.core.audio_scene import (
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
