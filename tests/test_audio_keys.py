from __future__ import annotations

import pytest

from audio_engine.core.audio_keys import resolve_audio_path
from audio_engine.core.sample import Sample


def test_resolve_prefers_requested_then_ingested():
    audio = {"resampled_16k": "/a/old.wav", "ingested": "/a/new.wav"}
    key, path = resolve_audio_path(audio, "ingested", sample_id="s1")
    assert key == "ingested"
    assert path == "/a/new.wav"


def test_resolve_ingested_falls_back_to_resampled_16k():
    key, path = resolve_audio_path(
        {"resampled_16k": "/a/old.wav"},
        "ingested",
        sample_id="s1",
    )
    assert key == "resampled_16k"
    assert path == "/a/old.wav"


def test_resolve_resampled_16k_falls_back_to_ingested():
    key, path = resolve_audio_path(
        {"ingested": "/a/new.wav"},
        "resampled_16k",
        sample_id="s1",
    )
    assert key == "ingested"
    assert path == "/a/new.wav"


def test_raw_does_not_use_playable_fallback():
    with pytest.raises(KeyError, match="raw"):
        resolve_audio_path({"ingested": "/a/new.wav"}, "raw", sample_id="s1")
    key, path = resolve_audio_path(
        {},
        "raw",
        sample_id="s1",
        source_path="/a/source.pcm",
    )
    assert key == "raw"
    assert path == "/a/source.pcm"


def test_sample_audio_path_bidirectional_fallback():
    only_new = Sample(
        id="n",
        source_path="/x.pcm",
        audio={"ingested": "/n.wav"},
    )
    assert only_new.audio_path("resampled_16k") == "/n.wav"
    only_old = Sample(
        id="o",
        source_path="/x.pcm",
        audio={"resampled_16k": "/o.wav"},
    )
    assert only_old.audio_path("ingested") == "/o.wav"
