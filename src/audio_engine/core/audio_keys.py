"""Playable / delivery audio key resolution for ingest→ASR→label handoff."""

from __future__ import annotations

from typing import Any, Mapping

# Stable delivery key after ingest (and VAD child WAVs).
INGESTED_KEY = "ingested"

# Preferred lookup order when resolving a playable WAV path.
PLAYABLE_AUDIO_KEYS: tuple[str, ...] = (
    INGESTED_KEY,
    "resampled_16k",
    "resampled_8k",
    "pcm_wav",
)

# Keys that participate in cross-version fallback (not raw/source).
DELIVERY_AUDIO_KEYS = frozenset(PLAYABLE_AUDIO_KEYS)


def _nonempty_path(audio: Mapping[str, Any], key: str) -> str | None:
    value = audio.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def iter_playable_key_order(preferred: str | None = None) -> list[str]:
    """Deduped key order: preferred first, then PLAYABLE_AUDIO_KEYS."""
    ordered: list[str] = []
    if preferred:
        ordered.append(str(preferred))
    for key in PLAYABLE_AUDIO_KEYS:
        if key not in ordered:
            ordered.append(key)
    return ordered


def resolve_audio_path(
    audio: Mapping[str, Any],
    preferred: str,
    *,
    sample_id: str = "?",
    source_path: str | None = None,
) -> tuple[str, str]:
    """Return ``(resolved_key, path)`` for a delivery/playable audio key.

    ``raw`` is not a delivery key: it returns ``audio['raw']`` or ``source_path``.
    """
    key = str(preferred)
    if key == "raw":
        path = _nonempty_path(audio, "raw") or (str(source_path).strip() if source_path else "")
        if not path:
            raise KeyError(f"Audio key 'raw' not found for sample {sample_id}")
        return "raw", path

    if key not in DELIVERY_AUDIO_KEYS:
        path = _nonempty_path(audio, key)
        if path:
            return key, path
        raise KeyError(f"Audio key '{key}' not found for sample {sample_id}")

    for candidate in iter_playable_key_order(key):
        path = _nonempty_path(audio, candidate)
        if path:
            return candidate, path
    raise KeyError(
        f"Audio key '{key}' not found for sample {sample_id} "
        f"(tried {', '.join(iter_playable_key_order(key))})"
    )
