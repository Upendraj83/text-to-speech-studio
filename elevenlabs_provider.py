"""ElevenLabs Neural TTS provider for Text-to-Speech Studio.

Uses Python's standard library HTTP client so no extra SDK dependency is needed.
Supports multilingual synthesis (including Bengali via eleven_v4 / eleven_v4_turbo
/ eleven_v3), dynamic account voice listing, and character-to-subtitle alignment.
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

ELEVENLABS_PREFIX = "elevenlabs:"
ELEVENLABS_API_BASE = "https://api.elevenlabs.io/v1"
DEFAULT_ELEVENLABS_MODEL = "eleven_v4"

# Model catalog with language notes (multilingual_v2 & flash_v2_5 do not list Bengali).
ELEVENLABS_MODELS: List[Dict[str, Any]] = [
    {
        "id": "eleven_v4",
        "name": "Eleven v4 (Best Quality · 90+ langs incl. Bengali)",
        "supports_bengali": True,
        "recommended": True,
    },
    {
        "id": "eleven_v4_turbo",
        "name": "Eleven v4 Turbo (Low Latency · 90+ langs incl. Bengali)",
        "supports_bengali": True,
        "recommended": False,
    },
    {
        "id": "eleven_v3",
        "name": "Eleven v3 (Expressive · 70+ langs incl. Bengali)",
        "supports_bengali": True,
        "recommended": False,
    },
    {
        "id": "eleven_multilingual_v2",
        "name": "Eleven Multilingual v2 (29 langs · no Bengali)",
        "supports_bengali": False,
        "recommended": False,
    },
    {
        "id": "eleven_flash_v2_5",
        "name": "Eleven Flash v2.5 (Fast · 32 langs · no Bengali)",
        "supports_bengali": False,
        "recommended": False,
    },
]

_VALID_MODEL_IDS = {m["id"] for m in ELEVENLABS_MODELS}

_LANGUAGE_LOCALE_MAP = {
    "bn": "bn-BD",
    "ben": "bn-BD",
    "bengali": "bn-BD",
    "bangla": "bn-BD",
    "en": "en-US",
    "eng": "en-US",
    "english": "en-US",
    "hi": "hi-IN",
    "hindi": "hi-IN",
    "es": "es-ES",
    "spanish": "es-ES",
    "fr": "fr-FR",
    "french": "fr-FR",
    "de": "de-DE",
    "german": "de-DE",
    "ja": "ja-JP",
    "japanese": "ja-JP",
    "zh": "zh-CN",
    "chinese": "zh-CN",
    "ko": "ko-KR",
    "korean": "ko-KR",
    "pt": "pt-BR",
    "portuguese": "pt-BR",
    "it": "it-IT",
    "italian": "it-IT",
    "ar": "ar-SA",
    "arabic": "ar-SA",
}

DEFAULT_VOICE_SETTINGS: Dict[str, Any] = {
    "stability": 0.5,
    "similarity_boost": 0.75,
    "style": 0.0,
    "use_speaker_boost": True,
}


def is_elevenlabs_voice(voice: str) -> bool:
    """Return True if the voice identifier targets ElevenLabs."""
    return isinstance(voice, str) and voice.strip().lower().startswith(ELEVENLABS_PREFIX)


def extract_voice_id(voice: str) -> str:
    """Strip the 'elevenlabs:' prefix and validate the voice ID."""
    raw = voice.strip()
    if raw.lower().startswith(ELEVENLABS_PREFIX):
        raw = raw[len(ELEVENLABS_PREFIX):].strip()
    if not raw or not re.fullmatch(r"[A-Za-z0-9_-]{3,128}", raw):
        raise ValueError(
            "Invalid ElevenLabs voice ID. Use format 'elevenlabs:<voice_id>'."
        )
    return raw


def format_voice_name(voice_id: str) -> str:
    """Return canonical studio voice ShortName for an ElevenLabs voice ID."""
    return f"{ELEVENLABS_PREFIX}{extract_voice_id(voice_id)}"


def get_api_key(override: Optional[str] = None) -> Optional[str]:
    """Return an ElevenLabs API key from explicit override or environment."""
    candidate = override if override is not None else os.environ.get("ELEVENLABS_API_KEY")
    if candidate:
        cleaned = candidate.strip()
        if cleaned:
            return cleaned
    return None


def get_default_model(override: Optional[str] = None) -> str:
    """Return the active ElevenLabs model ID."""
    candidate = (override or os.environ.get("ELEVENLABS_MODEL") or DEFAULT_ELEVENLABS_MODEL).strip()
    return candidate if candidate in _VALID_MODEL_IDS else candidate


def rate_to_speed(rate_str: str) -> float:
    """Convert studio rate string (e.g. '+15%', '-10%') to ElevenLabs speed [0.7, 1.2]."""
    match = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*%?\s*$", rate_str or "")
    if not match:
        return 1.0
    speed = 1.0 + (float(match.group(1)) / 100.0)
    return round(max(0.7, min(1.2, speed)), 2)


def _normalize_gender(raw: Optional[str]) -> str:
    value = (raw or "").strip().lower()
    if value in ("female", "woman", "f"):
        return "Female"
    if value in ("male", "man", "m"):
        return "Male"
    return "Neutral"


def _normalize_locale(labels: Dict[str, Any], verified_languages: Optional[List[Dict[str, Any]]] = None) -> str:
    """Best-effort locale derivation from ElevenLabs voice metadata."""
    lang_label = str(labels.get("language") or "").strip().lower()
    accent = str(labels.get("accent") or "").strip().lower()

    if "bengali" in accent or "bangla" in accent or "bangladesh" in accent or "bengali" in lang_label or "bangla" in lang_label:
        if "india" in accent or "kolkata" in accent or "west bengal" in accent:
            return "bn-IN"
        return "bn-BD"

    if lang_label in _LANGUAGE_LOCALE_MAP:
        return _LANGUAGE_LOCALE_MAP[lang_label]

    if verified_languages:
        for entry in verified_languages:
            if not isinstance(entry, dict):
                continue
            code = str(entry.get("locale") or "").strip()
            if code:
                return code
            lang = str(entry.get("language") or "").strip().lower()
            if lang in _LANGUAGE_LOCALE_MAP:
                return _LANGUAGE_LOCALE_MAP[lang]

    return "multi"


def _normalize_voice_entry(item: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize an ElevenLabs API voice object into Studio's voice schema."""
    voice_id = str(item.get("voice_id") or "").strip()
    name = str(item.get("name") or voice_id).strip()
    labels = item.get("labels") if isinstance(item.get("labels"), dict) else {}
    verified = item.get("verified_languages") if isinstance(item.get("verified_languages"), list) else []

    gender = _normalize_gender(labels.get("gender"))
    locale = _normalize_locale(labels, verified)
    category = str(item.get("category") or "premade").strip()
    accent = str(labels.get("accent") or "").strip()
    description = str(labels.get("description") or item.get("description") or "").strip()

    detail_parts = ["ElevenLabs"]
    if accent:
        detail_parts.append(accent)
    elif description:
        detail_parts.append(description[:48])
    if category and category != "premade":
        detail_parts.append(category)

    return {
        "Name": f"ElevenLabs Neural Voice ({locale}, {name})",
        "ShortName": f"{ELEVENLABS_PREFIX}{voice_id}",
        "VoiceId": voice_id,
        "Gender": gender,
        "Locale": locale,
        "SuggestedCodec": "audio-44khz-128kbitrate-mono-mp3",
        "FriendlyName": f"{name} ({' · '.join(detail_parts)})",
        "Status": "GA",
        "Provider": "ElevenLabs",
        "Category": category,
        "Labels": labels,
        "PreviewUrl": item.get("preview_url") or "",
        "VoiceTag": {
            "VoicePersonalities": [p for p in (labels.get("use_case"), labels.get("age"), accent) if p]
        },
    }


def _extract_http_error(exc: urllib.error.HTTPError) -> str:
    """Return a clean human-readable error message from an ElevenLabs HTTPError."""
    try:
        raw = exc.read().decode("utf-8", errors="replace")
        payload = json.loads(raw)
        detail = payload.get("detail")
        if isinstance(detail, dict):
            return str(detail.get("message") or detail.get("status") or exc.reason)
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
        if isinstance(payload.get("message"), str):
            return payload["message"].strip()
    except Exception:
        pass
    return f"HTTP {exc.code}: {exc.reason}"


def _api_request(
    method: str,
    path: str,
    api_key: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: int = 120,
) -> Tuple[bytes, str]:
    """Perform an authenticated request to ElevenLabs REST API."""
    url = f"{ELEVENLABS_API_BASE}{path}"
    headers = {
        "xi-api-key": api_key,
        "Accept": "application/json, audio/mpeg",
        "User-Agent": "TextToSpeechStudio/2.0",
    }
    data: Optional[bytes] = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_type = resp.headers.get("Content-Type", "")
            return resp.read(), content_type
    except urllib.error.HTTPError as exc:
        message = _extract_http_error(exc)
        if exc.code == 401:
            raise RuntimeError(f"ElevenLabs authentication failed: {message}") from exc
        raise RuntimeError(f"ElevenLabs API error ({exc.code}): {message}") from exc
    except urllib.error.URLError as exc:
        raise ConnectionError(f"Could not reach ElevenLabs API: {exc.reason}") from exc


def list_voices(api_key: Optional[str] = None, timeout: int = 15) -> List[Dict[str, Any]]:
    """Fetch voices available on the user's ElevenLabs account."""
    key = get_api_key(api_key)
    if not key:
        raise ValueError(
            "ElevenLabs API key is not configured. Set ELEVENLABS_API_KEY or configure it in ElevenLabs Settings."
        )

    raw_bytes, _ = _api_request("GET", "/voices", api_key=key, timeout=timeout)
    data = json.loads(raw_bytes.decode("utf-8"))
    items = data.get("voices", [])
    if not isinstance(items, list):
        return []

    voices = [_normalize_voice_entry(item) for item in items if isinstance(item, dict) and item.get("voice_id")]
    # Sort Bengali voices first, then alphabetically by name
    voices.sort(key=lambda v: (0 if v["Locale"].startswith("bn") else 1, v["FriendlyName"].lower()))
    return voices


def sanitize_voice_settings(settings: Optional[Dict[str, Any]] = None, rate: str = "+0%") -> Dict[str, Any]:
    """Merge and clamp ElevenLabs voice_settings safely."""
    merged = dict(DEFAULT_VOICE_SETTINGS)
    if isinstance(settings, dict):
        for key in ("stability", "similarity_boost", "style"):
            if key in settings and settings[key] is not None:
                try:
                    merged[key] = round(max(0.0, min(1.0, float(settings[key]))), 3)
                except (TypeError, ValueError):
                    pass
        if "use_speaker_boost" in settings:
            merged["use_speaker_boost"] = bool(settings["use_speaker_boost"])
        if "speed" in settings and settings["speed"] is not None:
            try:
                merged["speed"] = round(max(0.7, min(1.2, float(settings["speed"]))), 2)
            except (TypeError, ValueError):
                pass

    if "speed" not in merged:
        speed = rate_to_speed(rate)
        if speed != 1.0:
            merged["speed"] = speed
    return merged


def alignment_to_cues(alignment: Optional[Dict[str, Any]], max_chars: int = 80) -> List[List[Any]]:
    """Convert ElevenLabs character-level alignment into subtitle cues [start_ms, end_ms, text].

    Groups characters into sentence/phrase cues respecting Bengali danda ('।') and standard punctuation.
    """
    if not isinstance(alignment, dict):
        return []
    chars = alignment.get("characters")
    starts = alignment.get("character_start_times_seconds")
    ends = alignment.get("character_end_times_seconds")
    if not (isinstance(chars, list) and isinstance(starts, list) and isinstance(ends, list)):
        return []
    count = min(len(chars), len(starts), len(ends))
    if count == 0:
        return []

    cues: List[List[Any]] = []
    buf: List[str] = []
    cue_start: Optional[float] = None
    cue_end: Optional[float] = None
    boundary_chars = set(".!?।。！？\n")

    def flush() -> None:
        nonlocal buf, cue_start, cue_end
        text = "".join(buf).strip()
        if text and cue_start is not None and cue_end is not None:
            s_ms = max(0, round(float(cue_start) * 1000))
            e_ms = max(s_ms + 1, round(float(cue_end) * 1000))
            cues.append([s_ms, e_ms, text])
        buf = []
        cue_start = None
        cue_end = None

    for i in range(count):
        ch = str(chars[i])
        st = starts[i]
        en = ends[i]
        if ch == "\n":
            flush()
            continue
        if not buf and ch.isspace():
            continue
        if cue_start is None:
            cue_start = float(st)
        cue_end = float(en)
        buf.append(ch)

        if ch in boundary_chars:
            flush()
        elif len(buf) >= max_chars and ch.isspace():
            flush()

    flush()
    return cues


def synthesize(
    text: str,
    voice: str,
    api_key: Optional[str] = None,
    model_id: Optional[str] = None,
    rate: str = "+0%",
    output_format: str = "mp3_44100_128",
    voice_settings: Optional[Dict[str, Any]] = None,
    with_timestamps: bool = True,
    timeout: int = 120,
) -> Tuple[bytes, List[List[Any]]]:
    """Synthesize speech via ElevenLabs REST API.

    Returns (audio_bytes, cues) where cues is a list of [start_ms, end_ms, text].
    """
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Input text cannot be empty.")

    key = get_api_key(api_key)
    if not key:
        raise ValueError(
            "ElevenLabs API key is not configured. Set ELEVENLABS_API_KEY or configure it in ElevenLabs Settings."
        )

    voice_id = extract_voice_id(voice)
    model = get_default_model(model_id)
    settings = sanitize_voice_settings(voice_settings, rate=rate)

    payload: Dict[str, Any] = {
        "text": cleaned,
        "model_id": model,
        "voice_settings": settings,
    }
    query = urllib.parse.urlencode({"output_format": output_format})
    encoded_id = urllib.parse.quote(voice_id, safe="")

    if with_timestamps:
        path = f"/text-to-speech/{encoded_id}/with-timestamps?{query}"
        raw_bytes, content_type = _api_request("POST", path, api_key=key, payload=payload, timeout=timeout)
        if "json" in content_type.lower() or raw_bytes.lstrip().startswith(b"{"):
            data = json.loads(raw_bytes.decode("utf-8"))
            audio_b64 = data.get("audio_base64") or ""
            if not audio_b64:
                raise RuntimeError("ElevenLabs response did not contain audio data.")
            audio_bytes = base64.b64decode(audio_b64)
            alignment = data.get("alignment") or data.get("normalized_alignment")
            cues = alignment_to_cues(alignment)
            return audio_bytes, cues
        return raw_bytes, []

    path = f"/text-to-speech/{encoded_id}?{query}"
    audio_bytes, _ = _api_request("POST", path, api_key=key, payload=payload, timeout=timeout)
    return audio_bytes, []
