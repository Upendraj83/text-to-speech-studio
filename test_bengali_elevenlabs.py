"""Automated tests for Bengali language support and ElevenLabs integration."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import shutil
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import elevenlabs_provider
import studio_audio
from tts_engine import BENGALI_EDGE_VOICES, TTSStudioEngine


class _FakeResponse:
    def __init__(self, body: bytes, content_type: str = "application/json") -> None:
        self._body = body
        self.headers = {"Content-Type": content_type}

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> bool:
        return False


class TestBengaliAndElevenLabs(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="tts_bn_el_"))
        self.engine = TTSStudioEngine(data_dir=str(self.temp_dir))
        # Seed minimal Edge voice cache so tests stay 100% offline
        (self.temp_dir / "voices_cache.json").write_text(
            json.dumps(
                [
                    {
                        "Name": "Microsoft Christopher",
                        "ShortName": "en-US-ChristopherNeural",
                        "Gender": "Male",
                        "Locale": "en-US",
                        "FriendlyName": "Christopher",
                        "Provider": "Edge TTS",
                    }
                ]
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # ---------------------------------------------------------------- Bengali

    def test_bengali_voices_injected_male_and_female(self) -> None:
        voices = self.engine.list_voices_sync()
        ids = {v["ShortName"] for v in voices}
        for expected in (
            "bn-BD-NabanitaNeural",
            "bn-BD-PradeepNeural",
            "bn-IN-TanishaaNeural",
            "bn-IN-BashkarNeural",
        ):
            self.assertIn(expected, ids)

        bd_female = asyncio.run(self.engine.filter_voices(locale="bn-BD", gender="Female"))
        bd_male = asyncio.run(self.engine.filter_voices(locale="bn-BD", gender="Male"))
        in_female = asyncio.run(self.engine.filter_voices(locale="bn-IN", gender="Female"))
        in_male = asyncio.run(self.engine.filter_voices(locale="bn-IN", gender="Male"))
        all_bn = asyncio.run(self.engine.filter_voices(locale="bn"))

        self.assertEqual([v["ShortName"] for v in bd_female], ["bn-BD-NabanitaNeural"])
        self.assertEqual([v["ShortName"] for v in bd_male], ["bn-BD-PradeepNeural"])
        self.assertEqual([v["ShortName"] for v in in_female], ["bn-IN-TanishaaNeural"])
        self.assertEqual([v["ShortName"] for v in in_male], ["bn-IN-BashkarNeural"])
        self.assertEqual(len(all_bn), len(BENGALI_EDGE_VOICES))

    def test_bengali_presets(self) -> None:
        presets = self.engine.get_all_presets()
        self.assertEqual(presets["bengali_bd_female"]["voice"], "bn-BD-NabanitaNeural")
        self.assertEqual(presets["bengali_bd_male"]["voice"], "bn-BD-PradeepNeural")
        self.assertEqual(presets["bengali_in_female"]["voice"], "bn-IN-TanishaaNeural")
        self.assertEqual(presets["bengali_in_male"]["voice"], "bn-IN-BashkarNeural")

    def test_bengali_metrics_phrases_and_pronunciation(self) -> None:
        text = "আমি বাংলায় গান গাই। তুমি কেমন আছো?"
        metrics = self.engine.analyze_text(text)
        self.assertEqual(metrics.word_count, 7)
        self.assertEqual(metrics.sentence_count, 2)
        self.assertGreater(metrics.estimated_duration_seconds, 1.0)

        parts = studio_audio.phrases(text)
        self.assertEqual(parts, ["আমি বাংলায় গান গাই।", "তুমি কেমন আছো?"])

        spoken, _ = studio_audio.pronunciation(
            "আমরা ঢাকায় থাকি।",
            [{"word": "ঢাকায়", "spoken": "ঢাকা শহরে", "locale": "bn-BD"}],
            "bn-BD-NabanitaNeural",
        )
        self.assertEqual(spoken, "আমরা ঢাকা শহরে থাকি।")

    def test_dialogue_parser_bengali_and_elevenlabs(self) -> None:
        script = (
            "[নবনীতা | bn-BD-NabanitaNeural]: স্বাগতম!\n"
            "[প্রদীপ | bn-BD-PradeepNeural | rate=+5%]: ধন্যবাদ।\n"
            "[Host | elevenlabs:21m00Tcm4TlvDq8ikWAM]: Hello from ElevenLabs!"
        )
        lines = self.engine.parse_dialogue_script(script)
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0].voice, "bn-BD-NabanitaNeural")
        self.assertEqual(lines[1].voice, "bn-BD-PradeepNeural")
        self.assertEqual(lines[1].rate, "+5%")
        self.assertEqual(lines[2].voice, "elevenlabs:21m00Tcm4TlvDq8ikWAM")

    # ------------------------------------------------------------- ElevenLabs

    def test_elevenlabs_helpers(self) -> None:
        self.assertTrue(elevenlabs_provider.is_elevenlabs_voice("elevenlabs:abc123"))
        self.assertFalse(elevenlabs_provider.is_elevenlabs_voice("bn-BD-NabanitaNeural"))
        self.assertEqual(elevenlabs_provider.extract_voice_id("elevenlabs:21m00Tcm4TlvDq8ikWAM"), "21m00Tcm4TlvDq8ikWAM")
        with self.assertRaises(ValueError):
            elevenlabs_provider.extract_voice_id("elevenlabs:bad voice id!")

        self.assertEqual(elevenlabs_provider.rate_to_speed("+15%"), 1.15)
        self.assertEqual(elevenlabs_provider.rate_to_speed("+100%"), 1.2)
        self.assertEqual(elevenlabs_provider.rate_to_speed("-60%"), 0.7)

        settings = elevenlabs_provider.sanitize_voice_settings({"stability": 1.5, "similarity_boost": -0.2, "style": 0.4})
        self.assertEqual(settings["stability"], 1.0)
        self.assertEqual(settings["similarity_boost"], 0.0)
        self.assertEqual(settings["style"], 0.4)

    def test_elevenlabs_alignment_to_cues_with_bengali(self) -> None:
        text = "হ্যালো! কেমন?"
        alignment = {
            "characters": list(text),
            "character_start_times_seconds": [i * 0.1 for i in range(len(text))],
            "character_end_times_seconds": [(i + 1) * 0.1 for i in range(len(text))],
        }
        cues = elevenlabs_provider.alignment_to_cues(alignment)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0][2], "হ্যালো!")
        self.assertEqual(cues[1][2], "কেমন?")
        self.assertLess(cues[0][0], cues[0][1])

    def test_elevenlabs_missing_key_raises_cleanly(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "ELEVENLABS_API_KEY"):
                elevenlabs_provider.list_voices(api_key=None)
            with self.assertRaisesRegex(ValueError, "ELEVENLABS_API_KEY"):
                elevenlabs_provider.synthesize("Hello", "elevenlabs:21m00Tcm4TlvDq8ikWAM", api_key=None)

    def test_elevenlabs_list_voices_and_synthesize_mocked(self) -> None:
        captured = {}

        def fake_urlopen(req, timeout=15):
            captured["url"] = req.full_url
            captured["key"] = req.headers.get("Xi-api-key")
            if req.full_url.endswith("/voices"):
                payload = {
                    "voices": [
                        {
                            "voice_id": "voiceEN01",
                            "name": "Adam",
                            "category": "premade",
                            "labels": {"gender": "male", "accent": "american", "language": "en"},
                        },
                        {
                            "voice_id": "voiceBN01",
                            "name": "Ananya",
                            "category": "cloned",
                            "labels": {"gender": "female", "accent": "bengali bangladesh", "language": "bn"},
                        },
                    ]
                }
                return _FakeResponse(json.dumps(payload).encode("utf-8"))

            body = json.loads(req.data.decode("utf-8"))
            captured["body"] = body
            fake_mp3 = b"ID3" + b"\x00" * 64
            text = body["text"]
            resp = {
                "audio_base64": base64.b64encode(fake_mp3).decode("ascii"),
                "alignment": {
                    "characters": list(text),
                    "character_start_times_seconds": [i * 0.05 for i in range(len(text))],
                    "character_end_times_seconds": [(i + 1) * 0.05 for i in range(len(text))],
                },
            }
            return _FakeResponse(json.dumps(resp).encode("utf-8"))

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            status = self.engine.configure_elevenlabs(
                api_key="sk_test_secret_123",
                model_id="eleven_v4",
                voice_settings={"stability": 0.6},
            )
            self.assertTrue(status["configured"])
            self.assertEqual(status["source"], "session")
            self.assertNotIn("sk_test_secret_123", json.dumps(status))

            el_voices = self.engine.refresh_elevenlabs_voices()
            self.assertEqual(len(el_voices), 2)
            # Bengali voice should be sorted first
            self.assertEqual(el_voices[0]["ShortName"], "elevenlabs:voiceBN01")
            self.assertEqual(el_voices[0]["Locale"], "bn-BD")
            self.assertEqual(el_voices[0]["Gender"], "Female")
            self.assertEqual(el_voices[0]["Provider"], "ElevenLabs")

            # Must appear in combined list_voices_sync() without leaking to voices_cache.json
            all_voices = self.engine.list_voices_sync()
            self.assertIn("elevenlabs:voiceBN01", {v["ShortName"] for v in all_voices})
            cache_text = (self.temp_dir / "voices_cache.json").read_text(encoding="utf-8")
            self.assertNotIn("elevenlabs:voiceBN01", cache_text)
            self.assertNotIn("sk_test_secret_123", cache_text)

            out_mp3 = self.temp_dir / "bn_eleven.mp3"
            res = self.engine.synthesize_sync(
                text="স্বাগতম!",
                voice="elevenlabs:voiceBN01",
                output_path=str(out_mp3),
                rate="+10%",
                generate_subtitles=True,
            )
            self.assertTrue(out_mp3.exists())
            self.assertIn("/with-timestamps", captured["url"])
            self.assertEqual(captured["key"], "sk_test_secret_123")
            self.assertEqual(captured["body"]["model_id"], "eleven_v4")
            self.assertEqual(captured["body"]["voice_settings"]["speed"], 1.1)
            self.assertEqual(captured["body"]["voice_settings"]["stability"], 0.6)
            self.assertIn("স্বাগতম!", res.srt_subtitles or "")
            self.assertTrue(Path(res.srt_path).exists())
            self.assertTrue(Path(res.vtt_path).exists())

            # Clear session key removes ElevenLabs voices from list
            cleared = self.engine.configure_elevenlabs(clear_key=True)
            self.assertEqual(cleared["voice_count"], 0)
            self.assertNotIn("elevenlabs:voiceBN01", {v["ShortName"] for v in self.engine.list_voices_sync()})

    def test_elevenlabs_http_401_error_message(self) -> None:
        err = urllib.error.HTTPError(
            url="https://api.elevenlabs.io/v1/voices",
            code=401,
            msg="Unauthorized",
            hdrs=None,
            fp=io.BytesIO(json.dumps({"detail": {"message": "Invalid API key"}}).encode("utf-8")),
        )
        with patch("urllib.request.urlopen", side_effect=err):
            with self.assertRaisesRegex(RuntimeError, "authentication failed: Invalid API key"):
                elevenlabs_provider.list_voices(api_key="sk_bad")

    def test_take_key_changes_with_elevenlabs_model(self) -> None:
        from tts_engine import DialogueLine

        line = DialogueLine(speaker="Host", text="হ্যালো", voice="elevenlabs:voiceBN01")
        k1 = studio_audio.take_key(line, [], model_id="eleven_v4")
        k2 = studio_audio.take_key(line, [], model_id="eleven_v3")
        self.assertNotEqual(k1, k2)

    def test_providers_include_elevenlabs(self) -> None:
        providers = self.engine.get_available_providers()
        self.assertIn("Edge TTS", providers)
        self.assertIn("ECHON", providers)
        self.assertIn("ElevenLabs", providers)


if __name__ == "__main__":
    unittest.main()
