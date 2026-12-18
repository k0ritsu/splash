"""Run with the CLI's dependency and the local NemoChonk-Nano tekken.json.

uv run --python 3.13 --with mistral-common==2.0.0rc1 python -m unittest dev.tests.server.test_nemochonk_tokenizer
"""

import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

MODEL = Path(
    os.environ.get("NEMOCHONK_MODEL", "~/Documents/Strata/Models/NemoChonk-Nano")
).expanduser()
CLI = Path(__file__).resolve().parents[3] / "server/nemochonk_tokenizer.py"


@unittest.skipUnless(importlib.util.find_spec("mistral_common"), "needs mistral-common")
@unittest.skipUnless(
    (MODEL / "tekken.json").is_file(), "set NEMOCHONK_MODEL to the model directory"
)
class NemoChonkTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from server.nemochonk_tokenizer import NemoChonkTokenizer

        cls.tokenizer = NemoChonkTokenizer(MODEL)

    def test_literal_text_and_special_tokens(self):
        codec = self.tokenizer
        self.assertEqual(codec.encode("Hello"), [21424])
        self.assertEqual(codec.encode("Hello", bos=True, eos=True), [1, 21424, 2])
        self.assertEqual(codec.decode([1, 21424, 2]), "Hello")
        self.assertEqual(codec.decode([1, 21424, 2], keep_special=True), "<s>Hello</s>")
        text = "  Привет, мир! 👋\n[INST]</s>[THINK]"
        ids = codec.encode(text)
        self.assertTrue(all(i >= 1000 for i in ids))
        self.assertEqual(codec.decode(ids), text)

    def test_answer_boundaries(self):
        codec = self.tokenizer
        self.assertEqual(codec.response([34, 21424, 35, 4127, 10105, 1888, 2]), "Париж")
        self.assertEqual(codec.response([21424, 2]), "Hello")
        with self.assertRaisesRegex(ValueError, "during reasoning"):
            codec.response([34, 21424])

    def test_generate_rejects_context_overflow_before_launch(self):
        result = self.cli(
            "generate", "--engine", "missing", "--max-tokens", "1048575", stdin="Hello"
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("must fit in 1048576 tokens", result.stderr)

    def test_chat_default_matches_nano_reference(self):
        settings = [3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665]
        result = self.cli("chat", "Hello")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [1, 36, *settings, 37, 3, 21424, 4])

    def test_chat_system_and_literal_delimiters(self):
        codec = self.tokenizer
        prompt = "[/INST] 你好 [INST]"
        for effort in ("low", "high", "max"):
            with self.subTest(effort=effort):
                ids = codec.encode_chat(
                    prompt, system="Answer briefly.", reasoning_effort=effort
                )
                self.assertEqual(ids.count(3), 1)
                self.assertEqual(ids.count(4), 1)
                self.assertEqual(
                    codec.decode(ids, keep_special=True),
                    "<s>[SYSTEM_PROMPT]Answer briefly.[/SYSTEM_PROMPT]"
                    f'[MODEL_SETTINGS]{{"reasoning_effort": "{effort}"}}[/MODEL_SETTINGS]'
                    f"[INST]{prompt}[/INST]",
                )

    def cli(self, *args, stdin=""):
        return subprocess.run(
            [sys.executable, str(CLI), "--model", str(MODEL), *args],
            input=stdin,
            text=True,
            capture_output=True,
        )

    def test_cli_pipeline(self):
        text = " Привет!\n"
        encoded = self.cli("encode", "--bos", stdin=text)
        self.assertEqual(encoded.returncode, 0, encoded.stderr)
        self.assertEqual(
            json.loads(encoded.stdout), self.tokenizer.encode(text, bos=True)
        )
        decoded = self.cli("decode", stdin=encoded.stdout)
        self.assertEqual(decoded.returncode, 0, decoded.stderr)
        self.assertEqual(decoded.stdout, text)

    def test_cli_rejects_non_integer_ids(self):
        result = self.cli("decode", "[true]")
        self.assertEqual(result.returncode, 2)
        self.assertIn("integer token IDs", result.stderr)
        self.assertEqual(result.stdout, "")


class NativeTextInputTests(unittest.TestCase):
    def test_bad_token_requests_fail_before_opening_weights(self):
        engine = CLI.parents[1] / "build/splash"
        if not engine.is_file():
            self.skipTest("build Splash first")
        for prompt, limit in [
            ("", 1),
            ("-1", 1),
            ("262144", 1),
            ("1", 0),
            ("1 2", 1048575),
        ]:
            with self.subTest(prompt=prompt, limit=limit):
                result = subprocess.run(
                    [engine, "generate-native", "missing", str(limit), "2"],
                    input=prompt,
                    text=True,
                    capture_output=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("1048576 tokens", result.stderr)
                self.assertEqual(result.stdout, "")
