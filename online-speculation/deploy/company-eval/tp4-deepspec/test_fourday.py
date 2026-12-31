import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import fourday_static as static
import pace_pair as pair


def stream(*choices):
    events = [{"choices": [choice]} for choice in choices]
    events.append({"choices": [], "usage": {"prompt_tokens": 64, "completion_tokens": 32}})
    return io.BytesIO(b"".join(b"data: " + json.dumps(event).encode() + b"\n\n"
                              for event in events) + b"data: [DONE]\n\n")


class FourdayTests(unittest.TestCase):
    @patch.object(static, "build_opener")
    def test_text_only_sampling(self, opener):
        opener.return_value.open.side_effect = [
            stream({"text": "测试"}, {"text": str(i)}) for i in range(3)
        ]
        static.probe_sampling(False)
        self.assertEqual(opener.return_value.open.call_count, 3)

    @patch.object(static, "build_opener")
    def test_sampling_rejects_identical_text_with_different_chunking(self, opener):
        opener.return_value.open.side_effect = [
            stream({"text": "测试"}), stream({"text": "测"}, {"text": "试"}),
            stream({"text": "测试"}, {"text": ""}),
        ]
        with self.assertRaisesRegex(ValueError, "temperature appears inactive"):
            static.probe_sampling(False)

    @patch.object(static, "build_opener")
    def test_token_ids_take_priority(self, opener):
        opener.return_value.open.return_value = stream({"text": "测试", "token_ids": [1, 2]})
        result = static.request(dict(tokens=[1]*64, limit=32), 1.0, "probe", 1)
        self.assertEqual(result["digest"], hashlib.sha256(json.dumps([1, 2]).encode()).hexdigest())

    def test_revision_refresh_removes_obsolete_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "orthrus"
            dest.mkdir()
            (dest / ".revision").write_text("old")
            (dest / "obsolete.py").touch()
            with patch.object(pair, "ROOT", root), patch.object(pair.sp, "run"), \
                    patch.object(pair, "out", return_value="new"):
                with self.assertRaisesRegex(ValueError, "existing revision"):
                    pair.fetch("orthrus", "new", "repo", "new")
                with self.assertRaises(FileNotFoundError):
                    pair.fetch("orthrus", "new", "repo", "new", refresh=True)
                self.assertTrue((dest / "obsolete.py").exists())

                def checkout(args, **kwargs):
                    if "checkout" in args:
                        source = Path(args[2]) / "pypto-serving-qwen3.8-27B-tp4"
                        (source / "serving/orthrus").mkdir(parents=True)
                        (source / "pypto.pin").write_text(pair.PIN)
                        for name in ("config.py", "checkpoint.py"):
                            (source / "serving/orthrus" / name).write_text("TRAINED_BLOCK_SIZES")

                pair.sp.run.side_effect = checkout
                pair.fetch("orthrus", "new", "repo", "new", refresh=True)
                self.assertEqual((dest / ".revision").read_text().strip(), "new")
                self.assertFalse((dest / "obsolete.py").exists())


if __name__ == "__main__":
    unittest.main()
