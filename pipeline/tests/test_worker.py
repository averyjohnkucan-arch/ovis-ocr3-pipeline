import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pymupdf


class HostProtocol(unittest.TestCase):
    def test_native_conversion_survives_an_invalid_request_and_needs_no_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            document = root / "notice.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((50, 60), "The archival library opens on Tuesday.")
                pdf.save(document)
            requests = [
                {"version": 1, "id": "bad", "input": "relative"},
                {"version": 1, "id": "valid", "input": str(document)},
            ]
            run = subprocess.run(
                [sys.executable, "-m", "ovisocr3_pipeline", "worker", "--model-dir", str(root / "empty")],
                input="".join(json.dumps(row) + "\n" for row in requests),
                capture_output=True,
                text=True,
                check=True,
                timeout=45,
            )
            error, valid = [json.loads(line) for line in run.stdout.splitlines()]
            self.assertEqual((error["id"], error["status"]), ("bad", "error"))
            self.assertEqual(
                (valid["id"], valid["status"], valid["native_pages"]), ("valid", "complete", 1)
            )
            self.assertIn("Tuesday", valid["markdown"])
            self.assertEqual(valid["model_startup_seconds"], 0)
            self.assertEqual(valid["page_results"][0]["text"].strip(), valid["markdown"].strip())
            self.assertEqual(valid["backend"], "ovis3-bf16")


if __name__ == "__main__":
    unittest.main()
