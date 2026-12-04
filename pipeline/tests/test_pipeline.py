import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ovisocr3_pipeline import install as installer
from ovisocr3_pipeline.documents import convert
from ovisocr3_pipeline.postprocess import figures, markdown


class Model:
    startup_seconds = 0

    def start(self):
        pass

    def recognize_file(self, path, task, filter_imgtags=True):
        assert path.is_file()
        return {"raw": "Known receipt", "text": "Known receipt", "finish_reason": "stop", "tokens": 2}


class PipelineChecks(unittest.TestCase):
    def test_markdown_uses_published_block_filter_then_tail_cleanup(self):
        raw = ' Title\n\n<img src="images/bbox_10_20_410_520.jpg" />\n\nFigure 1. '
        self.assertEqual(markdown(raw), "Title\n\nFigure 1.")
        self.assertIn("<img", markdown(raw, False))
        self.assertEqual(figures(raw, 4)[0]["bbox"], [10, 20, 410, 520])
        self.assertEqual(figures(raw, 4)[0]["page"], 4)

    def test_existing_link_skips_all_weight_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b"small model"
            canonical = root / "canonical"
            canonical.write_bytes(data)
            md = {
                "path": "model.safetensors",
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "parts": [],
            }
            manifest = {"weight": md, "support": {"files": []}, "revision": "test", "tag": "test"}
            target = root / "consumer"
            target.mkdir()
            (target / "model.safetensors").symlink_to(canonical)
            with (
                patch.object(installer, "MANIFEST", manifest),
                patch.object(installer, "download", side_effect=AssertionError),
            ):
                receipt = installer.install(target, event=lambda x: None)
            self.assertEqual(receipt["model_md5_local"], hashlib.md5(data).hexdigest())

    def test_scan_and_native_pages_report_and_resume(self):
        import pymupdf
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "mixed.pdf"
            image = io.BytesIO()
            Image.new("RGB", (120, 64), "white").save(image, "PNG")
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_text((38, 90), "The archive holds fifty original volumes.")
                page = doc.new_page()
                page.insert_image(page.rect, stream=image.getvalue())
                doc.save(pdf)
            args = {"input": str(pdf), "output": str(root / "out.md")}
            result = convert(args, Model())
            self.assertEqual((result["pages"], result["native_pages"]), (2, 1))
            self.assertIn("fifty", result["markdown"])
            self.assertIn("Known receipt", result["markdown"])
            self.assertTrue(convert(dict(args, resume=True), Model())["resumed"])
            with self.assertRaises(FileExistsError):
                convert(args, Model())
            (root / "out.md").write_text("stale")
            self.assertFalse(convert(dict(args, resume=True), Model()).get("resumed", False))


if __name__ == "__main__":
    unittest.main()
