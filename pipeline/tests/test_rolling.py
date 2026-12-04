import json
from pathlib import Path
import tempfile
from threading import Event
import unittest

import httpx

from ovisocr3_pipeline.documents import recognize_pages
from ovisocr3_pipeline.pages import Page
from ovisocr3_pipeline.serving import ManagedRecognizer


class RollingPages(unittest.TestCase):
    def test_prediction_order_and_native_page_with_out_of_order_finishes(self):
        later_finished = Event()

        class Reversed:
            def start(self):
                pass

            def recognize_file(self, path, task, filter_imgtags):
                if path.name == "1.png":
                    if not later_finished.wait(4):
                        raise TimeoutError("Two pages should be runnable at the same time")
                else:
                    later_finished.set()
                return {"text": path.name, "raw": path.name, "finish_reason": "stop", "tokens": 1}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, last = root / "1.png", root / "3.png"
            first.touch()
            last.touch()
            pages = [
                Page(1, first, None, {"method": "ovisocr3"}),
                Page(2, None, "born digital", {"method": "native_pdf"}),
                Page(3, last, None, {"method": "ovisocr3"}),
            ]
            rows = recognize_pages(pages, Reversed(), "document_markdown", True)
            self.assertEqual([row["text"] for row in rows], ["1.png", "born digital", "3.png"])
            self.assertFalse(first.exists() or last.exists())

    def test_missing_terminal_event_preserves_partial_text(self):
        def truncated(request):
            body = json.loads(request.content)
            self.assertEqual(body["messages"][0]["content"][1]["text"], "frozen prompt")
            self.assertEqual(body["max_tokens"], 16384)
            return httpx.Response(
                200, text='data: {"choices":[{"delta":{"content":"Recovered prefix"}}]}\n\n'
            )

        with tempfile.TemporaryDirectory() as tmp, ManagedRecognizer(tmp) as model:
            image = Path(tmp) / "page.png"
            image.write_bytes(b"tiny-stream-transport-fixture")
            model.client = httpx.Client(
                transport=httpx.MockTransport(truncated), base_url="http://localhost"
            )
            model.prompts = {"document_markdown": "frozen prompt"}
            row = model.recognize_file(image, "document_markdown")
            self.assertEqual((row["raw"], row["finish_reason"]), ("Recovered prefix", "incomplete"))


if __name__ == "__main__":
    unittest.main()
