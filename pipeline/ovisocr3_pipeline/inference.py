"""Use ATH-MaaS's pinned OvisOCR3 model-card settings for independent image requests."""
import json
from pathlib import Path
import time

from .postprocess import markdown

SETTINGS = json.loads(Path(__file__).with_name("card-settings.json").read_bytes())
TASKS = ("document_markdown", "chart_parsing", "figure_captioning", "formula_recognition", "plain_ocr",
         "document_structured", "document_layout")


class Recognizer:
    def __init__(self, model_dir):
        from vllm import LLM, SamplingParams
        from importlib.metadata import version
        if version("vllm") != SETTINGS["vllm"]:
            raise RuntimeError(f'This release requires vLLM {SETTINGS["vllm"]}.')
        self.root = Path(model_dir).resolve()
        started = time.monotonic()
        self.engine = LLM(model=str(self.root), **SETTINGS["LLM"])
        self.tokenizer = self.engine.get_tokenizer()
        self.sampling = SamplingParams(**SETTINGS["sampling"])
        self.startup_seconds = time.monotonic() - started

    def generate(self, images, task="document_markdown", filter_imgtags=True):
        if task not in TASKS:
            raise ValueError(f"Unsupported task: {task}")
        text = (self.root / "prompts" / (task + ".txt")).read_text(encoding="utf-8")
        prompt = self.tokenizer.apply_chat_template([{"role":"user", "content":[
            {"type":"image"}, {"type":"text","text":text}]}], **SETTINGS["chat_template"])
        inputs = [{"prompt":prompt, "multi_modal_data":{"image":[image.convert("RGB")]},
                   "mm_processor_kwargs":SETTINGS["processor"]} for image in images]
        if not inputs:
            return []
        outputs = self.engine.generate(inputs, self.sampling, use_tqdm=False)
        rows = []
        for item in outputs:
            output = item.outputs[0]
            raw = output.text
            rows.append({"raw":raw, "text":markdown(raw, filter_imgtags) if task == "document_markdown" else raw,
                         "finish_reason":output.finish_reason, "tokens":len(output.token_ids)})
        return rows


class LazyRecognizer:
    """Native PDF pages can complete without starting a GPU engine."""
    def __init__(self, root):
        self.root = root
        self.model = None

    @property
    def startup_seconds(self):
        return self.model.startup_seconds if self.model else 0.0

    def generate(self, images, task, filter_imgtags=True):
        if self.model is None:
            self.model = Recognizer(self.root)
        return self.model.generate(images, task, filter_imgtags=filter_imgtags)
