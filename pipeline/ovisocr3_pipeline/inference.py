"""Use ATH-MaaS's pinned OvisOCR3 model-card settings for independent image requests."""
import json
import os
import sysconfig
from pathlib import Path
import time

from .postprocess import markdown

SETTINGS = json.loads(Path(__file__).with_name("card-settings.json").read_bytes())
TASKS = ("document_markdown", "chart_parsing", "figure_captioning", "formula_recognition", "plain_ocr",
         "document_structured", "document_layout")


def activate_local_toolchain():
    """Expose the CUDA compiler, link library and Ninja from this interpreter."""
    import hashlib

    scripts = Path(sysconfig.get_path("scripts"))
    bundled = Path(sysconfig.get_path("purelib")) / "nvidia" / "cu13"
    tool_paths = [str(scripts)]
    if (bundled / "bin" / "nvcc").is_file():
        cuda = Path(os.environ.setdefault("CUDA_HOME", str(bundled))).resolve()
        tool_paths.append(str(cuda / "bin"))
        lib = cuda / "lib"
        runtime = lib / "libcudart.so.13"
        if runtime.is_file() and not (lib / "libcudart.so").exists():
            # NVIDIA's wheel contains the versioned runtime. An ordinary -lcudart
            # link (used by FlashInfer) also needs the development filename.
            cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
            key = hashlib.sha256(os.fsencode(cuda)).hexdigest()[:16]
            linker = cache / "ovisocr3" / "toolchains" / key
            linker.mkdir(parents=True, exist_ok=True)
            link = linker / "libcudart.so"
            try:
                link.symlink_to(runtime)
            except FileExistsError:
                if not link.is_symlink() or link.resolve() != runtime:
                    raise RuntimeError(f"Unexpected CUDA link at {link}")
            prepend_env("LIBRARY_PATH", [str(linker), str(lib)])
        if lib.is_dir():
            prepend_env("LD_LIBRARY_PATH", [str(lib)])
    prepend_env("PATH", tool_paths)


def prepend_env(name, paths):
    existing = os.environ.get(name, "").split(os.pathsep)
    os.environ[name] = os.pathsep.join(dict.fromkeys(p for p in [*paths, *existing] if p))


class Recognizer:
    def __init__(self, model_dir):
        activate_local_toolchain()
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
