"""GLM-OCR for headers, body text and tables, shared by the whole pipeline. Two ways to run it:

    server      (the default) a vLLM server serving GLM-OCR (start it with src/utils/start_glm_ocr_vllm.sh), at
                http://localhost:8100/v1 unless given another url. It reads many crops at once (ocr_many), several
                times faster than in-process: 0.34s against 2.5s per table crop on the 1912 test pages
    in-process  the model loaded here with transformers, one crop at a time: with base_url None, or automatically
                when the server can't be reached (with a warning), so a run never fails on it

Which checkpoint the server serves is decided where it starts (src/utils/start_glm_ocr_vllm.sh, by default the same
Hugging Face model); model_id is the checkpoint for in-process use, by default the fine-tuned model on the Hugging Face
Hub (DEFAULT_MODEL_ID in src/belhisapp/glm_checkpoint.py), downloaded into the Hugging Face cache on first use.
"""

import base64
import html
import io
import logging
import re
from concurrent.futures import ThreadPoolExecutor

import requests
import torch
from PIL import Image

from src.belhisapp.glm_checkpoint import BASE_MODEL_ID, DEFAULT_MODEL_ID

MODEL_ID = BASE_MODEL_ID  # the base model, for comparisons; the pipeline reads with DEFAULT_MODEL_ID
DEFAULT_MAX_NEW_TOKENS = 2048
DEFAULT_SERVER_URL = "http://localhost:8100/v1"
SERVER_CONCURRENCY = 32  # crops in flight at once against the server

logger = logging.getLogger(__name__)


class GLMOCREngine:
    """Loads GLM-OCR once (or connects to its server once) and shares it across header detection, line OCR and table
    transcription. Nothing is loaded or checked until the first ocr() call, so a run that never transcribes needs
    neither the model nor the server."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, base_url: str | None = None):
        self.model_id = model_id
        self.base_url = base_url.rstrip("/") if base_url else None
        self.processor = None
        self.model = None
        self.client = None
        self.served_model = None

    # -- setup --

    def _ready(self) -> None:
        if self.client is not None or self.model is not None:
            return
        if self.base_url and self._connect():
            return
        self._load()

    def _connect(self) -> bool:
        """ Uses the GLM-OCR server at base_url when it answers, else False (then the model is loaded in-process). """

        from openai import OpenAI

        try:
            models = requests.get(f"{self.base_url}/models", timeout=5).json()["data"]
        except (requests.RequestException, ValueError, KeyError) as e:
            logger.warning(f"GLM-OCR server not reachable at {self.base_url} ({type(e).__name__}), loading GLM-OCR "
                           f"in-process instead ({self.model_id}), which is several times slower. Start the server "
                           f"with src/utils/start_glm_ocr_vllm.sh, or pass --glm-local to use the in-process model on purpose.")
            return False
        self.served_model = models[0]["id"]
        self.client = OpenAI(base_url=self.base_url, api_key="EMPTY", max_retries=2, timeout=600)
        logger.info(f"GLM-OCR: server at {self.base_url} (model {self.served_model}), up to {SERVER_CONCURRENCY} crops at once")
        return True

    def _load(self) -> None:
        from transformers import AutoProcessor, GlmOcrForConditionalGeneration

        logger.info(f"GLM-OCR: in-process ({self.model_id}), one crop at a time")
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = (
            GlmOcrForConditionalGeneration.from_pretrained(
                self.model_id,
                dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            )
            .eval()
            .cuda()
        )

    @property
    def uses_server(self) -> bool:
        self._ready()
        return self.client is not None

    # -- reading --

    def ocr(self, image: Image.Image, prompt: str, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, raw: bool = False) -> str:
        """Transcribe an image crop. GLM-OCR emits <table><tr><td> markup even for
        plain prose, so strip_html is always applied here rather than left to callers,
        unless RAW: then the markup is kept (the "Table Recognition:" read, whose cells
        are the point), only an empty <think></think> in front is dropped."""
        self._ready()
        answer = self._ocr_server(image, prompt, max_new_tokens) if self.client is not None else self._ocr_local(image, prompt, max_new_tokens)
        return re.sub(r"<think>.*?</think>", "", answer, flags=re.S).strip() if raw else self._strip_html(answer)

    def ocr_many(self, images: list[Image.Image], prompt: str, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                 raw: bool = False) -> list[str]:
        """ ocr() of every image, in the same order: all at once against the server (up to SERVER_CONCURRENCY in
            flight), one after the other in-process. """
        self._ready()
        if self.client is None or len(images) < 2:
            return [self.ocr(image, prompt, max_new_tokens, raw) for image in images]
        with ThreadPoolExecutor(min(SERVER_CONCURRENCY, len(images))) as pool:
            return list(pool.map(lambda image: self.ocr(image, prompt, max_new_tokens, raw), images))

    def _ocr_server(self, image: Image.Image, prompt: str, max_new_tokens: int) -> str:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        response = self.client.chat.completions.create(
            model=self.served_model, temperature=0.0, max_tokens=max_new_tokens,
            messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                   {"type": "text", "text": prompt}]}],
        )
        return (response.choices[0].message.content or "").strip()

    def _ocr_local(self, image: Image.Image, prompt: str, max_new_tokens: int) -> str:
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)

        new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
        return self.processor.decode(new_tokens, skip_special_tokens=True).strip()

    @staticmethod
    def _strip_html(text: str) -> str:
        text = re.sub(r"</tr>", "\n", text)
        text = re.sub(r"</td>", "  ", text)
        text = re.sub(r"<[^>]+>", "", text)
        return html.unescape(text).strip()
