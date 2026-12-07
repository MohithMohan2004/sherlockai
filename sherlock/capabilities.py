"""Detect which optional analysis capabilities are available on this machine.
The report states which were missing so readers know what was NOT checked."""
from __future__ import annotations

import importlib.util
import shutil

from sherlock.config import get_settings
from sherlock.llm import get_llm


def detect() -> dict:
    llm = get_llm()
    return {
        "llm": llm.name if llm else None,
        "llm_model": getattr(llm, "model", None),
        "ffmpeg": bool(shutil.which("ffmpeg")) and bool(shutil.which("ffprobe")),
        "ocr_tesseract": bool(shutil.which("tesseract")) and importlib.util.find_spec("pytesseract") is not None,
        "ocr_rapidocr": importlib.util.find_spec("rapidocr_onnxruntime") is not None,
        "ocr_llm": bool(llm and llm.supports_vision),
        "asr_whisper": importlib.util.find_spec("faster_whisper") is not None,
        "vision_llm": (getattr(llm, "vision_model", None) or llm.name) if llm and llm.supports_vision else None,
        "malware_scan": bool(get_settings().clamav_host),
        "external_llm_host": getattr(llm, "host", None) or ("api.anthropic.com" if llm and llm.name == "claude" else None),
        "embeddings": _embedder_name(),
    }


def local_ocr(caps: dict) -> bool:
    """A local OCR engine (boxes, nothing leaves the machine) is available."""
    return bool(caps.get("ocr_tesseract") or caps.get("ocr_rapidocr"))


def _embedder_name() -> str:
    from sherlock.search import get_embedder
    return get_embedder().name
