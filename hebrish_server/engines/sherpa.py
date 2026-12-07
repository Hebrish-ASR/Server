"""sherpa-onnx offline transducer on the int8 build: the apps' engine, so the same text.
CPU by default; HEBRISH_DEVICE=cuda needs a CUDA build of sherpa-onnx (not in the images)."""

import ctypes
import gc
import logging
import threading
import time

import numpy as np

from .. import config, models
SAMPLE_RATE = 16000

log = logging.getLogger(__name__)


def _malloc_trim():
    """Hand freed heap back to the OS (glibc): without it the old model's memory stays in the
    process and a swap adds about 0.5 GB to its resident size (measured 2026-12-07, Sabich int8)."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


class SherpaEngine:
    def __init__(self):
        self.provider = "cuda" if config.DEVICE == "cuda" else "cpu"
        self._lock = threading.Lock()
        self._rec = None
        folder, manifest = models.sherpa()
        self._load(folder, manifest)

    def _load(self, folder, manifest):
        import sherpa_onnx
        t0 = time.monotonic()
        self._rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            model_type="nemo_transducer", encoder=str(folder / "encoder.int8.onnx"),
            decoder=str(folder / "decoder.int8.onnx"), joiner=str(folder / "joiner.int8.onnx"),
            tokens=str(folder / "tokens.txt"), decoding_method="greedy_search",
            num_threads=config.THREADS, sample_rate=SAMPLE_RATE, feature_dim=config.FEATURE_DIM, provider=self.provider)
        self.folder = folder
        self.info = {"engine": "sherpa-onnx", "sherpa_onnx": sherpa_onnx.__version__,
                     "model_id": config.MODEL, "model": manifest["version"], "run": manifest.get("run"),
                     "source": manifest["base_url"], "revision": manifest.get("revision"),
                     "device": self.provider, "threads": config.THREADS}
        self._decode(np.zeros(SAMPLE_RATE, np.float32))          # warm-up
        self.info["load_s"] = round(time.monotonic() - t0, 1)

    def reload(self, folder, manifest):
        """Swap in another version (files already in `folder`). The old recognizer is freed first,
        so memory never holds two models (a 3 GB container cap has no room for that); if the new
        one fails to load, the old version is loaded again and the error raised. Call it between
        jobs (Jobs.between_jobs): a file is never decoded by two versions."""
        with self._lock:
            old_folder, old_info = self.folder, self.info
            self._rec = None
            gc.collect()
            _malloc_trim()
            try:
                self._load(folder, manifest)
            except Exception:
                log.exception("loading %s failed; back to %s", manifest.get("version"), old_info["model"])
                self._load(old_folder, {"version": old_info["model"], "run": old_info["run"],
                                        "base_url": old_info["source"], "revision": old_info["revision"]})
                raise

    def decode(self, x: np.ndarray) -> str:
        with self._lock:
            return self._decode(x)

    def _decode(self, x: np.ndarray) -> str:
        s = self._rec.create_stream()
        s.accept_waveform(SAMPLE_RATE, x)
        self._rec.decode_stream(s)
        return s.result.text
