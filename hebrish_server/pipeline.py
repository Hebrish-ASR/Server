"""A whole file through the engine exactly the way the desktop app's Transcription tab does it.

Not a copy: this calls the app's own code, the `hebrish` package from Hebrish-ASR/Hebrish-App
`desktop/`, pinned to one commit in pyproject.toml. Bumping that pin is the only step needed to pick
up the app's newer runtime fixes. What runs, per file (hebrish.tm.run):

- voice detection (Silero VAD, the app's bundled model and default Noise filter 60): a file with no
  speech gives no text, and silences over 1.5 s are shortened to 0.8 s (engine.shorten_silences);
- loudness normalisation, and stretching 0.12-0.6 s pauses to 0.6 s (Parakeet only);
- cutting at pauses into pieces of about 60-75 s (engine.split_points / live_cut, FILE_PIECE_S = 60
  since Hebrish-App 522511f: 10 s pieces put a full stop at every piece end), never at a fixed length, each decoded with a 1 s tail pad;
- an empty piece that has speech is decoded again in halves (engine._decode_retry);
- `<unk>` dropped, then the disfluency chop (fillers, repeats, phantom phrases: hebrish.disfluency)
  and the personal dictionary (hebrish.dictionary, file HEBRISH_DICTIONARY) on every piece;
- Time-based paragraphs (hebrish.paragraphs.Pieces).

The server's own engines (sherpa-onnx, NeMo) only decode each prepared piece (AppEngine below).
Up to 2026-11-29 this file and segment.py held hand copies of the app's code from commit ca269f5
(2026-10-30), without voice detection, the empty-piece retry, the disfluency chop or the dictionary.
"""

import time
from pathlib import Path

import numpy as np
from hebrish import dictionary, paragraphs, tm, vad
from hebrish import engine as app

from . import config

SAMPLE_RATE = 16000
NONE, TIME = paragraphs.NONE, paragraphs.TIME
MODES = (NONE, TIME)            # the Paragraph model mode is not on the server


class AppEngine(app.Engine):
    """The app's Engine (preparation, voice detection, pause cuts, retry) around a server engine,
    whose decode(padded piece) -> text replaces the app's sherpa-onnx call."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self._rec = inner                       # anything but None means "loaded" to app.Engine
        self.streaming = bool(getattr(inner, "streaming", False))
        self.threads = config.THREADS

    def _decode_piece(self, x: np.ndarray):
        text = app.drop_unk(self.inner.decode(x)).strip()
        return text, len(text.split())


def setup():
    """Voice detection and the personal dictionary, as configured (call once at start)."""
    if config.VAD and config.VAD_SILERO:
        path = vad.installed()
        if path is not None:
            app.silero = vad.Silero(path)
            app.silero.set_level(config.VAD_FILTER)
    if config.DICTIONARY:
        dictionary.PATH = Path(config.DICTIONARY)


def info() -> dict:
    """What the pipeline applies, for /api/health."""
    import hebrish
    return {"hebrish_app": hebrish.__version__, "vad": config.VAD,
            "vad_model": "silero" if app.silero is not None else ("energy" if config.VAD else None),
            "vad_filter": config.VAD_FILTER if app.silero is not None else None,
            "dictionary_words": len(dictionary.load()), "chop": True}


def _wrapped(engine) -> AppEngine:
    w = getattr(engine, "_app_engine", None)
    if w is None:
        w = engine._app_engine = AppEngine(engine)
    return w


def transcribe(engine, samples: np.ndarray, paragraphs_mode: str = NONE, on_progress=None) -> dict:
    """on_progress(fraction_done, text_so_far); text_so_far is "" until the end (tm.run keeps
    the pieces to itself)."""
    audio_s = len(samples) / SAMPLE_RATE
    t0 = time.monotonic()
    pieces, _body, _err, _tidied = tm.run(_wrapped(engine), samples, paragraphs_mode, vad=config.VAD,
                                          on_progress=(lambda f: on_progress(f, "")) if on_progress else None)
    spent = time.monotonic() - t0
    text = pieces.text(paragraphs_mode) if pieces.items else ""
    return {"text": text, "pieces": len(pieces.items), "audio_s": round(audio_s, 2),
            "decode_s": round(spent, 2), "realtime_x": round(audio_s / spent, 1) if spent else None}
