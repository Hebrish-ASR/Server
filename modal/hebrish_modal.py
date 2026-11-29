"""Hebrish Server on Modal: the same FastAPI app (web UI + OpenAI-compatible API), CPU only,
scale-to-zero, with a CPU memory snapshot so a cold start restores the loaded model.

    modal secret create hebrish-server HEBRISH_API_KEY=<a long random string>
    modal deploy modal/hebrish_modal.py           # from the repo root

Then any OpenAI client works against the URL `modal deploy` prints:

    curl -H "Authorization: Bearer $HEBRISH_API_KEY" -F file=@note.ogg \
         <url>/v1/audio/transcriptions

Every request needs `Authorization: Bearer <HEBRISH_API_KEY>` (what OpenAI clients send as their
API key); without the secret the app refuses to start. No `min_containers`: nothing runs while
idle. Settings (environment at deploy time): HEBRISH_MODAL_APP (app name, default
`hebrish-server`), HEBRISH_MODAL_SECRET (secret name, default `hebrish-server`), HEBRISH_MODEL
(a key of `MODELS` in config.py, default `sabich`), HEBRISH_THREADS (default 4 = the CPUs asked for).

The model follows its CDN manifest: the snapshot holds the version that was current when it was
taken, and each container start checks the manifest and reloads if a new version shipped (one slow
start). Redeploy to take a fresh snapshot. Clean-up (Ollama) is not available on Modal.
"""

import os
from pathlib import Path

import modal

APP = os.environ.get("HEBRISH_MODAL_APP", "hebrish-server")
SECRET = os.environ.get("HEBRISH_MODAL_SECRET", "hebrish-server")
THREADS = os.environ.get("HEBRISH_THREADS", "4")
ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libportaudio2")
    .pip_install("fastapi>=0.115", "uvicorn>=0.30", "python-multipart>=0.0.9", "numpy>=1.26",
                 "sherpa-onnx>=1.12",
                 "hebrish @ git+https://github.com/Hebrish-ASR/Hebrish-App@522511f2c0ccb8be2aad555b7650b4d1939b9bcb#subdirectory=desktop")   # keep in step with pyproject.toml
    .env({"HEBRISH_MODELS_DIR": "/models", "HEBRISH_THREADS": THREADS,
          "HEBRISH_MODEL": os.environ.get("HEBRISH_MODEL", "sabich")})
    .add_local_dir(ROOT / "hebrish_server", "/root/hebrish_server")
)
volume = modal.Volume.from_name(f"{APP}-models", create_if_missing=True)
app = modal.App(APP)


@app.cls(image=image, cpu=float(THREADS), memory=4096, secrets=[modal.Secret.from_name(SECRET)],
         volumes={"/models": volume}, scaledown_window=60, max_containers=2, timeout=900,
         enable_memory_snapshot=True)
@modal.concurrent(max_inputs=4)
class Server:
    @modal.enter(snap=True)
    def load(self):
        from hebrish_server import app as web
        web.app.router.on_startup.clear()   # load here, synchronously, so the snapshot holds the model
        web._load()
        volume.commit()
        self.web = web

    @modal.enter(snap=False)
    def refresh(self):
        from hebrish_server import config, models
        e = self.web.state["engine"]
        try:
            current = models._get_json(config.SHERPA_MANIFEST)["version"]
        except Exception as exc:  # CDN down: keep the snapshot's model
            print(f"[hebrish] manifest check failed ({type(exc).__name__})")
            return
        if e is None or e.info.get("model") != current:
            print(f"[hebrish] model {current} (snapshot has {e.info.get('model') if e else None}); reloading")
            self.web._load()

    @modal.asgi_app()
    def web_app(self):
        from fastapi import Request
        from fastapi.responses import JSONResponse
        key = os.environ.get("HEBRISH_API_KEY")
        if not key:
            raise RuntimeError(f"secret {SECRET!r} must set HEBRISH_API_KEY")
        api = self.web.app

        @api.middleware("http")
        async def bearer(request: Request, call_next):
            if request.headers.get("authorization") != f"Bearer {key}":
                return JSONResponse({"error": "missing or wrong bearer token"}, status_code=401)
            return await call_next(request)

        return api
