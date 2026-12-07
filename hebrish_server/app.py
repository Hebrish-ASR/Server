"""HTTP API and the web UI. No authentication unless HEBRISH_API_KEY is set (then a bearer token on every
route but GET /api/health); without it, bind to localhost, a LAN or a tailnet only."""

import hmac
import logging
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import cleanup, config, engines, models, pipeline
from .jobs import Jobs

log = logging.getLogger("hebrish_server")
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Hebrish Server", version="0.1.0",
              description="Hebrish model transcription (Sabich by default), paragraphs and clean-up on your own hardware.")
state: dict = {"engine": None, "jobs": None, "error": None,
              "update": {"every_h": config.UPDATE_HOURS if config.ENGINE == "sherpa" else 0, "checked": None,
                         "latest": None, "updated": None, "error": None}}


@app.middleware("http")
async def _bearer(request: Request, call_next):
    if config.API_KEY and not (request.method == "GET" and request.url.path == "/api/health"):
        got = request.headers.get("authorization", "")
        if not hmac.compare_digest(got.encode(), f"Bearer {config.API_KEY}".encode()):
            return JSONResponse({"error": "missing or wrong bearer token"}, status_code=401)
    return await call_next(request)


def _load():
    try:
        pipeline.setup()
        e = engines.load()
        state["engine"], state["jobs"] = e, Jobs(e)
        log.info("engine ready: %s", e.info)
    except Exception as e:
        log.exception("engine failed to load")
        state["error"] = f"{type(e).__name__}: {e}"


def _check_update():
    """One update check (sherpa engine): a new manifest revision is downloaded while jobs keep
    running, then swapped in between jobs, and the older version folders are deleted."""
    u, e = state["update"], state["engine"]
    m = models.sherpa_manifest()
    u["checked"], u["latest"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), m["version"]
    if (m.get("revision"), m["version"]) == (e.info.get("revision"), e.info["model"]):
        return
    old = e.info["model"]
    log.info("model update: %s -> %s (%s); downloading", old, m["version"], m.get("revision"))
    folder, m = models.sherpa(m)
    state["jobs"].between_jobs(lambda: e.reload(folder, m)).wait()
    if e.info.get("revision") != m.get("revision"):
        raise RuntimeError(f"{m['version']} did not load; still on {e.info['model']}")
    u["updated"] = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "from": old, "to": m["version"]}
    log.info("model update: now on %s; removed %s", m["version"], models.prune_sherpa(folder) or "nothing")


def _updater():
    while True:
        time.sleep(config.UPDATE_HOURS * 3600)
        if state["engine"] is None:
            continue
        try:
            _check_update()
            state["update"]["error"] = None
        except Exception as e:
            log.exception("model update check failed")
            state["update"]["error"] = f"{type(e).__name__}: {e}"


@app.on_event("startup")
def _startup():
    threading.Thread(target=_load, daemon=True).start()     # the UI is up while the model loads
    if config.ENGINE == "sherpa" and config.UPDATE_HOURS > 0:
        threading.Thread(target=_updater, daemon=True, name="updater").start()


def _jobs() -> Jobs:
    if state["jobs"] is None:
        raise HTTPException(503, state["error"] or "model is still loading")
    return state["jobs"]


@app.get("/api/health")
def health():
    e = state["engine"]
    return {"ready": e is not None, "error": state["error"], "engine": e.info if e else {"engine": config.ENGINE},
            "pipeline": pipeline.info(), "update": state["update"],
            "cleanup": {"url": config.CLEANUP_URL, "model": config.CLEANUP_MODEL,
                        "available": cleanup.OllamaClient().available()}}


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...), paragraphs: str = Form("none"), cleanup_: bool = Form(False, alias="cleanup")):
    try:
        return _jobs().submit(await file.read(), file.filename or "audio", paragraphs, cleanup_)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/jobs")
def list_jobs():
    return _jobs().list()


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    j = _jobs().get(jid)
    if j is None:
        raise HTTPException(404, "no such job (jobs are kept in memory and lost on restart)")
    return j


class CleanupIn(BaseModel):
    text: str


@app.post("/api/cleanup")
def cleanup_text(body: CleanupIn):
    r = cleanup.clean(body.text, cleanup.OllamaClient())
    return {"text": r.text, "chunks": r.chunks, "kept_raw": r.kept_raw, "error": r.error}


@app.post("/v1/audio/transcriptions")
async def openai_transcriptions(file: UploadFile = File(...), model: str = Form("sabich"),
                                response_format: str = Form("json"), paragraphs: str = Form("none"),
                                cleanup_: bool = Form(False, alias="cleanup")):
    """OpenAI-compatible: `model` is accepted and ignored (the server runs one model)."""
    jobs = _jobs()
    j = jobs.submit(await file.read(), file.filename or "audio", paragraphs, cleanup_)
    j = jobs.wait(j["id"])
    if j["status"] == "error":
        raise HTTPException(422, j["error"])
    if response_format == "text":
        return PlainTextResponse(j["text"])
    if response_format == "verbose_json":
        return {"text": j["text"], "duration": j.get("audio_s"), "model": j["model"], "language": "en"}
    return {"text": j["text"]}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
