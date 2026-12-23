"""The website: python app.py, then open http://127.0.0.1:7860"""

from __future__ import annotations

import argparse
import io
import json
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from vqa import VQA, ImageError, load_image
from vqa.engine import GRID, Heatmap
from vqa.images import MAX_BYTES, read_image
from vqa.report import explore

ROOT = Path(__file__).parent
MAX_PHOTOS = 64
PHOTO_LIFETIME = 60 * 60
MAX_JOBS = 8  # running or waiting; past this, visitors are told to try again

HEADERS = {
    # Everything the page needs comes from this server, so nothing else may load.
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
        "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'self' https://huggingface.co"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class OneAtATime:
    """Lets several visitors share one model. Requests take turns between model calls."""

    def __init__(self, backend):
        self._backend = backend
        self._lock = threading.Lock()

    def __getattr__(self, name: str):
        method = getattr(self._backend, name)
        if name not in ("encode", "propose", "score"):
            return method

        def locked(*args, **kwargs):
            with self._lock:
                return method(*args, **kwargs)

        return locked


class Photos:
    """Uploaded photos, in memory only. The oldest go first, and all go after an hour."""

    def __init__(self):
        self._items: OrderedDict[str, tuple[float, Image.Image]] = OrderedDict()
        self._lock = threading.Lock()

    def add(self, image: Image.Image) -> str:
        key = secrets.token_urlsafe(16)
        with self._lock:
            self._expire()
            self._items[key] = (time.monotonic(), image)
            while len(self._items) > MAX_PHOTOS:
                self._items.popitem(last=False)
        return key

    def get(self, key: str) -> Image.Image:
        with self._lock:
            self._expire()
            if key not in self._items:
                raise HTTPException(404, "This photo is no longer on the server.")
            return self._items[key][1]

    def _expire(self) -> None:
        oldest = time.monotonic() - PHOTO_LIFETIME
        while self._items and next(iter(self._items.values()))[0] < oldest:
            self._items.popitem(last=False)


@dataclass
class State:
    """The model loads in the background so that the page can open straight away."""

    vqa: VQA | None = None
    error: str | None = None
    tuned: bool = False
    photos: Photos = field(default_factory=Photos)
    jobs: threading.BoundedSemaphore = field(
        default_factory=lambda: threading.BoundedSemaphore(MAX_JOBS)
    )

    def load(self, loader: Callable[[], VQA]) -> None:
        try:
            vqa = loader()
            self.tuned = bool(getattr(vqa.backend, "adapter", None))
            vqa.backend = OneAtATime(vqa.backend)
            self.vqa = vqa
        except Exception as exc:  # shown on the page, where the visitor is waiting
            self.error = f"{type(exc).__name__}: {exc}"
            raise


class Question(BaseModel):
    photo: str = Field(max_length=64)
    question: str = Field(min_length=1, max_length=200)


class PhotoOnly(BaseModel):
    photo: str = Field(max_length=64)


class Link(BaseModel):
    url: str = Field(min_length=1, max_length=2000)


def create_app(loader: Callable[[], VQA]) -> FastAPI:
    app = FastAPI(title="Eyewitness", docs_url=None, redoc_url=None)
    state = State()
    app.state.eyewitness = state
    threading.Thread(target=state.load, args=(loader,), daemon=True).start()

    @app.middleware("http")
    async def add_headers(request: Request, call_next):
        response = await call_next(request)
        for name, value in HEADERS.items():
            response.headers.setdefault(name, value)
        if not request.url.path.startswith(("/api/", "/fonts/")):
            response.headers["Cache-Control"] = "no-cache"  # pick up a new version at once
        return response

    def stream(work: Callable[[VQA], Iterator[dict]]) -> StreamingResponse:
        """Send one JSON object per line, as soon as each is ready."""
        if state.vqa is None:
            raise HTTPException(503, state.error or "The model is still loading.")
        if not state.jobs.acquire(blocking=False):
            raise HTTPException(503, "Too many people are asking right now. Try again shortly.")
        vqa = state.vqa
        # The slot is freed once, whether the work finishes, fails, or the visitor leaves.
        release = OnlyOnce(state.jobs.release)

        def lines():
            try:
                for event in work(vqa):
                    yield json.dumps(event) + "\n"
            except ValueError as exc:
                yield json.dumps({"type": "error", "message": str(exc)}) + "\n"
            except Exception:
                yield json.dumps({"type": "error", "message": "The model failed."}) + "\n"
                raise
            finally:
                release()

        return Released(lines(), release)

    @app.get("/api/status")
    def status() -> dict:
        ready = state.vqa is not None
        return {
            "ready": ready,
            "error": state.error,
            "tuned": state.tuned,
            "device": state.vqa.backend.device if ready else None,
            "grid": GRID,
        }

    def saved(image: Image.Image) -> dict:
        return {"photo": state.photos.add(image), "width": image.width, "height": image.height}

    @app.post("/api/photos")
    async def upload(request: Request) -> dict:
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_BYTES:
                raise HTTPException(413, f"The photo is larger than {MAX_BYTES // 2**20} MB.")
        try:
            return saved(await run_in_threadpool(read_image, bytes(data)))
        except ImageError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/photos/from-url")
    def from_url(link: Link) -> dict:
        if not link.url.strip().lower().startswith(("http://", "https://")):
            raise HTTPException(400, "The link has to start with http:// or https://.")
        try:
            return saved(load_image(link.url, allow_private=False))
        except ImageError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/photos/{key}")
    def photo(key: str) -> Response:
        buffer = io.BytesIO()
        state.photos.get(key).save(buffer, "JPEG", quality=92)
        return Response(
            buffer.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "private"}
        )

    @app.post("/api/ask")
    def ask(body: Question) -> StreamingResponse:
        image = state.photos.get(body.photo)

        def work(vqa: VQA):
            # The answer is ready in about a third of the time that the check needs.
            answer = vqa.ask(image, body.question)
            yield {"type": "answer", **answer.to_dict()}
            yield {"type": "check", **vqa.check(image, body.question, answer=answer).to_dict()}

        return stream(work)

    @app.post("/api/evidence")
    def evidence(body: Question) -> StreamingResponse:
        image = state.photos.get(body.photo)

        def work(vqa: VQA):
            answer = vqa.ask(image, body.question)
            drops: list[float] = []
            for step in vqa.scan(image, answer, batch_size=7):
                drops += step
                yield {"type": "step", "drops": step}
            heat = Heatmap(answer, np.array(drops).reshape(GRID, GRID), image)
            row, col = divmod(int(heat.focus.argmax()), GRID)
            yield {
                "type": "done",
                "answer": answer.text,
                "localized": heat.localized,
                "max_drop": heat.max_drop,
                "focus": heat.focus.round(3).flatten().tolist(),
                "peak": [(col + 0.5) / GRID, (row + 0.5) / GRID],
            }

        return stream(work)

    @app.post("/api/examine")
    def examine(body: PhotoOnly) -> StreamingResponse:
        image = state.photos.get(body.photo)

        def work(vqa: VQA):
            for finding in explore(vqa, image):
                yield {
                    "type": "finding",
                    "topic": finding.topic,
                    "answer": finding.check.answer.to_dict(),
                    "check": finding.check.to_dict(),
                }

        return stream(work)

    @app.get("/how-it-works")
    def how_it_works() -> RedirectResponse:
        return RedirectResponse("/#verdicts")  # this used to be a page of its own

    app.mount("/samples", StaticFiles(directory=ROOT / "sample_images"))
    app.mount("/", StaticFiles(directory=ROOT / "web", html=True))
    return app


class OnlyOnce:
    def __init__(self, action: Callable[[], None]):
        self._action, self._lock, self._done = action, threading.Lock(), False

    def __call__(self) -> None:
        with self._lock:
            if self._done:
                return
            self._done = True
        self._action()


class Released(StreamingResponse):
    """Frees the visitor's slot even if they leave before the first line is sent."""

    def __init__(self, content: Iterator[str], release: OnlyOnce):
        super().__init__(content, media_type="application/x-ndjson")
        self.headers["Cache-Control"] = "no-store"
        self.headers["X-Accel-Buffering"] = "no"  # stops nginx from holding lines back
        self._release = release

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._release()


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the website.")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 allows other computers")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model", help="Hugging Face name or folder of a BLIP VQA model")
    parser.add_argument("--original", action="store_true", help="skip the fine-tuned adapter")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    args = parser.parse_args()
    adapter = None if args.original else "auto"
    app = create_app(lambda: VQA.load(args.model, args.device, adapter))
    print(f"Open http://127.0.0.1:{args.port} (the model loads in the background)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
