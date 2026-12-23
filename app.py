"""Face verification service. Answers exactly one question for the Express backend: "are these two faces the same person?"

  POST /v1/encode   {image}                                   -> {encoding, modelVersion}      (student's registered photo)
  POST /v1/verify   {image, referenceEncoding, threshold}     -> {match, distance, threshold}  (live photo, 1:1)
  GET  /health

It stores nothing, never sees who the student is, and cannot search a list of people (1:N): one reference per call.
Only Express may call it: every /v1 request needs the shared X-Service-Key, and it listens on 127.0.0.1 by default.
Run:  python app.py"""
from __future__ import annotations
import hmac
import logging
import os
import time

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import engine

load_dotenv()
log = logging.getLogger("face-service")
DEV_KEY = "dev-only-face-key"
HOST = os.environ.get("FACE_SERVICE_HOST", "127.0.0.1")
PORT = int(os.environ.get("FACE_SERVICE_PORT", "8001"))
API_KEY = os.environ.get("FACE_SERVICE_API_KEY") or DEV_KEY
DETECTOR = os.environ.get("FACE_DETECTOR", "hog")
MIN_WIDTH = int(os.environ.get("FACE_MIN_WIDTH", "80"))

if API_KEY == DEV_KEY and HOST not in ("127.0.0.1", "localhost", "::1"):
    raise SystemExit("Set FACE_SERVICE_API_KEY to a long random value before listening on a network address.")
if DETECTOR not in ("hog", "cnn"):
    raise SystemExit("FACE_DETECTOR must be hog or cnn")

app = FastAPI(title="Face verification (internal)", docs_url=None, redoc_url=None, openapi_url=None)


def only_express(x_service_key: str = Header(default="")) -> None:
    if not hmac.compare_digest(x_service_key.encode(), API_KEY.encode()):
        raise HTTPException(401, "invalid service key")


class EncodeIn(BaseModel):
    image: str = Field(min_length=1, description="base64 JPEG/PNG")


class VerifyIn(EncodeIn):
    referenceEncoding: list[float] = Field(min_length=128, max_length=128)
    threshold: float = Field(gt=0, lt=1)


@app.exception_handler(engine.FaceError)
def face_error(_: Request, e: engine.FaceError) -> JSONResponse:
    return JSONResponse({"error": {"code": e.code, "message": e.message}}, status_code=422)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "modelVersion": engine.MODEL_VERSION}


# Plain `def`: FastAPI runs these in a worker thread, so /health still answers during a comparison.
@app.post("/v1/encode", dependencies=[Depends(only_express)])
def encode(body: EncodeIn) -> dict:
    r = engine.encode(body.image, detector=DETECTOR, min_width=MIN_WIDTH, jitters=5)   # reference: slower, steadier
    return {**r, "modelVersion": engine.MODEL_VERSION}


@app.post("/v1/verify", dependencies=[Depends(only_express)])
def verify(body: VerifyIn) -> dict:
    t = time.perf_counter()
    live = engine.encode(body.image, detector=DETECTOR, min_width=MIN_WIDTH)
    d = engine.distance(body.referenceEncoding, live["encoding"])
    match = d <= body.threshold
    log.info("verify match=%s distance=%.3f ms=%d", match, d, (time.perf_counter() - t) * 1000)   # never images or encodings
    return {"match": match, "distance": round(d, 4), "threshold": body.threshold, "modelVersion": engine.MODEL_VERSION}


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=HOST, port=PORT)
