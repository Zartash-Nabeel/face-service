"""Real library, real service. Put photos of consenting people in tests/photos to run the matching tests:
   a1.jpg, a2.jpg (same person), b1.jpg (someone else), two.jpg (two people)."""
import base64
import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app as service  # noqa: E402

PHOTOS = Path(__file__).parent / "photos"
H = {"X-Service-Key": service.API_KEY}
c = TestClient(service.app)
needs_photos = pytest.mark.skipif(not (PHOTOS / "a1.jpg").exists(), reason="tests/photos is empty")


def b64(name): return base64.b64encode((PHOTOS / name).read_bytes()).decode()


def blank():
    f = io.BytesIO(); Image.new("RGB", (640, 480), "gray").save(f, "JPEG"); return base64.b64encode(f.getvalue()).decode()


def verify(img, ref, thr=0.5): return c.post("/v1/verify", headers=H, json={"image": img, "referenceEncoding": ref, "threshold": thr})


@pytest.mark.parametrize("path,body", [("/v1/encode", {"image": "x"}), ("/v1/verify", {"image": "x", "referenceEncoding": [0.0] * 128, "threshold": .5})])
def test_only_express_may_call(path, body):
    assert c.post(path, json=body).status_code == 401
    assert c.post(path, json=body, headers={"X-Service-Key": "wrong"}).status_code == 401


def test_no_public_docs(): assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404
def test_bad_image(): assert c.post("/v1/encode", headers=H, json={"image": "bm90IGFuIGltYWdl"}).json()["error"]["code"] == "INVALID_IMAGE"
def test_no_face(): assert c.post("/v1/encode", headers=H, json={"image": blank()}).json()["error"]["code"] == "NO_FACE"
def test_one_reference_only(): assert verify(blank(), [0.0] * 256).status_code == 422


@needs_photos
def test_same_person_matches_other_person_does_not():
    ref = c.post("/v1/encode", headers=H, json={"image": b64("a1.jpg")}).json()["encoding"]
    same, other = verify(b64("a2.jpg"), ref).json(), verify(b64("b1.jpg"), ref).json()
    assert same["match"] is True and other["match"] is False
    assert same["distance"] < other["distance"]


@needs_photos
def test_two_people_are_refused():
    r = c.post("/v1/encode", headers=H, json={"image": b64("two.jpg")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "MULTIPLE_FACES"
