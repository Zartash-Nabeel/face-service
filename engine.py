"""1:1 face matching with the face_recognition library. No HTTP, no storage, no student names or ids."""
from __future__ import annotations
import base64
import binascii
import io
import threading

import face_recognition
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_VERSION = "face_recognition-dlib-resnet-v1"
MAX_BYTES = 4 * 1024 * 1024
MAX_PIXELS = 25_000_000
WORK_SIZE = 1000              # longest side used for detection

Image.MAX_IMAGE_PIXELS = MAX_PIXELS
_lock = threading.Lock()      # the dlib models are process-wide objects and must not be used by two threads at once


class FaceError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def decode_image(b64: str) -> np.ndarray:
    if len(b64) > MAX_BYTES * 4 // 3 + 4:
        raise FaceError("IMAGE_TOO_LARGE", "The image is too large")
    try:
        data = base64.b64decode(b64, validate=True)
        img = Image.open(io.BytesIO(data), formats=("JPEG", "PNG"))
        if img.width * img.height > MAX_PIXELS:
            raise FaceError("IMAGE_TOO_LARGE", "The image is too large")
        img = ImageOps.exif_transpose(img).convert("RGB")        # phone photos store rotation in EXIF
    except (binascii.Error, ValueError, UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise FaceError("INVALID_IMAGE", "The image could not be read (JPEG or PNG expected)") from None
    img.thumbnail((WORK_SIZE, WORK_SIZE))
    return np.asarray(img)


def encode(b64: str, *, detector: str = "hog", min_width: int = 80, jitters: int = 1) -> dict:
    """Exactly one, large enough face -> its 128-number encoding."""
    img = decode_image(b64)
    with _lock:
        boxes = face_recognition.face_locations(img, model=detector)
        if not boxes:
            raise FaceError("NO_FACE", "No face was found. Face the camera in good light")
        if len(boxes) > 1:
            raise FaceError("MULTIPLE_FACES", "More than one face is visible. Only you may be in the picture")
        top, right, bottom, left = boxes[0]
        if right - left < min_width:
            raise FaceError("FACE_TOO_SMALL", "Move closer to the camera")
        encs = face_recognition.face_encodings(img, known_face_locations=boxes, num_jitters=jitters, model="large")
    if not encs:
        raise FaceError("NO_FACE", "No face was found. Face the camera in good light")
    return {"encoding": [float(x) for x in encs[0]], "faceWidth": int(right - left)}


def distance(reference: list[float], live: list[float]) -> float:
    return float(face_recognition.face_distance([np.asarray(reference)], np.asarray(live))[0])
