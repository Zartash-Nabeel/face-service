# Face verification service (Python)

Answers one question for the Express backend: are these two faces the same person (1:1)? It stores nothing and receives no names or ids.

    desktop app  --photo + attemptId-->  Express  --photo + reference encoding-->  this service

## Run
    python -m venv .venv
    .venv\Scripts\activate            (Linux/macOS: source .venv/bin/activate)
    pip install -r requirements.txt    (compiles dlib: needs CMake and a C++ compiler, takes several minutes)
    copy .env.example .env             (cp on Linux/macOS)
    python app.py                      (http://127.0.0.1:8001)

`FACE_SERVICE_API_KEY` must be the same here and in the backend's `.env`.

## Tests
    pip install -r requirements-dev.txt
    pytest

The matching tests need photos in `tests/photos`; see the top of `tests/test_service.py`.
