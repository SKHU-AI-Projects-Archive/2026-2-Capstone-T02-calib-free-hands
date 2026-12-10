"""What client and server agree on. Plain HTTP and JSON; the video and the results are raw bytes.

  GET    /v1/health                  -> {"ok", "protocol", "name", "device", "gpu", "busy", "queued", "tasks"}
  HEAD   /v1/videos/<sha256>         -> 200 when the server has the video already, else 404
  PUT    /v1/videos/<sha256>         body: the video's bytes, header X-CFH-Filename -> {"ok", "size"}
  POST   /v1/jobs                    body: JSON (see below)  -> {"job": id}
  GET    /v1/jobs/<id>               -> the job (state, progress, result or error, files)
  GET    /v1/jobs/<id>/files/<name>  -> a result file's bytes
  POST   /v1/jobs/<id>/cancel        -> the job
  DELETE /v1/jobs/<id>               -> {"ok"}   (the server forgets the job and its files)

Jobs:
  {"kind": "focal",   "video": sha256, "task": "hand" | "checkerboard" | "anycalib" | "geocalib"}
       result: {"focal_px": float}
  {"kind": "process", "video": sha256, "configurations": [{id, name, calibration_model_id,
       reconstruction_model_id, reference_focal_px}], "options": {preset_id, sampling_mode, sample_count,
       aggregation, preserve_audio}, "source_label": "path of the video on the client"}
       result: files: [{"configuration_id", "name", "size"}]

A job's state is one of ``queued``, ``running``, ``done``, ``failed``, ``cancelled``. The server runs one job at a
time (one GPU); the others wait in the order they came. Every request carries the token in ``X-CFH-Token`` when the
server was started with one.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

PROTOCOL = 1
DEFAULT_PORT = 8765
TOKEN_HEADER = "X-CFH-Token"
FILENAME_HEADER = "X-CFH-Filename"
FOCAL_TASKS = ("hand", "checkerboard", "anycalib", "geocalib")
STATES_DONE = ("done", "failed", "cancelled")
CHUNK = 1 << 20  # 1 MiB: what is read and sent at a time


def sha256_file(path: Path, progress=None) -> str:
    """SHA-256 of a file, read in chunks (``progress(bytes_done, total)`` is called after each)."""
    digest, done = hashlib.sha256(), 0
    total = Path(path).stat().st_size
    with open(path, "rb") as handle:
        while True:
            block = handle.read(CHUNK)
            if not block:
                break
            digest.update(block)
            done += len(block)
            if progress is not None:
                progress(done, total)
    return digest.hexdigest()


def is_sha256(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{64}", value or ""))


def safe_filename(name: str, fallback: str = "video.mp4") -> str:
    """A name that is safe as a file name on the server: no folders, no odd characters, never empty."""
    base = Path(str(name).replace("\\", "/")).name
    cleaned = re.sub(r"[^\w.\- ]+", "_", base).strip(" .")  # letters of any language stay (Korean names)
    return cleaned or fallback
