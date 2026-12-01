"""The processing server: the GPU computer's side of the remote processing (see ``calibfreehands.remote``).

No window and no Qt: an HTTP server (standard library) that takes a video, runs one job on it - a focal length
estimate (HandCalib, AnyCalib, GeoCalib, checkerboard) or the whole comparison pipeline (focal lengths -> hand
reconstruction -> result files) - and hands the result back. The same estimators and the same pipeline code as the
local program, so a result made here is the one the local program would have made.

One job runs at a time (one GPU); the others wait in the order they came. Videos are kept by their SHA-256, so a
video that was sent once (for the focal length estimates) is not sent again (for the processing).

``JobManager`` takes the two runners as parameters: the real ones are made by ``real_focal_runner`` and
``real_process_runner``; the tests give small fakes and use the real HTTP and the real queue.
"""

from __future__ import annotations

import hmac
import json
import queue
import re
import secrets
import shutil
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

from . import protocol as P

FocalRunner = Callable[[str, Path, Callable[[int, int], None], Callable[[], bool]], float]
# (video, configurations, options, source_label, output_dir, report(current, total, stage), cancelled)
#   -> [(configuration_id, file)]
ProcessRunner = Callable[..., list]


@dataclass
class Job:
    id: str
    kind: str
    params: dict
    state: str = "queued"
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    stage: str = ""
    current: int = 0
    total: int = 1
    result: dict | None = None
    error: dict | None = None
    files: list = field(default_factory=list)       # [{"configuration_id", "name", "size"}]
    cancel_event: threading.Event = field(default_factory=threading.Event)
    directory: Path | None = None
    last_seen: float = field(default_factory=time.time)   # when the client last asked about it (its heartbeat)

    def public(self, position: int = 0) -> dict:
        now = time.time()
        return {
            "job": self.id, "kind": self.kind, "state": self.state, "position": position,
            "progress": {"stage": self.stage, "current": self.current, "total": self.total},
            "elapsed": round((self.finished or now) - self.started, 1) if self.started else 0.0,
            "result": self.result, "error": self.error, "files": self.files,
        }


class ServerError(Exception):
    """A request that cannot be served: ``status`` is the HTTP code, ``kind`` a machine-readable word."""

    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(message)
        self.status, self.kind = status, kind


class JobManager:
    def __init__(self, data_dir: Path, focal_runner: FocalRunner, process_runner: ProcessRunner,
                 device: Callable[[], dict] | None = None, keep_seconds: float = 6 * 3600,
                 keep_video_seconds: float = 24 * 3600, max_upload_bytes: int = 8 << 30,
                 orphan_seconds: float = 120.0) -> None:
        self.data_dir = Path(data_dir)
        self.videos_dir = self.data_dir / "videos"
        self.jobs_dir = self.data_dir / "jobs"
        self.videos_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._focal_runner, self._process_runner = focal_runner, process_runner
        self._device = device or (lambda: {"device": "unknown", "gpu": False})
        self.keep_seconds, self.keep_video_seconds, self.max_upload_bytes = keep_seconds, keep_video_seconds, max_upload_bytes
        # A client that polls a job is its heartbeat. One that has been silent for this long has gone (the program was
        # closed, the network is down): its job is stopped, the GPU is not kept busy for nobody.
        self.orphan_seconds = orphan_seconds
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []          # the ids of the queued jobs, first in line first
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._running: Job | None = None
        self._thread = threading.Thread(target=self._work, name="cfh-worker", daemon=True)

    # ---- life ----------------------------------------------------------------------------------------------------
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            for job in self._jobs.values():
                job.cancel_event.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=10)

    # ---- videos --------------------------------------------------------------------------------------------------
    def video_path(self, sha: str) -> Path | None:
        folder = self.videos_dir / sha
        if folder.is_dir():
            files = sorted(p for p in folder.iterdir() if p.is_file())
            if files:
                return files[0]
        return None

    def store_video(self, sha: str, filename: str, stream, length: int) -> int:
        """Receive ``length`` bytes from ``stream`` as the video ``sha``; the hash must match."""
        import hashlib
        if not P.is_sha256(sha):
            raise ServerError(400, "bad_hash", "The video id is not a SHA-256.")
        if length <= 0:
            raise ServerError(400, "empty", "The video is empty.")
        if length > self.max_upload_bytes:
            raise ServerError(413, "too_large", f"The video is larger than {self.max_upload_bytes >> 20} MiB.")
        temporary = self.videos_dir / f"{sha}.{uuid.uuid4().hex}.part"
        digest, left = hashlib.sha256(), length
        try:
            with open(temporary, "wb") as handle:
                while left > 0:
                    block = stream.read(min(P.CHUNK, left))
                    if not block:
                        raise ServerError(400, "short_body", "The upload ended before all bytes arrived.")
                    handle.write(block)
                    digest.update(block)
                    left -= len(block)
            if digest.hexdigest() != sha:
                raise ServerError(400, "hash_mismatch", "The received video does not match its SHA-256.")
            folder = self.videos_dir / sha
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / P.safe_filename(filename)
            temporary.replace(target)
            for other in folder.iterdir():  # one name per video: a later name replaces the earlier
                if other != target:
                    other.unlink(missing_ok=True)
            return length
        finally:
            temporary.unlink(missing_ok=True)

    # ---- jobs ----------------------------------------------------------------------------------------------------
    def submit(self, body: dict) -> Job:
        kind = body.get("kind")
        sha = str(body.get("video", ""))
        if self.video_path(sha) is None:
            raise ServerError(404, "unknown_video", "The server does not have this video: upload it first.")
        if kind == "focal":
            if body.get("task") not in P.FOCAL_TASKS:
                raise ServerError(400, "bad_task", f"Unknown focal length task: {body.get('task')!r}.")
            params = {"video": sha, "task": body["task"]}
        elif kind == "process":
            configurations = body.get("configurations")
            if not isinstance(configurations, list) or not configurations:
                raise ServerError(400, "bad_request", "At least one configuration is needed.")
            for item in configurations:
                if not isinstance(item, dict) or not {"id", "name", "calibration_model_id",
                                                      "reconstruction_model_id"} <= item.keys():
                    raise ServerError(400, "bad_request", "A configuration is missing fields.")
            params = {"video": sha, "configurations": configurations, "options": dict(body.get("options") or {}),
                      "source_label": str(body.get("source_label") or "")}
        else:
            raise ServerError(400, "bad_kind", f"Unknown job kind: {kind!r}.")
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, params=params)
        job.directory = self.jobs_dir / job.id
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
        self._wake.set()
        return job

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise ServerError(404, "unknown_job", "This job does not exist (any more).")
        job.last_seen = time.time()
        return job

    def _abandoned(self, job: Job) -> bool:
        return time.time() - job.last_seen > self.orphan_seconds

    def public(self, job: Job) -> dict:
        with self._lock:
            position = self._order.index(job.id) + 1 + (1 if self._running else 0) if job.id in self._order else 0
            return job.public(position)

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        with self._lock:
            if job.state == "queued":
                job.state, job.finished = "cancelled", time.time()
                if job.id in self._order:
                    self._order.remove(job.id)
            elif job.state == "running":
                job.cancel_event.set()
        return job

    def delete(self, job_id: str) -> None:
        job = self.get(job_id)
        self.cancel(job_id)
        with self._lock:
            self._jobs.pop(job.id, None)
        if job.directory is not None:
            shutil.rmtree(job.directory, ignore_errors=True)

    def health(self) -> dict:
        with self._lock:
            busy, queued = self._running is not None, len(self._order)
        return {"ok": True, "protocol": P.PROTOCOL, "name": "calibfreehands-server", "busy": busy, "queued": queued,
                "tasks": list(P.FOCAL_TASKS), **self._device()}

    # ---- the worker ----------------------------------------------------------------------------------------------
    def _work(self) -> None:
        while not self._stop.is_set():
            job = None
            with self._lock:
                while self._order:
                    candidate = self._jobs.get(self._order.pop(0))
                    if candidate is not None and candidate.state == "queued":
                        if self._abandoned(candidate):  # nobody asks about it any more: do not even start it
                            candidate.state, candidate.finished = "cancelled", time.time()
                            candidate.error = {"kind": "abandoned", "message": "The client went away."}
                            continue
                        job = candidate
                        break
                if job is not None:
                    job.state, job.started, self._running = "running", time.time(), job
            if job is None:
                self._wake.wait(timeout=30)
                self._wake.clear()
                self._cleanup()
                continue
            try:
                self._run(job)
            finally:
                with self._lock:
                    self._running = None

    def _run(self, job: Job) -> None:
        def report(current: int, total: int, stage: str = "") -> None:
            job.current, job.total = int(current), max(1, int(total))
            if stage:
                job.stage = stage

        def cancelled() -> bool:
            return job.cancel_event.is_set() or self._abandoned(job)

        try:
            video = self.video_path(job.params["video"])
            if video is None:
                raise ServerError(404, "unknown_video", "The video is gone from the server.")
            if job.kind == "focal":
                job.stage = "Estimating"
                focal = self._focal_runner(job.params["task"], video,
                                           lambda current, total: report(current, total), cancelled)
                job.result = {"focal_px": float(focal)}
            else:
                output = job.directory / "results"
                output.mkdir(parents=True, exist_ok=True)
                written = self._process_runner(video, job.params["configurations"], job.params["options"],
                                               job.params["source_label"], output, report, cancelled)
                job.files = [{"configuration_id": cid, "name": Path(path).name, "size": Path(path).stat().st_size}
                             for cid, path in written]
                job.result = {"files": len(job.files)}
            job.state = "cancelled" if cancelled() else "done"
        except InterruptedError:
            job.state = "cancelled"
        except Exception as exc:  # noqa: BLE001 - whatever went wrong is told to the client, the server goes on
            # the error first, the state last: a client that polls between the two must not see "failed" without why
            job.error = {"kind": str(getattr(exc, "kind", type(exc).__name__)), "message": _user_message(exc)}
            job.finished = time.time()
            job.state = "failed"
            print(f"[job {job.id}] {job.kind} failed: {type(exc).__name__}: {exc}", flush=True)
        finally:
            job.finished = time.time()

    def _cleanup(self) -> None:
        """Forget old jobs and old videos (the client may have gone without deleting them)."""
        now = time.time()
        with self._lock:
            old = [job for job in self._jobs.values() if job.finished and now - job.finished > self.keep_seconds]
            in_use = {job.params.get("video") for job in self._jobs.values() if job.state in ("queued", "running")}
        for job in old:
            self.delete(job.id)
        for folder in self.videos_dir.iterdir():
            if folder.is_dir() and folder.name not in in_use and now - folder.stat().st_mtime > self.keep_video_seconds:
                shutil.rmtree(folder, ignore_errors=True)

    def file_path(self, job: Job, name: str) -> Path:
        known = {entry["name"] for entry in job.files}
        if name not in known or job.directory is None:
            raise ServerError(404, "unknown_file", "This result file does not exist.")
        path = job.directory / "results" / name
        if not path.is_file():
            raise ServerError(404, "unknown_file", "This result file does not exist.")
        return path


def _user_message(exc: Exception) -> str:
    """The message of an error for the client's user: the estimators' own errors are written for users already."""
    from calibfreehands.calibration.video_focal import FocalEstimateError
    try:
        from calibfreehands.handcalib import HandCalibError
    except Exception:  # noqa: BLE001
        HandCalibError = ()  # type: ignore[assignment]  # noqa: N806
    if isinstance(exc, (FocalEstimateError, ServerError)) or (HandCalibError and isinstance(exc, HandCalibError)):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"


# ---- HTTP --------------------------------------------------------------------------------------------------------
ROUTES = {
    "health": re.compile(r"^/v1/health$"),
    "video": re.compile(r"^/v1/videos/([0-9a-f]{64})$"),
    "jobs": re.compile(r"^/v1/jobs$"),
    "job": re.compile(r"^/v1/jobs/([0-9a-f]{12})$"),
    "file": re.compile(r"^/v1/jobs/([0-9a-f]{12})/files/([^/]+)$"),
    "cancel": re.compile(r"^/v1/jobs/([0-9a-f]{12})/cancel$"),
}


def make_handler(manager: JobManager, token: str | None, log: Callable[[str], None] | None = None):
    from urllib.parse import unquote

    class Handler(BaseHTTPRequestHandler):
        server_version = "cfh-server"

        def log_message(self, fmt, *args):  # noqa: A003 - the stdlib name
            if log is None:
                return
            line = fmt % args
            if re.search(r'"GET /v1/(health|jobs/[0-9a-f]{12}) ', line):  # polling every half second: not worth a line
                return
            log(f"{self.address_string()} {line}")

        # -- helpers --
        def _send(self, status: int, payload: dict | None = None, head_only: bool = False) -> None:
            data = json.dumps(payload if payload is not None else {}).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if not head_only:
                self.wfile.write(data)

        def _fail(self, error: ServerError) -> None:
            self._send(error.status, {"error": {"kind": error.kind, "message": str(error)}})

        def _authorised(self) -> bool:
            if not token:
                return True
            given = self.headers.get(P.TOKEN_HEADER, "")
            return hmac.compare_digest(given.encode(), token.encode())

        def _body_json(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length > 1 << 20:
                raise ServerError(413, "too_large", "The request is too large.")
            try:
                value = json.loads(self.rfile.read(length) or b"{}")
            except ValueError as exc:
                raise ServerError(400, "bad_json", "The request body is not JSON.") from exc
            if not isinstance(value, dict):
                raise ServerError(400, "bad_json", "The request body must be an object.")
            return value

        def _route(self):
            path = self.path.split("?", 1)[0]
            for name, pattern in ROUTES.items():
                match = pattern.match(path)
                if match:
                    return name, match.groups()
            raise ServerError(404, "not_found", "No such address.")

        def _dispatch(self, method: str) -> None:
            try:
                if not self._authorised():
                    raise ServerError(401, "unauthorised", "The access token is missing or wrong.")
                name, groups = self._route()
                handler = getattr(self, f"_{method}_{name}", None)
                if handler is None:
                    raise ServerError(405, "method_not_allowed", "This address does not take this method.")
                handler(*groups)
            except ServerError as error:
                self._fail(error)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the client went away
            except Exception as exc:  # noqa: BLE001
                try:
                    self._send(500, {"error": {"kind": "server_error", "message": f"{type(exc).__name__}: {exc}"}})
                except Exception:  # noqa: BLE001
                    pass

        def do_GET(self):  # noqa: N802 - the stdlib's names
            self._dispatch("get")

        def do_HEAD(self):  # noqa: N802
            self._dispatch("head")

        def do_PUT(self):  # noqa: N802
            self._dispatch("put")

        def do_POST(self):  # noqa: N802
            self._dispatch("post")

        def do_DELETE(self):  # noqa: N802
            self._dispatch("delete")

        # -- the addresses --
        def _get_health(self):
            self._send(200, manager.health())

        def _head_video(self, sha):
            self._send(200 if manager.video_path(sha) else 404, head_only=True)

        def _put_video(self, sha):
            length = int(self.headers.get("Content-Length") or 0)
            size = manager.store_video(sha, unquote(self.headers.get(P.FILENAME_HEADER, "video.mp4")),
                                       self.rfile, length)
            self._send(200, {"ok": True, "size": size})

        def _post_jobs(self):
            job = manager.submit(self._body_json())
            self._send(200, {"job": job.id})

        def _get_job(self, job_id):
            self._send(200, manager.public(manager.get(job_id)))

        def _delete_job(self, job_id):
            manager.delete(job_id)
            self._send(200, {"ok": True})

        def _post_cancel(self, job_id):
            self._send(200, manager.public(manager.cancel(job_id)))

        def _get_file(self, job_id, name):
            path = manager.file_path(manager.get(job_id), unquote(name))
            size = path.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with open(path, "rb") as handle:
                while True:
                    block = handle.read(P.CHUNK)
                    if not block:
                        break
                    self.wfile.write(block)

    return Handler


class ProcessingServer:
    """The manager plus the HTTP server in threads: ``start()`` / ``stop()``; ``port`` is the port really used."""

    def __init__(self, manager: JobManager, host: str = "127.0.0.1", port: int = P.DEFAULT_PORT,
                 token: str | None = None, log: Callable[[str], None] | None = None) -> None:
        self.manager, self.token = manager, token
        self.httpd = ThreadingHTTPServer((host, port), make_handler(manager, token, log))
        self.httpd.daemon_threads = True
        self.host, self.port = host, self.httpd.server_address[1]
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="cfh-http", daemon=True,
                                        kwargs={"poll_interval": 0.2})

    def start(self) -> None:
        self.manager.start()
        self._thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.manager.stop()


# ---- the real runners ----------------------------------------------------------------------------------------------
def real_focal_runner(python: str | None = None) -> FocalRunner:
    """HandCalib (its own Python, the GPU), the checkerboard, AnyCalib and GeoCalib - the same calls as the local
    program's capture page makes."""
    def run(task: str, video: Path, progress, cancelled) -> float:
        if task in ("hand", "checkerboard"):
            from calibfreehands.handcalib import estimate_focal
            return estimate_focal(video, python=python or None, target=task,
                                  progress=lambda _stage, current, total: progress(current, total),
                                  cancelled=cancelled).focal_px
        from calibfreehands.calibration.video_focal import estimate_video_focal, sample_pictures
        return estimate_video_focal(task, sample_pictures(video), progress=progress, cancelled=cancelled).focal_px
    return run


def real_process_runner(configuration=None) -> ProcessRunner:
    """The comparison pipeline of the local program (``pipeline.media_job``), results into the job's folder."""
    from calibfreehands.app.configuration import load_configuration
    from calibfreehands.pipeline.comparison import PipelineConfiguration, _validate_configurations
    from calibfreehands.pipeline.media_job import process_media_to_bundles

    configuration = configuration or load_configuration()
    root = Path(__file__).resolve().parents[4]

    def run(video: Path, configurations: list, options: dict, source_label: str, output: Path, report, cancelled) -> list:
        items = [PipelineConfiguration(
            id=str(c["id"]), name=str(c["name"]), calibration_model_id=str(c["calibration_model_id"]),
            reconstruction_model_id=str(c["reconstruction_model_id"]),
            reference_focal_px=None if c.get("reference_focal_px") is None else float(c["reference_focal_px"]),
        ) for c in configurations]
        _validate_configurations(items, configuration)
        written: list = []
        process_media_to_bundles(
            configuration, root, video, items, preset_id=options.get("preset_id"), output_base=output,
            collision_policy="overwrite", sampling_mode=str(options.get("sampling_mode", "all")),
            sample_count=int(options.get("sample_count", 8)), aggregation=str(options.get("aggregation", "median")),
            preserve_audio=bool(options.get("preserve_audio", False)), report=report, cancelled=cancelled,
            written=written, source_label=source_label or None,
        )
        return written
    return run


def describe_device() -> dict:
    """The GPU of this computer, for the client's status line (torch is imported on the first call only)."""
    try:
        import torch
        if torch.cuda.is_available():
            return {"device": torch.cuda.get_device_name(0), "gpu": True}
        return {"device": "cpu", "gpu": False}
    except Exception:  # noqa: BLE001 - no torch: the estimators will say what is missing
        return {"device": "unknown", "gpu": False}


def lan_addresses() -> list[str]:
    """The addresses of this computer on the local network (for the line that tells the client where to connect)."""
    found = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = info[4][0]
            if not address.startswith("127.") and address not in found:
                found.append(address)
    except OSError:
        pass
    return found or ["127.0.0.1"]


def new_token() -> str:
    return secrets.token_urlsafe(12)
