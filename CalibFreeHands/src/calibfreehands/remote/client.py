"""``RemoteClient``: what the client program calls instead of the local estimators and the local pipeline.

No Qt here (the window is in ``calibfreehands.client``): HTTP with the standard library only, blocking calls that the
program's worker threads make (the capture page's estimate job, the Process page's queue job).

  * ``estimate(task, video, progress, cancelled)`` has the signature of the capture page's ``estimator`` hook: it
    uploads the video (once; the server knows videos by their SHA-256), lets the server estimate the focal length
    and returns it.
  * ``process_media(...)`` is called by ``MainWindow._process_media`` when there is a server: the video goes up, the
    server runs the pipeline, and the finished ``.cfh`` files are written to the places the local program would have
    written them (same names, same collision policy), so the result viewer needs no change.
"""

from __future__ import annotations

import http.client
import json
import os
import time
from pathlib import Path
from typing import Callable
from urllib.parse import quote, urlparse

from . import protocol as P


class RemoteError(RuntimeError):
    """The server could not be reached or said no. ``kind`` is machine-readable, ``str(error)`` is for the user."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def normalise_url(url: str) -> str:
    """'host' / 'host:8765' / 'http://host:8765/' -> 'http://host:8765'."""
    url = (url or "").strip().rstrip("/")
    if not url:
        raise RemoteError("bad_address", "No server address.")
    if "://" not in url:
        url = "http://" + url
    parsed = urlparse(url)
    if not parsed.hostname:
        raise RemoteError("bad_address", f"The server address is not valid: {url}")
    # no port written: our own port for a plain address, the usual 443 for https (a tunnel or a proxy in front)
    port = parsed.port or (443 if parsed.scheme == "https" else P.DEFAULT_PORT)
    return f"{parsed.scheme}://{parsed.hostname}:{port}"


class RemoteClient:
    def __init__(self, url: str, token: str | None = None, timeout: float = 30.0, poll_interval: float = 0.4) -> None:
        self.url = normalise_url(url)
        self.token = token or None
        self.timeout, self.poll_interval = timeout, poll_interval
        self._known: dict[tuple, str] = {}   # (path, size, mtime) -> sha256 of videos that were hashed already

    # ---- transport -----------------------------------------------------------------------------------------------
    def _connection(self, timeout: float | None = None) -> http.client.HTTPConnection:
        parsed = urlparse(self.url)
        factory = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        return factory(parsed.hostname, parsed.port, timeout=timeout or self.timeout)

    def _headers(self, extra: dict | None = None) -> dict:
        headers = dict(extra or {})
        if self.token:
            headers[P.TOKEN_HEADER] = self.token
        return headers

    def _unreachable(self, exc: Exception) -> RemoteError:
        return RemoteError("unreachable", f"The server could not be reached: {self.url}. "
                                          f"Is it running, and is the address right? ({type(exc).__name__})")

    def _call(self, method: str, path: str, body: bytes | None = None, headers: dict | None = None,
              timeout: float | None = None) -> tuple[int, bytes]:
        connection = self._connection(timeout)
        try:
            connection.request(method, path, body=body, headers=self._headers(headers))
            response = connection.getresponse()
            return response.status, response.read()
        except (OSError, http.client.HTTPException) as exc:
            raise self._unreachable(exc) from exc
        finally:
            connection.close()

    def _json(self, method: str, path: str, payload: dict | None = None, timeout: float | None = None,
              retries: int = 0) -> dict:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else None
        for attempt in range(retries + 1):
            try:
                status, data = self._call(method, path, body, headers, timeout)
                break
            except RemoteError as exc:
                if exc.kind != "unreachable" or attempt == retries:
                    raise
                time.sleep(1.0)  # a hiccup of the network: ask again
        try:
            value = json.loads(data or b"{}")
        except ValueError:
            value = {}
        if status >= 400:
            error = value.get("error", {}) if isinstance(value, dict) else {}
            raise RemoteError(str(error.get("kind", f"http_{status}")), str(error.get("message", f"HTTP {status}")))
        return value

    # ---- the server ----------------------------------------------------------------------------------------------
    def health(self, timeout: float = 5.0) -> dict:
        """The server's status; raises ``RemoteError`` when it cannot be reached, refuses the token or is too old."""
        value = self._json("GET", "/v1/health", timeout=timeout)
        if value.get("protocol") != P.PROTOCOL:
            raise RemoteError("protocol", f"The server speaks protocol {value.get('protocol')}, "
                                          f"this program {P.PROTOCOL}: update both to the same version.")
        return value

    def has_video(self, sha: str) -> bool:
        status, _ = self._call("HEAD", f"/v1/videos/{sha}")
        if status == 401:
            raise RemoteError("unauthorised", "The access token is missing or wrong.")
        return status == 200

    def hash_video(self, path: Path, progress: Callable[[int, int], None] | None = None) -> str:
        path = Path(path)
        stat = path.stat()
        key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
        if key not in self._known:
            self._known[key] = P.sha256_file(path, progress)
        return self._known[key]

    def upload(self, path: Path, progress: Callable[[int, int], None] | None = None,
               cancelled: Callable[[], bool] | None = None) -> str:
        """Send a video unless the server has it already; returns its SHA-256. ``progress(bytes_sent, total)``."""
        path = Path(path)
        sha = self.hash_video(path)
        size = path.stat().st_size
        if self.has_video(sha):
            if progress is not None:
                progress(size, size)
            return sha
        connection = self._connection(timeout=max(self.timeout, 120.0))
        try:
            connection.putrequest("PUT", f"/v1/videos/{sha}")
            for key, value in self._headers({
                "Content-Length": str(size), P.FILENAME_HEADER: quote(path.name),
                "Content-Type": "application/octet-stream",
            }).items():
                connection.putheader(key, value)
            connection.endheaders()
            sent = 0
            with open(path, "rb") as handle:
                while True:
                    if cancelled is not None and cancelled():
                        raise InterruptedError("cancelled while uploading")
                    block = handle.read(P.CHUNK)
                    if not block:
                        break
                    connection.send(block)
                    sent += len(block)
                    if progress is not None:
                        progress(sent, size)
            response = connection.getresponse()
            data = response.read()
        except (OSError, http.client.HTTPException) as exc:
            raise self._unreachable(exc) from exc
        finally:
            connection.close()
        if response.status >= 400:
            try:
                error = json.loads(data).get("error", {})
            except ValueError:
                error = {}
            raise RemoteError(str(error.get("kind", f"http_{response.status}")),
                              str(error.get("message", f"HTTP {response.status}")))
        return sha

    def submit(self, body: dict) -> str:
        return str(self._json("POST", "/v1/jobs", body)["job"])

    def cancel(self, job_id: str) -> None:
        try:
            self._json("POST", f"/v1/jobs/{job_id}/cancel", {})
        except RemoteError:
            pass  # it is over anyway

    def delete(self, job_id: str) -> None:
        try:
            self._json("DELETE", f"/v1/jobs/{job_id}")
        except RemoteError:
            pass  # the server forgets old jobs by itself

    def wait(self, job_id: str, progress: Callable[[str, int, int], None] | None = None,
             cancelled: Callable[[], bool] | None = None) -> dict:
        """Poll the job until it is over. Returns the job when it is ``done``; raises ``RemoteError`` when it
        failed (with the server's message) and ``InterruptedError`` when it was cancelled."""
        while True:
            if cancelled is not None and cancelled():
                self.cancel(job_id)
                raise InterruptedError("cancelled")
            job = self._json("GET", f"/v1/jobs/{job_id}", retries=5)
            state = job["state"]
            if state == "done":
                return job
            if state == "failed":
                error = job.get("error") or {}
                raise RemoteError(str(error.get("kind", "failed")), str(error.get("message", "The job failed.")))
            if state == "cancelled":
                raise InterruptedError("cancelled")
            if progress is not None:
                if state == "queued":
                    progress("Preparing media: waiting for the server", 1, 1)
                else:
                    info = job.get("progress") or {}
                    if info.get("stage"):  # (a job that has just started has no stage yet)
                        progress(str(info["stage"]), int(info.get("current", 0)), int(info.get("total", 1)))
            time.sleep(self.poll_interval)

    def download(self, job_id: str, name: str, destination: Path, size: int | None = None,
                 progress: Callable[[int, int], None] | None = None) -> Path:
        """A result file of a job into ``destination`` (written aside and renamed: never half a file)."""
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".part")
        connection = self._connection(timeout=max(self.timeout, 120.0))
        try:
            connection.request("GET", f"/v1/jobs/{job_id}/files/{quote(name)}", headers=self._headers())
            response = connection.getresponse()
            if response.status >= 400:
                try:
                    error = json.loads(response.read()).get("error", {})
                except ValueError:
                    error = {}
                raise RemoteError(str(error.get("kind", f"http_{response.status}")),
                                  str(error.get("message", f"HTTP {response.status}")))
            total, done = int(response.getheader("Content-Length") or size or 0), 0
            with open(partial, "wb") as handle:
                while True:
                    block = response.read(P.CHUNK)
                    if not block:
                        break
                    handle.write(block)
                    done += len(block)
                    if progress is not None:
                        progress(done, total or done)
            if size is not None and done != size:
                raise RemoteError("short_download", f"The result file {name} arrived incomplete ({done} of {size} bytes).")
            os.replace(partial, destination)
        except (OSError, http.client.HTTPException) as exc:
            raise self._unreachable(exc) from exc
        finally:
            partial.unlink(missing_ok=True)
            connection.close()
        return destination

    # ---- what the program calls ----------------------------------------------------------------------------------
    def estimate(self, task: str, video: Path, progress: Callable[[int, int], None],
                 cancelled: Callable[[], bool]) -> float:
        """The capture page's ``estimator``: the focal length (px) of ``video`` by ``task`` (hand, checkerboard,
        anycalib, geocalib), computed on the server. ``progress(current, total)`` runs from 0 to 100: the first
        fifth is the upload."""
        from calibfreehands.handcalib import HandCalibError  # the page shows these errors as they are
        try:
            sha = self.upload(video, progress=lambda sent, total: progress(int(20 * sent / max(1, total)), 100),
                              cancelled=cancelled)
            progress(20, 100)
            job_id = self.submit({"kind": "focal", "video": sha, "task": task})
            try:
                job = self.wait(job_id, lambda _stage, current, total: progress(20 + int(80 * current / max(1, total)), 100),
                                cancelled)
            finally:
                self.delete(job_id)
            progress(100, 100)
            return float(job["result"]["focal_px"])
        except RemoteError as exc:
            raise HandCalibError(exc.kind, str(exc)) from exc

    def process_media(self, configuration, input_path, configurations, *, preset_id, output_base, collision_policy,
                      sampling_mode, sample_count, aggregation, preserve_audio, report=None, cancelled=None,
                      stage_label=None, choose=None):
        """The client's version of ``pipeline.media_job.process_media_to_bundles``: same arguments, same result
        (``(paths, None)``), but the server does the work. The files are written where the local run would have
        written them."""
        from calibfreehands.pipeline.media_job import finalize_path, plan_destinations

        input_path, output_base = Path(input_path), Path(output_base)
        is_cancelled = cancelled or (lambda: False)
        label = stage_label or (lambda stage: stage)

        def say(current: int, total: int, stage: str) -> None:
            if report is not None:
                report(current, total, label(stage))

        destinations = plan_destinations(configuration, input_path.stem, configurations, output_base,
                                         collision_policy, choose)
        active = [item for item, destination in zip(configurations, destinations) if destination is not None]
        if not active:
            say(1, 1, "All result files skipped")
            return (), None
        destination_by_id = {item.id: destination for item, destination in zip(configurations, destinations)}
        sha = self.upload(input_path, progress=lambda sent, total: say(sent, total,
                                                                      "Preparing media: sending the video to the server"),
                          cancelled=is_cancelled)
        job_id = self.submit({
            "kind": "process", "video": sha, "source_label": str(input_path.resolve()),
            "configurations": [{"id": c.id, "name": c.name, "calibration_model_id": c.calibration_model_id,
                                "reconstruction_model_id": c.reconstruction_model_id,
                                "reference_focal_px": c.reference_focal_px} for c in active],
            "options": {"preset_id": preset_id, "sampling_mode": sampling_mode, "sample_count": int(sample_count),
                        "aggregation": aggregation, "preserve_audio": bool(preserve_audio)},
        })
        paths = []
        try:
            job = self.wait(job_id, lambda stage, current, total: say(current, total, stage), is_cancelled)
            files = job.get("files", [])
            for index, entry in enumerate(files):
                if is_cancelled():
                    raise InterruptedError("cancelled while receiving the results")
                final = finalize_path(destination_by_id[entry["configuration_id"]], output_base, collision_policy, choose)
                if final is None:
                    continue
                self.download(job_id, entry["name"], final, entry.get("size"),
                              progress=lambda done, total, i=index: say(
                                  int(1000 * (i + done / max(1, total))), 1000 * len(files),
                                  "Saving comparison results: receiving them from the server"))
                paths.append(final)
        finally:
            self.delete(job_id)
        return tuple(paths), None
