"""The remote processing: a real server (real HTTP on localhost, real queue, real result packaging) and the real
client. Only the GPU work is replaced: the focal length estimators give fixed numbers and the reconstruction makes
a tiny synthetic result - everything else is the code of the two programs."""

from __future__ import annotations

import http.client
import importlib
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from calibfreehands.app.configuration import load_configuration
from calibfreehands.app.settings import AppSettings
from calibfreehands.handcalib import HandCalibError
from calibfreehands.pipeline.comparison import PipelineConfiguration
from calibfreehands.pipeline.media_job import process_media_to_bundles
from calibfreehands.pipeline.result_bundle import load_result_bundle
from calibfreehands.remote import protocol as P
from calibfreehands.remote.client import RemoteClient, RemoteError, normalise_url
from calibfreehands.remote.server import JobManager, ProcessingServer
from test_queue_workflow import _synthetic_session

FOCALS = {"hand": 880.58, "checkerboard": 871.3, "anycalib": 900.0, "geocalib": 910.0}
TOKEN = "s3cret-token"
CONFIGURATION = load_configuration()


class Estimators:
    """The server's focal runner: records the calls, can be held, can fail."""

    def __init__(self, fail=None, hold=None):
        self.calls, self.fail, self.hold = [], fail or {}, hold or {}

    def __call__(self, task, video, progress, cancelled):
        self.calls.append((task, Path(video).name))
        progress(1, 4)
        if task in self.hold:
            deadline = time.monotonic() + 5
            while not self.hold[task].is_set() and time.monotonic() < deadline:
                if cancelled():
                    raise InterruptedError("cancelled")
                time.sleep(0.01)
        if task in self.fail:
            raise HandCalibError("hand_not_found", self.fail[task])
        progress(4, 4)
        return FOCALS[task]


def synthetic_pipeline(frames, configurations, configuration, root, working, settings, progress, cancelled):
    progress("Estimating focal", 1, 1)
    progress("Reconstructing raw poses (wilor_original)", 1, 2)
    progress("Reconstructing raw poses (wilor_original)", 2, 2)
    time.sleep(0.25)   # long enough for the client's polling (every 30 ms in the tests) to see the stage
    return _synthetic_session(working, configurations, settings)


def fake_process_runner(video, configurations, options, source_label, output, report, cancelled):
    """The server's process runner: the real ``process_media_to_bundles`` with a synthetic reconstruction."""
    items = [PipelineConfiguration(c["id"], c["name"], c["calibration_model_id"], c["reconstruction_model_id"],
                                   c.get("reference_focal_px")) for c in configurations]
    written: list = []
    process_media_to_bundles(
        CONFIGURATION, Path("."), video, items, preset_id=options.get("preset_id"), output_base=output,
        collision_policy="overwrite", sampling_mode=options["sampling_mode"], sample_count=options["sample_count"],
        aggregation=options["aggregation"], preserve_audio=options["preserve_audio"], report=report,
        cancelled=cancelled, written=written, source_label=source_label or None,
        probe=lambda _path: SimpleNamespace(width=8, height=8, frame_rate=30.0), frame_source=lambda *_: ["frame"],
        runner=synthetic_pipeline,
    )
    return written


class Env:
    def __init__(self, tmp_path, estimators=None, token=TOKEN, process_runner=fake_process_runner, **manager_options):
        self.estimators = estimators or Estimators()
        self.manager = JobManager(tmp_path / "server", self.estimators, process_runner,
                                  device=lambda: {"device": "Test GPU", "gpu": True}, **manager_options)
        self.server = ProcessingServer(self.manager, "127.0.0.1", 0, token)
        self.server.start()
        self.url = f"http://127.0.0.1:{self.server.port}"
        self.client = RemoteClient(self.url, token, poll_interval=0.03)

    def video(self, directory: Path, name="calibration.mp4", content=b"fake video bytes " * 1000) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        path.write_bytes(content)
        return path

    def stop(self):
        self.server.stop()


@pytest.fixture()
def env(tmp_path):
    e = Env(tmp_path)
    yield e
    e.stop()


def wait_until(predicate, timeout=6.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


# ---- connection and access ---------------------------------------------------------------------------------------
def test_health_tells_the_gpu_and_the_protocol(env):
    info = env.client.health()
    assert info["ok"] and info["protocol"] == P.PROTOCOL and info["device"] == "Test GPU" and info["gpu"] is True
    assert set(info["tasks"]) == set(P.FOCAL_TASKS) and info["busy"] is False


def test_a_wrong_or_missing_token_is_refused_and_a_closed_port_is_unreachable(env):
    for token in ("wrong", None):
        with pytest.raises(RemoteError) as caught:
            RemoteClient(env.url, token).health()
        assert caught.value.kind == "unauthorised"
    with pytest.raises(RemoteError) as caught:
        RemoteClient("http://127.0.0.1:9", TOKEN, timeout=1).health()   # nothing listens there
    assert caught.value.kind == "unreachable" and "could not be reached" in str(caught.value)


def test_a_server_without_token_is_open(tmp_path):
    e = Env(tmp_path, token=None)
    try:
        assert RemoteClient(e.url).health()["ok"]
    finally:
        e.stop()


def test_addresses_are_normalised():
    assert normalise_url("192.168.0.10") == "http://192.168.0.10:8765"
    assert normalise_url("http://host:9000/") == "http://host:9000"
    assert normalise_url("https://demo.example.com") == "https://demo.example.com:443"   # behind a tunnel / proxy
    assert normalise_url("https://demo.example.com:8443/") == "https://demo.example.com:8443"
    with pytest.raises(RemoteError):
        normalise_url("   ")


# ---- the video ---------------------------------------------------------------------------------------------------
def test_a_video_is_sent_once_and_verified_by_its_hash(env, tmp_path):
    video = env.video(tmp_path / "client")
    sent = []
    sha = env.client.upload(video, progress=lambda done, total: sent.append((done, total)))
    assert sha == P.sha256_file(video) and sent[-1] == (video.stat().st_size, video.stat().st_size)
    stored = env.manager.video_path(sha)
    assert stored is not None and stored.read_bytes() == video.read_bytes() and stored.name == "calibration.mp4"
    again = []
    assert env.client.upload(video, progress=lambda done, total: again.append(done)) == sha   # already there:
    assert len(again) == 1                                                                    # nothing was sent


def test_the_server_refuses_a_video_that_does_not_match_its_hash(env):
    connection = http.client.HTTPConnection("127.0.0.1", env.server.port)
    body = b"some bytes"
    connection.request("PUT", "/v1/videos/" + "0" * 64, body=body,
                       headers={P.TOKEN_HEADER: TOKEN, "Content-Length": str(len(body))})
    response = connection.getresponse()
    assert response.status == 400 and json.loads(response.read())["error"]["kind"] == "hash_mismatch"
    assert env.manager.video_path("0" * 64) is None


def test_a_file_name_cannot_leave_the_servers_folder(env, tmp_path):
    video = env.video(tmp_path / "client", "x.mp4", b"abc" * 100)
    sha = P.sha256_file(video)
    connection = http.client.HTTPConnection("127.0.0.1", env.server.port)
    connection.request("PUT", f"/v1/videos/{sha}", body=video.read_bytes(),
                       headers={P.TOKEN_HEADER: TOKEN, "Content-Length": str(video.stat().st_size),
                                P.FILENAME_HEADER: "..%5C..%5Cevil.mp4"})
    assert connection.getresponse().status == 200
    stored = env.manager.video_path(sha)
    assert stored is not None and stored.parent == env.manager.videos_dir / sha and ".." not in stored.name
    assert not (env.manager.data_dir / "evil.mp4").exists()


def test_a_korean_file_name_is_kept(env, tmp_path):
    name = "작업 영상 1.mp4"   # a Korean file name (written as escapes: the file stays ASCII)
    video = env.video(tmp_path / "client", name, b"abc" * 100)
    sha = env.client.upload(video)
    assert env.manager.video_path(sha).name == name


# ---- the focal length estimates ----------------------------------------------------------------------------------
@pytest.mark.parametrize("task", P.FOCAL_TASKS)
def test_every_task_runs_on_the_server_and_its_focal_comes_back(env, tmp_path, task):
    video = env.video(tmp_path / "client")
    progress = []
    focal = env.client.estimate(task, video, lambda current, total: progress.append((current, total)), lambda: False)
    assert focal == FOCALS[task] and env.estimators.calls == [(task, "calibration.mp4")]
    assert progress[-1] == (100, 100) and all(total == 100 for _, total in progress)
    assert [c for c, _ in progress] == sorted(c for c, _ in progress)          # a bar that never goes back
    assert env.manager._jobs == {}                                             # the job was deleted afterwards


def test_the_same_video_is_not_sent_again_for_the_next_task(env, tmp_path):
    video = env.video(tmp_path / "client")
    for task in ("hand", "anycalib", "geocalib"):
        env.client.estimate(task, video, lambda *_: None, lambda: False)
    assert [task for task, _ in env.estimators.calls] == ["hand", "anycalib", "geocalib"]
    assert len(list(env.manager.videos_dir.iterdir())) == 1


def test_an_estimator_error_reaches_the_user_unchanged(tmp_path):
    e = Env(tmp_path, Estimators(fail={"hand": "The hand was found in only 2 of 90 frames. Record it again."}))
    try:
        video = e.video(tmp_path / "client")
        with pytest.raises(HandCalibError) as caught:
            e.client.estimate("hand", video, lambda *_: None, lambda: False)
        assert str(caught.value) == "The hand was found in only 2 of 90 frames. Record it again."
        assert caught.value.kind == "hand_not_found"
        assert e.client.estimate("anycalib", video, lambda *_: None, lambda: False) == 900.0   # the server goes on
    finally:
        e.stop()


def test_a_server_that_is_gone_is_told_as_a_hand_calib_error(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 100)
    client = RemoteClient("http://127.0.0.1:9", TOKEN, timeout=1)
    with pytest.raises(HandCalibError) as caught:
        client.estimate("hand", video, lambda *_: None, lambda: False)
    assert "could not be reached" in str(caught.value)


# ---- the queue ---------------------------------------------------------------------------------------------------
def test_jobs_run_one_at_a_time_in_order_and_the_waiting_ones_say_so(tmp_path):
    release = threading.Event()
    e = Env(tmp_path, Estimators(hold={"hand": release}))
    try:
        sha = e.client.upload(e.video(tmp_path / "client"))
        first = e.client.submit({"kind": "focal", "video": sha, "task": "hand"})
        second = e.client.submit({"kind": "focal", "video": sha, "task": "anycalib"})
        assert wait_until(lambda: e.client._json("GET", f"/v1/jobs/{first}")["state"] == "running")
        waiting = e.client._json("GET", f"/v1/jobs/{second}")
        assert waiting["state"] == "queued" and waiting["position"] == 2     # behind the running one
        assert e.client.health()["busy"] is True and e.client.health()["queued"] == 1
        assert [task for task, _ in e.estimators.calls] == ["hand"]          # the second has not started
        release.set()
        assert e.client.wait(second)["result"]["focal_px"] == 900.0
        assert [task for task, _ in e.estimators.calls] == ["hand", "anycalib"]
    finally:
        release.set()
        e.stop()


def test_a_queued_job_can_be_cancelled_and_a_running_one_is_stopped(tmp_path):
    release = threading.Event()
    e = Env(tmp_path, Estimators(hold={"hand": release}))
    try:
        sha = e.client.upload(e.video(tmp_path / "client"))
        running = e.client.submit({"kind": "focal", "video": sha, "task": "hand"})
        queued = e.client.submit({"kind": "focal", "video": sha, "task": "geocalib"})
        assert wait_until(lambda: e.client._json("GET", f"/v1/jobs/{running}")["state"] == "running")
        e.client.cancel(queued)
        assert e.client._json("GET", f"/v1/jobs/{queued}")["state"] == "cancelled"
        e.client.cancel(running)                                              # the estimator sees cancelled()
        assert wait_until(lambda: e.client._json("GET", f"/v1/jobs/{running}")["state"] == "cancelled")
        assert [task for task, _ in e.estimators.calls] == ["hand"]           # geocalib never ran
    finally:
        release.set()
        e.stop()


def test_the_client_cancels_the_server_job_when_the_user_cancels(tmp_path):
    release = threading.Event()
    e = Env(tmp_path, Estimators(hold={"hand": release}))
    try:
        video = e.video(tmp_path / "client")
        flag = threading.Event()
        threading.Timer(0.3, flag.set).start()
        with pytest.raises(InterruptedError):
            e.client.estimate("hand", video, lambda *_: None, flag.is_set)
        assert wait_until(lambda: not e.manager.health()["busy"])             # the server is free again
    finally:
        release.set()
        e.stop()


def test_a_job_whose_client_has_gone_is_stopped_so_the_gpu_is_free(tmp_path):
    """The client polls the job: that is its heartbeat. Silent for too long = gone (program closed, network down)."""
    release = threading.Event()
    e = Env(tmp_path, Estimators(hold={"hand": release}), orphan_seconds=0.4)
    try:
        sha = e.client.upload(e.video(tmp_path / "client"))
        running = e.client.submit({"kind": "focal", "video": sha, "task": "hand"})
        queued = e.client.submit({"kind": "focal", "video": sha, "task": "anycalib"})
        # the queued job's client has been silent for long already (not left to the clock: the two jobs are made only
        # milliseconds apart, so which of them is over the limit first would be a coin toss)
        e.manager._jobs[queued].last_seen -= 10
        # nobody asks about either of them from now on (reading the manager's own table does not count as asking)
        assert wait_until(lambda: e.manager._jobs[running].state == "cancelled", timeout=4)
        assert wait_until(lambda: e.manager._jobs[queued].state == "cancelled", timeout=4)
        assert [task for task, _ in e.estimators.calls] == ["hand"]           # the second was never started
        assert wait_until(lambda: not e.manager.health()["busy"])
    finally:
        release.set()
        e.stop()


def test_a_client_that_keeps_asking_is_not_taken_for_gone(tmp_path):
    release = threading.Event()
    e = Env(tmp_path, Estimators(hold={"hand": release}), orphan_seconds=0.5)
    try:
        sha = e.client.upload(e.video(tmp_path / "client"))
        job = e.client.submit({"kind": "focal", "video": sha, "task": "hand"})
        threading.Timer(1.5, release.set).start()                              # longer than the limit
        assert e.client.wait(job)["result"]["focal_px"] == 880.58             # polled all the time: it lives
    finally:
        release.set()
        e.stop()


def test_bad_requests_are_answered_clearly(env):
    with pytest.raises(RemoteError) as caught:
        env.client.submit({"kind": "focal", "video": "0" * 64, "task": "hand"})
    assert caught.value.kind == "unknown_video"
    sha = env.client.upload(env.video(Path(env.manager.data_dir) / "c"))
    with pytest.raises(RemoteError) as caught:
        env.client.submit({"kind": "focal", "video": sha, "task": "nonsense"})
    assert caught.value.kind == "bad_task"
    with pytest.raises(RemoteError) as caught:
        env.client.submit({"kind": "process", "video": sha, "configurations": []})
    assert caught.value.kind == "bad_request"
    with pytest.raises(RemoteError) as caught:
        env.client._json("GET", "/v1/jobs/" + "a" * 12)
    assert caught.value.kind == "unknown_job"


# ---- processing --------------------------------------------------------------------------------------------------
def configurations():
    rows = [("hand", "Hand calibration", 880.58), ("any", "AnyCalib", 900.0)]
    return [PipelineConfiguration(f"c{i}", name, "checkerboard_reference", "wilor_original", focal)
            for i, (_k, name, focal) in enumerate(rows)]


OPTIONS = dict(preset_id="original", sampling_mode="uniform", sample_count=8, aggregation="median", preserve_audio=False)


def test_processing_writes_the_result_files_where_the_local_run_would(env, tmp_path):
    video = env.video(tmp_path / "client", "work_01.mp4")
    output = tmp_path / "client" / "output"
    stages = []
    paths, session = env.client.process_media(
        CONFIGURATION, video, configurations(), output_base=output, collision_policy="auto_rename",
        report=lambda current, total, stage: stages.append((current, total, stage)),
        stage_label=lambda s: f"1/1 work_01.mp4: {s}", **OPTIONS)
    assert session is None and sorted(p.name for p in paths) == [
        "work_01__Manual-Focal-880.58px__Original-WiLoR.cfh", "work_01__Manual-Focal-900px__Original-WiLoR.cfh"]
    assert {p.name for p in output.iterdir()} == {p.name for p in paths}          # nothing else, no .part files
    for path in paths:
        bundle = load_result_bundle(path)
        assert bundle.metadata["source_media_sha256"] == P.sha256_file(video)
        assert bundle.metadata["source_media_path"] == str(video.resolve())         # the CLIENT's path, not the server's
        assert bundle.metadata["calibration_model_id"] == "checkerboard_reference"
    names = [s for _, _, s in stages]
    assert any("sending the video to the server" in s for s in names)
    assert any("Reconstructing raw poses" in s for s in names) and all(s.startswith("1/1 work_01.mp4: ") for s in names)
    assert env.manager._jobs == {}                                                  # the server cleaned up


def test_the_collision_policies_are_the_clients(env, tmp_path):
    video = env.video(tmp_path / "client", "work_01.mp4")
    output = tmp_path / "client" / "output"
    first, _ = env.client.process_media(CONFIGURATION, video, configurations(), output_base=output,
                                        collision_policy="auto_rename", **OPTIONS)
    marker = first[0].read_bytes()
    skipped, _ = env.client.process_media(CONFIGURATION, video, configurations(), output_base=output,
                                          collision_policy="skip", **OPTIONS)
    assert skipped == () and first[0].read_bytes() == marker                         # all skipped: nothing is even sent
    renamed, _ = env.client.process_media(CONFIGURATION, video, configurations(), output_base=output,
                                          collision_policy="auto_rename", **OPTIONS)
    assert len(renamed) == 2 and not set(renamed) & set(first) and len(list(output.iterdir())) == 4
    over, _ = env.client.process_media(CONFIGURATION, video, configurations(), output_base=output,
                                       collision_policy="overwrite", **OPTIONS)
    assert set(over) == set(first)


def test_a_failure_on_the_server_is_raised_with_its_message(tmp_path):
    def broken(*_args):
        raise RuntimeError("CUDA out of memory")
    e = Env(tmp_path, process_runner=broken)
    try:
        video = e.video(tmp_path / "client", "work_01.mp4")
        with pytest.raises(RemoteError) as caught:
            e.client.process_media(CONFIGURATION, video, configurations(), output_base=tmp_path / "out",
                                   collision_policy="auto_rename", **OPTIONS)
        assert "CUDA out of memory" in str(caught.value) and caught.value.kind == "RuntimeError"
        assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())
        assert e.manager._jobs == {}
    finally:
        e.stop()


def test_cancelling_a_processing_run_leaves_no_files(tmp_path):
    release = threading.Event()

    def slow(video, configurations_, options, source_label, output, report, cancelled):
        report(1, 2, "Reconstructing raw poses (wilor_original)")
        while not release.is_set():
            if cancelled():
                raise InterruptedError("cancelled")
            time.sleep(0.01)
        return []
    e = Env(tmp_path, process_runner=slow)
    try:
        video = e.video(tmp_path / "client", "work_01.mp4")
        flag = threading.Event()
        threading.Timer(0.3, flag.set).start()
        with pytest.raises(InterruptedError):
            e.client.process_media(CONFIGURATION, video, configurations(), output_base=tmp_path / "out",
                                   collision_policy="auto_rename", cancelled=flag.is_set, **OPTIONS)
        assert wait_until(lambda: not e.manager.health()["busy"])
    finally:
        release.set()
        e.stop()


# ---- the two programs together: the real windows, one on each side ---------------------------------------------
def make_client_window(tmp_path, monkeypatch, client):
    main = importlib.import_module("calibfreehands.app.main")
    monkeypatch.setattr(main, "AppSettings", lambda: AppSettings(tmp_path / "settings.ini"))
    return main, main.MainWindow(remote=client)


def test_the_process_page_of_the_client_program_runs_the_whole_queue_on_the_server(env, tmp_path, monkeypatch, qapp):
    main, window = make_client_window(tmp_path, monkeypatch, env.client)
    shown = []
    monkeypatch.setattr(main.MainWindow, "_show_result_bundles", lambda self, bundles: shown.append(bundles))
    video = env.video(tmp_path / "client", "work_01.mp4")
    output = tmp_path / "client" / "output"
    window.output_path.setText(str(output))
    window.collision_combo.setCurrentIndex(window.collision_combo.findData("auto_rename"))
    window.sampling_combo.setCurrentIndex(window.sampling_combo.findData("uniform"))
    window.add_media([str(video)])
    window.use_focals([("Hand calibration", 880.58), ("AnyCalib", 900.0), ("GeoCalib", 910.0)])
    window.start_processing()
    thread = window._job_thread
    assert thread.wait(20000)
    qapp.processEvents()
    assert window.progress.text() == "Completed", window.progress.text()
    assert window.progress_bar.value() == 100
    files = sorted(p.name for p in output.iterdir())
    assert len(files) == 3 and all(name.endswith(".cfh") for name in files)
    assert len(shown) == 1 and len(shown[0]) == 3                 # the viewer gets the three results, on the client
    assert {b.metadata["source_media_name"] for b in shown[0]} == {"work_01.mp4"}
    window.close()


def make_remote_page(tmp_path, client):
    from test_capture_page import FakeCamera, FakeController, FakeTracker
    from calibfreehands.capture.page import CapturePage
    widget = CapturePage(AppSettings(tmp_path / "settings.ini"), lambda: tmp_path / "output",
                         controller_factory=FakeController, camera_factory=FakeCamera,
                         hand_tracker_factory=FakeTracker, remote=client)
    widget.session_edit.setText("s1")
    return widget


def close_remote_page(widget):
    from test_capture_page import close_page
    widget._monitor.stop()
    close_page(widget)


def test_the_capture_page_of_the_client_program_estimates_on_the_server(env, tmp_path, qapp):
    from test_capture_page import connect, idle, record
    widget = make_remote_page(tmp_path, env.client)
    try:
        assert widget._estimator == env.client.estimate           # no local estimator: everything goes to the server
        connect(widget)
        folder = tmp_path / "output" / "captures" / "s1"
        folder.mkdir(parents=True)
        (folder / "calibration.mp4").write_bytes(b"calibration video " * 500)
        record(widget, "calibration", "calibration")
        idle(widget)
        assert sorted(task for task, _ in env.estimators.calls) == ["anycalib", "geocalib", "hand"]
        assert {name for _, name in env.estimators.calls} == {"calibration.mp4"}
        assert widget.focal_px == pytest.approx(880.58) and widget._extras == {"anycalib": 900.0, "geocalib": 910.0}
        assert "880.58" in widget.step_calibration.value.text()
        assert len(list(env.manager.videos_dir.iterdir())) == 1   # the video went up once for the three estimates
    finally:
        close_remote_page(widget)


def test_the_capture_page_tells_when_the_server_is_missing(tmp_path, qapp):
    from test_capture_page import connect, idle, record
    nobody = RemoteClient("http://127.0.0.1:9", TOKEN, timeout=1)
    widget = make_remote_page(tmp_path, nobody)
    try:
        connect(widget)
        folder = tmp_path / "output" / "captures" / "s1"
        folder.mkdir(parents=True)
        (folder / "calibration.mp4").write_bytes(b"x" * 100)
        record(widget, "calibration", "calibration")
        idle(widget)
        assert widget.focal_px is None and widget.card.property("state") == "error"
        assert "could not be reached" in widget.message.text()
        assert wait_until(lambda: (_events(), widget.server_info is None and widget._server_ok is False)[1])
        assert widget.server_chip.value.text() == "NOT CONNECTED"
    finally:
        close_remote_page(widget)


def test_the_server_chip_shows_the_gpu_of_the_server(env, tmp_path, qapp):
    widget = make_remote_page(tmp_path, env.client)
    try:
        assert wait_until(lambda: (_events(), widget.server_info is not None)[1])
        assert widget.server_info["device"] == "Test GPU" and widget.server_chip.value.text() == "Test GPU"
        assert widget.server_chip.toolTip() == env.url
    finally:
        close_remote_page(widget)


def _events():
    from PySide6.QtCore import QCoreApplication
    QCoreApplication.processEvents()
