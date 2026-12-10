"""Capture page and application shell, with a fake controller (no receiver, no phone, no HandCalib, no MediaPipe)."""

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QCoreApplication, QObject, Qt, Signal

from calibfreehands.app.settings import AppSettings
from calibfreehands.capture import guide as g
from calibfreehands.capture import page as capture_page
from calibfreehands.capture.handtrack import HandWorker
from calibfreehands.capture.page import CapturePage, one_line_summary, safe_name
from calibfreehands.handcalib import HandCalibError

REPORT = """frames           : 600 (expected ~600 at 30 fps)
duration         : 20.000 s (first to last frame pts)
gaps (> 1.5 x nominal = 50.000 ms): 0, estimated dropped frames: 0"""

FOCALS = {"checkerboard": 870.0, "hand": 880.58, "anycalib": 900.0, "geocalib": 910.0}


class FakeController(QObject):
    status = Signal(dict)
    receiver_state = Signal(str, str)
    take_started = Signal(str, dict)
    take_saved = Signal(str, list, str)
    take_failed = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = {"rtsp_port": 8554, "stream_path": "cam", "live_view": False, "lock_on_record": True}
        self.calls = []
        self.recorder = SimpleNamespace(stop=lambda: None)
        self.pc = SimpleNamespace(phone_link=SimpleNamespace(set_hold=lambda *_: None))

    def begin(self):
        self.calls.append("begin")

    def shutdown(self):
        self.calls.append("shutdown")

    def network_choices(self):
        return [("Wi-Fi", "10.0.0.2")]

    def phone_url(self, ip):
        return f"srt://{ip}:8890?streamid=publish:cam"

    def start_take(self, role, name):
        self.calls.append(("start", role, name))

    def stop_take(self, role, directory, stem):
        self.calls.append(("stop", role, Path(directory).name, stem))


class FakeCamera(QObject):
    """The PC camera's controller (webcam.WebcamController) without a camera."""

    cameras_found = Signal(list)
    camera_state = Signal(bool, str)
    frame_ready = Signal()
    take_started = Signal(str, dict)
    take_saved = Signal(str, list, str)
    take_failed = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.calls = []
        self.image = None

    def refresh_cameras(self):
        self.calls.append("refresh")

    def open_camera(self, name):
        self.calls.append(("open", name))

    def close_camera(self):
        self.calls.append("close")

    def take_frame(self):
        image, self.image = self.image, None
        return image

    def start_take(self, role, name):
        self.calls.append(("start", role, name))

    def stop_take(self, role, directory, stem):
        self.calls.append(("stop", role, Path(directory).name, stem))

    def abort_take(self, directory, stem):
        self.calls.append(("abort", Path(directory).name, stem))

    def shutdown(self):
        self.calls.append("shutdown")


class FakeEstimator:
    """The focal length estimates without HandCalib's Python, AnyCalib or GeoCalib. ``fail`` maps a task to an
    error message; ``gate`` (an Event) holds every estimate until it is set."""

    def __init__(self, focals=None, fail=None, gate=None, hold=None):
        self.focals, self.fail, self.gate = dict(FOCALS, **(focals or {})), fail or {}, gate
        self.hold = hold or {}   # task -> Event: that one estimate waits for it
        self.calls = []

    def __call__(self, name, video, progress, cancelled):
        self.calls.append((name, Path(video).name))
        if name in self.hold:
            self.hold[name].wait(5)
        if self.gate is not None:
            self.gate.wait(5)
        progress(1, 2)
        if name in self.fail:
            raise HandCalibError("failed", self.fail[name])
        progress(2, 2)
        return self.focals[name]


class FakeTracker:
    def track(self, rgb, t=None):
        return None

    def close(self):
        pass


def wait_until(predicate, timeout=6.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return False


def make_page(tmp_path, estimator=None, settings=None, **kwargs):
    settings = settings or AppSettings(tmp_path / "settings.ini")
    kwargs.setdefault("hand_tracker_factory", FakeTracker)
    widget = CapturePage(settings, lambda: tmp_path / "output", controller_factory=FakeController,
                         camera_factory=FakeCamera, estimator=estimator or FakeEstimator(), **kwargs)
    widget.session_edit.setText("s1")
    return widget


def close_page(widget):
    widget._clock.stop()
    widget._guide_clock.stop()
    for worker in (widget._hand_worker, widget._board_worker):
        if worker is not None:
            worker.stop()
    widget.live.stop()


@pytest.fixture
def page(tmp_path, qapp):
    widget = make_page(tmp_path)
    yield widget
    close_page(widget)


def connect(page_, stream=True):
    page_._controller.status.emit({"api": True, "stream": stream, "record": False})


def record(page_, role, name=None):
    """Press the button, the controller starts and stops the take, and it is saved."""
    page_._on_record_clicked()
    page_._controller.take_started.emit(role, {"locked": True, "start": None, "latency": 0.1})
    page_._on_record_clicked()
    page_._controller.take_saved.emit(role, [str(Path(page_._session_directory()) / f"{name or role}.mp4")], REPORT)


def idle(page_):
    assert wait_until(lambda: page_._phase == "idle"), "the estimates did not finish"


def test_helpers():
    assert one_line_summary(REPORT) == "600 frames  ·  20.0 s  ·  0 gaps"
    assert "could not be checked" in one_line_summary("nothing")
    assert safe_name(" my take/1 ") == "my_take_1" and safe_name("///") == "session"


def test_record_button_follows_the_connection_and_the_step(page):
    assert not page.record_button.isEnabled()
    connect(page)
    assert page.record_button.isEnabled() and "calibration" in page.record_button.text()
    connect(page, stream=False)
    assert not page.record_button.isEnabled()


def test_hand_video_then_estimates_then_work_video_hands_over_every_focal(page, tmp_path):
    connect(page)
    estimator = page._estimator
    page._on_record_clicked()
    assert page._controller.calls[-1] == ("start", "calibration", "calibration") and page._phase == "starting"
    page._controller.take_started.emit("calibration", {"locked": True, "start": None, "latency": 0.1})
    assert page.record_button.text() == "Stop recording" and page.record_button.isEnabled()
    page._on_record_clicked()
    assert page._controller.calls[-1] == ("stop", "calibration", "s1", "calibration")
    page._controller.take_saved.emit("calibration", [str(tmp_path / "output" / "captures" / "s1" / "calibration.mp4")],
                                     REPORT)
    assert page._phase == "calibrating" and not page.record_button.isEnabled()  # busy: no take while it estimates
    idle(page)

    # the hand's focal and, on the same video, AnyCalib's and GeoCalib's
    assert sorted(name for name, _video in estimator.calls) == ["anycalib", "geocalib", "hand"]
    assert {video for _name, video in estimator.calls} == {"calibration.mp4"}
    assert page.focal_px == pytest.approx(880.58) and "880.58" in page.step_calibration.value.text()
    assert page._extras == {"anycalib": 900.0, "geocalib": 910.0}   # computed, but with no row on this page
    assert not hasattr(page, "step_any") and not hasattr(page, "step_geo")
    assert "work" in page.record_button.text() and page.record_button.isEnabled()
    assert "Now record the work video." in page.message.text()
    page._guide_tick()
    assert page.progress_percent is None and page._overlay.progress is None   # the bar is gone when it is done

    requests = []
    page.process_requested.connect(lambda video, items: requests.append((video, items)))
    record(page, "work", "work_01")
    assert page._controller.calls[-2][:3] == ("start", "work", "work")
    assert requests == [(str(tmp_path / "output" / "captures" / "s1" / "work_01.mp4"),
                         [("Hand calibration", pytest.approx(880.58)), ("AnyCalib", 900.0), ("GeoCalib", 910.0)])]
    assert page.focal_px == pytest.approx(880.58)  # reused for the next work video
    assert "600 frames" in page.message.text() and "3 focal lengths" in page.message.text()


def test_the_work_video_is_numbered_per_folder(page, tmp_path):
    page._focal = 900.0
    page._refresh()
    folder = tmp_path / "output" / "captures" / "s1"
    folder.mkdir(parents=True)
    (folder / "work_01.mp4").touch()
    (folder / "work_02.mp4").touch()
    assert page._final_stem() == "work_03"


def test_a_failed_hand_estimate_keeps_the_step_and_explains(tmp_path, qapp):
    widget = make_page(tmp_path, FakeEstimator(fail={"hand": "The hand was found in only 2 of 90 frames. Record "
                                                             "the calibration video again."}))
    try:
        connect(widget)
        record(widget, "calibration")
        idle(widget)
        assert widget.focal_px is None and widget._role == "calibration"
        assert "again" in widget.message.text() and widget.card.property("state") == "error"
        assert widget.step_calibration.value.text() == "FAILED"
        assert widget._extras.get("anycalib") == 900.0  # the other estimates are not lost
    finally:
        close_page(widget)


def test_a_failing_anycalib_or_geocalib_does_not_block_the_work_video(tmp_path, qapp):
    widget = make_page(tmp_path, FakeEstimator(fail={"geocalib": "GeoCalib could not be loaded."}))
    try:
        connect(widget)
        record(widget, "calibration")
        idle(widget)
        assert widget.focal_px == pytest.approx(880.58) and "work" in widget.record_button.text()
        assert "GeoCalib could not be loaded." in widget.message.text()   # said in the message, not in a row
        assert [name for name, _ in widget.focal_items()] == ["Hand calibration", "AnyCalib"]
    finally:
        close_page(widget)


def test_no_focal_length_is_shown_until_all_estimates_are_done(tmp_path, qapp):
    """The hand's focal length is known first, but it appears together with AnyCalib's and GeoCalib's."""
    release = threading.Event()
    widget = make_page(tmp_path, FakeEstimator(hold={"geocalib": release}))
    try:
        connect(widget)
        record(widget, "calibration")
        wait_until(lambda: widget.focal_px is not None and "anycalib" in widget._extras)   # these two are done ...
        assert widget._phase == "calibrating" and "geocalib" not in widget._extras         # ... GeoCalib is not
        assert widget.step_calibration.value.text() == "ESTIMATING"                         # so: no value yet
        assert "880" not in widget.step_calibration.value.text()
        release.set()
        idle(widget)
        assert "880.58" in widget.step_calibration.value.text()                             # all at once
    finally:
        release.set()
        close_page(widget)


def test_the_loading_bar_is_on_the_live_view_while_estimating(tmp_path, qapp):
    gate = threading.Event()
    widget = make_page(tmp_path, FakeEstimator(gate=gate))
    try:
        connect(widget)
        record(widget, "calibration")
        widget._guide_tick()
        # the percentage is drawn over the live picture (not in a small bar at the side of the controls)
        assert widget._overlay.progress is not None and 0 <= widget._overlay.progress <= 100
        assert widget._overlay.visible and widget._overlay.state.message == "Estimating the focal length ..."
        assert widget.rec_chip.value.text() == "CALIBRATING"
        assert not hasattr(widget, "progress_bar")
        gate.set()
        idle(widget)
        widget._guide_tick()
        assert widget._overlay.progress is None
    finally:
        gate.set()
        close_page(widget)


# ---- calibration methods -------------------------------------------------------------------------------------------
def test_the_default_method_is_the_hand_and_at_least_one_method_stays_chosen(page):
    assert not page.check_board.isChecked() and page.check_hand.isChecked() and not page.board_button.isVisibleTo(page)
    page.check_hand.setChecked(False)  # none is not allowed: the box that was switched off is switched on again
    assert page.check_hand.isChecked() and not page.check_board.isChecked()
    page.check_board.setChecked(True)
    page.check_hand.setChecked(False)  # now the board alone is fine
    assert page.check_board.isChecked() and not page.check_hand.isChecked() and page.board_button.isVisibleTo(page)
    saved = AppSettings(page._settings._settings.fileName())
    assert saved.get("calib_board") is True and saved.get("calib_hand") is False


def test_checkerboard_alone_records_the_board_video_and_estimates_with_the_checkerboard(page, tmp_path):
    estimator = page._estimator
    page.check_board.setChecked(True)
    page.check_hand.setChecked(False)
    connect(page)
    assert page._role == "checkerboard" and "checkerboard" in page.record_button.text()
    page._on_record_clicked()
    assert page._controller.calls[-1] == ("start", "checkerboard", "checkerboard")
    page._controller.take_started.emit("checkerboard", {"locked": True, "start": None, "latency": 0.1})
    assert "Checkerboard video is recording" in page.message.text()
    page._on_record_clicked()
    assert page._controller.calls[-1] == ("stop", "checkerboard", "s1", "checkerboard")
    page._controller.take_saved.emit("checkerboard", [str(tmp_path / "checkerboard.mp4")], REPORT)
    idle(page)
    assert [name for name, _ in estimator.calls] == ["checkerboard"]  # the learned ones wait for the work video
    assert page.focal_px == pytest.approx(870.0) and page._role == "work"
    assert "870.00" in page.step_board.value.text()


def test_without_the_hand_anycalib_and_geocalib_look_at_the_work_video(page, tmp_path):
    estimator = page._estimator
    page.check_board.setChecked(True)
    page.check_hand.setChecked(False)
    connect(page)
    record(page, "checkerboard")
    idle(page)
    requests = []
    page.process_requested.connect(lambda video, items: requests.append((video, items)))
    estimator.calls.clear()
    record(page, "work", "work_01")
    assert page._phase == "calibrating" and requests == []  # the hand-over waits for the two estimates
    idle(page)
    assert sorted(estimator.calls) == [("anycalib", "work_01.mp4"), ("geocalib", "work_01.mp4")]
    assert len(requests) == 1 and requests[0][1] == [("Checkerboard", 870.0), ("AnyCalib", 900.0), ("GeoCalib", 910.0)]
    assert "work_01.mp4" in requests[0][0]


def test_both_methods_are_recorded_one_after_the_other_and_both_focals_travel_along(page, tmp_path):
    estimator = page._estimator
    page.check_board.setChecked(True)
    connect(page)
    assert page._role == "checkerboard"
    record(page, "checkerboard")
    idle(page)
    assert page.focal_px is None and page._role == "calibration"  # the hand video is still to do
    assert "Record the next calibration video." in page.message.text()
    record(page, "calibration")
    idle(page)
    assert page._role == "work" and page.focal_px == pytest.approx(880.58)
    requests = []
    page.process_requested.connect(lambda video, items: requests.append(items))
    record(page, "work", "work_01")
    assert requests == [[("Hand calibration", pytest.approx(880.58)), ("Checkerboard", 870.0), ("AnyCalib", 900.0),
                         ("GeoCalib", 910.0)]]
    assert [name for name, _ in estimator.calls].count("checkerboard") == 1


def test_recalibrate_forgets_everything_and_starts_a_new_session_folder(page):
    connect(page)
    record(page, "calibration")
    idle(page)
    first = page._session_directory()
    page.session_edit.setText("")
    assert page.recalibrate_button.isEnabled()
    page.recalibrate()
    assert page.focal_px is None and page._extras == {} and "calibration" in page.record_button.text()


# ---- the work name = the folder ------------------------------------------------------------------------------------
def test_without_a_name_the_folder_is_the_date_and_time_of_the_session(tmp_path, qapp):
    widget = make_page(tmp_path)
    try:
        widget.session_edit.setText("")
        assert widget.session_edit.text() == "" and widget.session_edit.placeholderText()
        folder = widget._session_directory()
        assert folder.parent == tmp_path / "output" / "captures"
        assert len(folder.name) == 15 and folder.name[8] == "_" and folder.name.replace("_", "").isdigit()
        assert widget._session_directory() == folder  # the same folder for the whole session
    finally:
        close_page(widget)


def test_a_typed_name_becomes_the_folder_name(page):
    page.session_edit.setText("my work 1")
    assert page._session_directory().name == "my_work_1"


def test_a_name_typed_before_the_work_video_renames_the_folder_of_the_calibration_videos(tmp_path, qapp):
    widget = make_page(tmp_path)
    try:
        widget.session_edit.setText("")
        connect(widget)
        record(widget, "calibration")
        idle(widget)
        automatic = widget._session_used
        old = tmp_path / "output" / "captures" / automatic
        old.mkdir(parents=True, exist_ok=True)
        (old / "calibration.mp4").touch()
        widget.session_edit.setText("kitchen")
        widget._on_record_clicked()  # the work take starts: the name is taken now
        new = tmp_path / "output" / "captures" / "kitchen"
        assert new.is_dir() and not old.exists() and (new / "calibration.mp4").is_file()
        assert widget._controller.calls[-1] == ("start", "work", "work")
        folders = {entry.folder for entry in widget._history().entries}
        assert folders == {"kitchen"} and widget.history_tree.folders() == ["kitchen"]
    finally:
        close_page(widget)


def test_a_name_that_is_already_a_folder_does_not_take_the_calibration_folder_away(tmp_path, qapp):
    widget = make_page(tmp_path)
    try:
        widget.session_edit.setText("")
        connect(widget)
        record(widget, "calibration")
        idle(widget)
        old = tmp_path / "output" / "captures" / widget._session_used
        old.mkdir(parents=True, exist_ok=True)
        (tmp_path / "output" / "captures" / "taken").mkdir(parents=True)
        widget.session_edit.setText("taken")
        widget._on_record_clicked()
        assert old.is_dir()  # nothing was overwritten or merged
    finally:
        close_page(widget)


# ---- the record of what was shot -----------------------------------------------------------------------------------
def test_every_saved_take_is_listed_newest_first_and_kept_for_the_next_run(tmp_path, qapp):
    widget = make_page(tmp_path)
    try:
        connect(widget)
        record(widget, "calibration")
        idle(widget)
        record(widget, "work", "work_01")
        tree = widget.history_tree
        assert tree.folders() == ["s1"]          # one work (a folder) with its two videos under it
        files = tree.files()
        assert [row[0] for row in files] == ["work_01.mp4", "calibration.mp4"]   # newest first
        assert all(row[2] == "MP4 video" for row in files)
        assert [tree.headerItem().text(c) for c in range(4)] == ["Name", "Date modified", "Type", "Size"]
        assert tree.topLevelItem(0).text(2) == "File folder"
        assert not widget.history_empty.isVisibleTo(widget)
        assert (tmp_path / "output" / "captures" / "history.json").is_file()
    finally:
        close_page(widget)
    again = make_page(tmp_path)  # a new run of the program: the list is there again
    try:
        assert [row[0] for row in again.history_tree.files()] == ["work_01.mp4", "calibration.mp4"]
    finally:
        close_page(again)


def test_the_record_list_reads_like_an_explorer_window(tmp_path, qapp):
    """Real files: the size is in whole KB with a thousands separator, a double-click plays or opens, sorting works."""
    from datetime import datetime
    from calibfreehands.capture.history import History
    from calibfreehands.capture.history_view import HistoryView, explorer_date
    folder = tmp_path / "captures" / "kitchen"
    folder.mkdir(parents=True)
    small, big = folder / "calibration.mp4", folder / "work_01.mp4"
    small.write_bytes(b"x" * 1500)
    big.write_bytes(b"x" * 3_000_000)
    history = History(tmp_path / "captures" / "history.json")
    history.add("calibration", "kitchen", small, "", when=datetime(2026, 11, 24, 9, 5))
    history.add("work", "kitchen", big, "", when=datetime(2026, 11, 24, 12, 32))
    view = HistoryView()
    view.set_entries(history.newest_first())
    assert view.files() == [("work_01.mp4", "2026-11-24 12:32 PM", "MP4 video", "2,930 KB"),
                            ("calibration.mp4", "2026-11-24 9:05 AM", "MP4 video", "2 KB")]
    assert explorer_date(datetime(2026, 11, 24, 0, 7)) == "2026-11-24 12:07 AM"
    played, opened = [], []
    view.play_requested.connect(played.append)
    view.folder_requested.connect(opened.append)
    top = view.topLevelItem(0)
    view.itemDoubleClicked.emit(top.child(0), 0)
    view.itemDoubleClicked.emit(top, 0)
    assert played == [str(big)] and opened == [str(folder)]
    view.sortByColumn(3, Qt.SortOrder.AscendingOrder)           # by size, smallest first (bytes, not text)
    assert [row[0] for row in view.files()] == ["calibration.mp4", "work_01.mp4"]
    big.unlink()
    view.set_entries(history.newest_first())                    # a file that is gone stays listed, without a size
    assert [row for row in view.files() if row[0] == "work_01.mp4"][0][3] == ""


def test_the_record_list_is_translated(tmp_path, qapp):
    from calibfreehands.app import i18n
    widget = make_page(tmp_path)
    try:
        connect(widget)
        record(widget, "calibration")
        idle(widget)
        i18n.set_language("ko")
        widget.refresh_colors()
        tree = widget.history_tree
        assert [tree.headerItem().text(c) for c in range(4)] == ["이름", "수정한 날짜", "유형", "크기"]
        row = tree.files()[0]
        assert row[2] == "MP4 비디오" and tree.topLevelItem(0).text(2) == "파일 폴더" and ("오전" in row[1] or "오후" in row[1])
    finally:
        i18n.set_language("en")
        close_page(widget)


def test_failed_take_returns_to_idle_with_a_message(page):
    connect(page)
    page._on_record_clicked()
    page._controller.take_failed.emit("calibration", "The recording could not be started. Is the phone connected?")
    assert page._phase == "idle" and "could not be started" in page.message.text()
    assert page.card.property("state") == "error"


def test_no_automatic_processing_when_the_box_is_unchecked(page, tmp_path):
    page._focal = 900.0
    page._refresh()
    page.auto_check.setChecked(False)
    requests = []
    page.process_requested.connect(lambda *args: requests.append(args))
    page._phase = "stopping"
    page._on_take_saved("work", [str(tmp_path / "work_01.mp4")], REPORT)
    assert requests == [] and page.last_work_video == tmp_path / "work_01.mp4"


# ---- the shooting guide on the page ---------------------------------------------------------------------------------
def obs_now(tilt=0.0, direction=0.0, **kwargs):
    """A hand observation of this very moment (the page ignores pictures older than half a second)."""
    from test_guide import normal_for, REFERENCE
    normal = normal_for(tilt, direction) if tilt else REFERENCE
    values = dict(length=g.GUIDE_LENGTH, center=(0.5, 0.5), tilt=13.0, direction=None, t=time.monotonic(), normal=normal)
    values.update(kwargs)
    return g.Observation(**values)


def feed(page_, seconds, **kwargs):
    """Tick the page's guide every 20 ms with a fresh observation for ``seconds``."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        page_._observation = obs_now(**kwargs)
        page_._guide_tick()
        time.sleep(0.02)


def test_the_guide_starts_the_recording_by_itself_after_the_hold_and_stops_when_the_hand_is_back(tmp_path, qapp,
                                                                                              monkeypatch):
    monkeypatch.setattr(g, "FRONT_MIN_SECONDS", 0.2)
    monkeypatch.setattr(g, "FRONT_HOLD_SECONDS", 0.1)
    widget = make_page(tmp_path)
    try:
        widget._guide.hold_seconds = 0.4
        widget._guide.step_min_seconds = 0.2
        widget._guide.step_hold_seconds = 0.1
        widget._guide.rest_seconds = 0.0
        connect(widget)
        assert widget._guide_active()  # always on: there is no switch for it
        assert not hasattr(widget, "guide_check")
        feed(widget, 0.2)
        assert widget._controller.calls == [] and widget._overlay.mode == "guide" and widget._overlay.visible
        assert widget._overlay.state.phase == g.PHASE_HOLD and widget._overlay.state.countdown is not None
        feed(widget, 0.5)
        assert widget._controller.calls[-1] == ("start", "calibration", "calibration")  # nobody pressed the button
        assert widget._phase == "starting"
        widget._controller.take_started.emit("calibration", {"locked": True, "start": None, "latency": 0.1})
        for direction in g.STEP_DIRECTIONS:
            assert widget._overlay.state.step == g.STEP_DIRECTIONS.index(direction) or widget._phase != "recording"
            feed(widget, 0.5, tilt=30, direction=g.STEP_ANGLES[direction])
        assert widget._guide.phase == g.PHASE_FRONT and widget._phase == "recording"   # the fourth is done: not yet
        assert widget._controller.calls[-1][:2] == ("start", "calibration")
        feed(widget, 0.6)                                                           # the hand is back, palm to the camera
        assert widget._controller.calls[-1][:2] == ("stop", "calibration")      # ... and stopped by itself
        assert widget._phase == "stopping" and widget._guide.phase == g.PHASE_DONE
    finally:
        close_page(widget)


def test_the_wrong_tilt_does_not_stop_the_recording(tmp_path, qapp):
    widget = make_page(tmp_path)
    try:
        widget._guide.hold_seconds, widget._guide.step_min_seconds = 0.2, 0.1
        connect(widget)
        feed(widget, 0.5)
        widget._controller.take_started.emit("calibration", {"locked": True, "start": None, "latency": 0.1})
        feed(widget, 1.0, tilt=30, direction=g.STEP_ANGLES["left"])  # the guide asks for "top"
        assert widget._phase == "recording" and widget._overlay.state.step == 0
    finally:
        close_page(widget)


def test_the_button_starts_the_steps_at_once_when_pressed_during_the_hold(tmp_path, qapp):
    widget = make_page(tmp_path)
    try:
        connect(widget)
        feed(widget, 0.2)
        widget._on_record_clicked()
        assert widget._controller.calls[-1] == ("start", "calibration", "calibration")
        assert widget._guide.phase == g.PHASE_STEPS and widget._guide.reference is not None
    finally:
        close_page(widget)


def test_the_guide_is_reset_when_the_take_fails_or_is_saved(tmp_path, qapp):
    widget = make_page(tmp_path)
    try:
        widget._guide.hold_seconds = 0.1
        connect(widget)
        feed(widget, 0.4)
        assert widget._guide.phase == g.PHASE_STEPS
        widget._controller.take_failed.emit("calibration", "The recording could not be started. Is the phone connected?")
        assert widget._guide.phase == g.PHASE_WAIT
    finally:
        close_page(widget)


def test_when_the_guide_cannot_run_the_live_view_says_so_and_a_big_instruction_is_shown(page):
    page._hand_factory = None
    connect(page)
    assert not page._guide_active()
    page._guide_tick()
    assert page._overlay.mode == "prompt" and page._overlay.visible
    assert page._overlay.state.message == "The hand guide is not working"
    assert "MediaPipe" in page._overlay.state.detail
    page._phase = "recording"
    page._started_at = time.time() - 3
    assert page._prompt()[0] == "Spin the plate: tilt the hand and go round" and page._prompt()[3] is True


def test_the_instructions_follow_the_step(page):
    page.check_board.setChecked(True)
    connect(page)
    assert page._prompt()[0] == "Show the checkerboard to the camera"
    page._on_board_found(True)
    assert page._prompt()[:3] == ("Checkerboard found", "Press Start checkerboard recording", "ok")
    page._focal, page._board_focal = 880.0, 870.0
    page._refresh()
    assert page._prompt()[0] == "Press Start work recording when you are ready"
    page._phase = "calibrating"
    assert page._prompt()[0] == "Estimating the focal length ..."


def test_nothing_is_drawn_before_there_is_a_picture_source(page):
    assert page._prompt() is None and not page._overlay.visible


def test_the_guide_says_that_mediapipe_is_missing_instead_of_being_a_quiet_option(tmp_path, qapp, monkeypatch):
    monkeypatch.setattr(capture_page.handtrack, "available", lambda: False)
    widget = CapturePage(AppSettings(tmp_path / "settings.ini"), lambda: tmp_path, controller_factory=FakeController,
                         camera_factory=FakeCamera, estimator=FakeEstimator())
    try:
        connect(widget)
        widget._guide_tick()
        assert widget._prompt()[0] == "The hand guide is not working" and "MediaPipe" in widget._prompt()[1]
        assert widget.record_button.isEnabled() and not widget._guide_active()  # recording by hand still works
    finally:
        close_page(widget)


def test_live_pictures_are_given_to_the_hand_worker_only_while_the_guide_is_shown(tmp_path, qapp):
    from PySide6.QtGui import QColor, QImage

    widget = make_page(tmp_path)
    try:
        image = QImage(64, 36, QImage.Format.Format_RGB888)
        image.fill(QColor("gray"))
        widget.live.show_image(image)       # no source ready: nothing is looked at
        assert widget._hand_worker is None
        connect(widget)
        widget.live.show_image(image)
        assert isinstance(widget._hand_worker, HandWorker)
        widget.live.show_image(image)
        assert widget._board_worker is None  # the board is only searched for in the checkerboard step
    finally:
        close_page(widget)


def test_the_board_worker_runs_only_in_the_checkerboard_step(tmp_path, qapp):
    from PySide6.QtGui import QColor, QImage

    widget = make_page(tmp_path, board_finder=lambda rgb: True)
    try:
        widget.check_board.setChecked(True)
        connect(widget)
        image = QImage(64, 36, QImage.Format.Format_RGB888)
        image.fill(QColor("gray"))
        widget.live.show_image(image)
        assert widget._board_worker is not None
        assert wait_until(lambda: (widget.live.show_image(image) or True) and widget._board_found)
    finally:
        close_page(widget)


VIDEO = Path(__file__).resolve().parents[2] / "data" / "s02_20261117_webcam_1x_1080p" / "hand_circle_01.mp4"


@pytest.mark.skipif(not VIDEO.is_file(), reason="recorded hand video not available")
def test_real_tracker_and_real_pictures_drive_the_guide_through_the_whole_page(tmp_path, qapp):
    """Recorded pictures of a hand (first seconds: the hand held still, palm to the camera) go through the live view,
    the hand worker thread with MediaPipe, the guide and the page: the hold counts down and the recording starts
    by itself, nobody presses a button."""
    pytest.importorskip("mediapipe")
    cv2 = pytest.importorskip("cv2")
    from PySide6.QtGui import QImage
    from calibfreehands.capture.handtrack import HandTracker

    widget = make_page(tmp_path, hand_tracker_factory=HandTracker)
    try:
        widget._guide.hold_seconds = 1.5
        widget.source_combo.setCurrentIndex(widget.source_combo.findData("camera"))
        widget._webcam.cameras_found.emit(["Cam A"])
        widget._webcam.camera_state.emit(True, "1920x1080 · 30 fps")
        assert widget._guide_active()
        capture = cv2.VideoCapture(str(VIDEO))
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        started, shown, countdown_seen = time.monotonic(), 0, False
        while time.monotonic() - started < 9.0 and ("start", "calibration", "calibration") not in widget._webcam.calls:
            ok, frame = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2RGB)
            widget.live.show_image(QImage(rgb.data, 640, 360, 640 * 3, QImage.Format.Format_RGB888).copy())
            shown += 1
            QCoreApplication.processEvents()
            countdown_seen = countdown_seen or widget._overlay.state.countdown is not None
            time.sleep(max(0.0, started + shown / fps - time.monotonic()))  # in real time, like a camera
        capture.release()
        assert ("start", "calibration", "calibration") in widget._webcam.calls, widget._overlay.state
        assert countdown_seen and widget._observation is not None
        assert widget._guide.reference is not None  # the still pose of this hand was taken during the hold
    finally:
        close_page(widget)


# ---- shell ---------------------------------------------------------------------------------------------------------
def make_shell(tmp_path):
    from calibfreehands.app.shell import AppShell

    return AppShell(AppSettings(tmp_path / "settings.ini"), controller_factory=FakeController,
                    camera_factory=FakeCamera)


def close_shell(shell):
    shell.capture._clock.stop()
    shell.capture._guide_clock.stop()
    shell.close()


def test_shell_hands_the_work_video_to_the_process_page_with_one_row_per_focal(tmp_path, monkeypatch, qapp):
    shell = make_shell(tmp_path)
    started = []
    monkeypatch.setattr(shell.processing, "start_processing",
                        lambda: (started.append(True), setattr(shell.processing, "_processing", True)))
    video = tmp_path / "work_01.mp4"
    video.touch()
    shell.process_work_video(str(video), [("Hand calibration", 880.58), ("Checkerboard", 870.0), ("AnyCalib", 900.0),
                                          ("GeoCalib", 910.0)])

    rows = shell.processing.configuration_rows
    assert started == [True] and shell.tabs.currentWidget() is shell.capture  # the window stays on the capture page
    configs = [row.configuration() for row in rows]
    assert [c.name for c in configs] == ["Hand calibration", "Checkerboard", "AnyCalib", "GeoCalib"]
    assert {c.calibration_model_id for c in configs} == {"checkerboard_reference"}
    assert [c.reference_focal_px for c in configs] == pytest.approx([880.58, 870.0, 900.0, 910.0])
    assert [shell.processing._queue_path(shell.processing.queue.item(i)) for i in range(shell.processing.queue.count())] \
        == [video.resolve()]
    close_shell(shell)


def test_shell_still_accepts_a_single_focal_length(tmp_path, monkeypatch, qapp):
    shell = make_shell(tmp_path)
    monkeypatch.setattr(shell.processing, "start_processing", lambda: None)
    video = tmp_path / "w.mp4"
    video.touch()
    shell.process_work_video(str(video), 880.58)
    assert [row.configuration().reference_focal_px for row in shell.processing.configuration_rows] == [880.58]
    close_shell(shell)


def test_shell_does_not_start_a_second_run_while_processing(tmp_path, monkeypatch, qapp):
    shell = make_shell(tmp_path)
    shell.processing._processing = True
    monkeypatch.setattr(shell.processing, "start_processing", lambda: pytest.fail("must not start"))
    shell.process_work_video(str(tmp_path / "w.mp4"), [("Hand calibration", 900.0)])
    assert "still running" in shell.capture.message.text()
    shell.processing._processing = False
    close_shell(shell)


def test_the_capture_page_shows_the_loading_bar_while_the_process_page_runs(tmp_path, monkeypatch, qapp):
    shell = make_shell(tmp_path)
    try:
        monkeypatch.setattr(shell.processing, "start_processing", lambda: setattr(shell.processing, "_processing", True))
        video = tmp_path / "w.mp4"
        video.touch()
        shell.process_work_video(str(video), [("Hand calibration", 900.0)])
        capture = shell.capture
        assert shell.tabs.currentWidget() is capture
        assert capture._phase == "processing" and capture.progress_percent == 0.0
        assert not capture.record_button.isEnabled()  # no new recording while the run is going
        assert capture._prompt()[0] == "Processing the work video ..."

        shell.processing.processing_progress.emit(52, "Reconstructing raw poses (wilor_original)")
        assert capture.progress_percent == 52 and capture.progress_text == "Reconstructing the hand with WiLoR"
        assert "wilor_original" not in capture._prompt()[1]  # no model ids on this screen
        shell.processing.processing_progress.emit(40, "Creating preview (x)")
        assert capture.progress_percent == 52  # never backwards
        assert capture.progress_text == "Creating the preview"

        shell.processing.processing_finished.emit(True, "Completed")
        assert capture._phase == "idle" and capture.progress_percent is None
        assert capture.card.isHidden() and capture.record_button.isEnabled() is capture._source_ready()
    finally:
        close_shell(shell)


def test_the_capture_page_says_when_the_processing_failed_or_did_not_start(tmp_path, monkeypatch, qapp):
    shell = make_shell(tmp_path)
    try:
        video = tmp_path / "w.mp4"
        video.touch()
        monkeypatch.setattr(shell.processing, "start_processing", lambda: None)  # nothing starts (e.g. cancelled)
        shell.process_work_video(str(video), [("Hand calibration", 900.0)])
        assert shell.capture._phase == "idle" and "did not start" in shell.capture.message.text()

        monkeypatch.setattr(shell.processing, "start_processing", lambda: setattr(shell.processing, "_processing", True))
        shell.process_work_video(str(video), [("Hand calibration", 900.0)])
        shell.processing.processing_finished.emit(False, "Failed: out of memory")
        assert shell.capture._phase == "idle" and "out of memory" in shell.capture.message.text()
        assert shell.capture.card.property("state") == "error"
    finally:
        close_shell(shell)


def test_the_process_page_reports_its_progress_and_end_to_the_capture_page(tmp_path, qapp):
    from types import SimpleNamespace

    from calibfreehands.pipeline.worker import JobState, JobUpdate

    shell = make_shell(tmp_path)
    try:
        page = shell.processing
        seen, ended = [], []
        page.processing_progress.connect(lambda percent, stage: seen.append((percent, stage)))
        page.processing_finished.connect(lambda ok, text: ended.append((ok, text)))
        page._on_job_update(JobUpdate(JobState.PROCESSING, 0.5, 50, 100, 0,
                                      "1/1 clip.mp4: Reconstructing raw poses (wilor_original)"))
        assert seen == [(52, "Reconstructing raw poses (wilor_original)")]  # no queue position, no file name
        page._job_thread = SimpleNamespace(job=SimpleNamespace(state=JobState.FAILED, result=None))
        page._on_job_finished()
        assert ended == [(False, "Failed")]
    finally:
        close_shell(shell)


def test_the_process_page_has_a_progress_bar_with_percentages(tmp_path, qapp):
    from calibfreehands.app.main import overall_percent

    shell = make_shell(tmp_path)
    try:
        bar = shell.processing.progress_bar
        assert bar.minimum() == 0 and bar.maximum() == 100 and bar.value() == 0
        assert overall_percent("Reconstructing raw poses (wilor_original)", 0, 100) == pytest.approx(15.0)
        assert overall_percent("Reconstructing raw poses (wilor_original)", 50, 100) == pytest.approx(52.5)
        assert overall_percent("Saving comparison results", 4, 4) == pytest.approx(100.0)
        assert overall_percent("2/4 clip.mp4: Reconstructing raw poses (wilor_original)", 100, 100) == \
            pytest.approx(100 * (1 + 0.90) / 4)
        assert overall_percent("something new", 1, 2) is None
        # the bar follows the reports and never goes back
        from calibfreehands.pipeline.worker import JobState, JobUpdate
        update = lambda stage, c, t: shell.processing._on_job_update(JobUpdate(JobState.PROCESSING, c / t, c, t, 0, stage))
        update("1/1 clip.mp4: Reconstructing raw poses (wilor_original)", 50, 100)
        assert bar.value() == 52
        update("1/1 clip.mp4: Reading video", 1, 1)
        assert bar.value() == 52
    finally:
        close_shell(shell)


# ---- the PC camera as the source -------------------------------------------------------------------------------
CAMERA_INFO = {"locked": True, "lock": {"focus": True, "exposure": True}, "source": "camera", "start": None,
               "latency": 0.1}


def choose_camera(page_, names=("Cam A", "Cam B")):
    page_.source_combo.setCurrentIndex(page_.source_combo.findData("camera"))
    page_._webcam.cameras_found.emit(list(names))


def test_pc_camera_source_opens_the_first_camera_and_enables_recording(page):
    connect(page)  # the phone is connected too: the record button must follow the chosen source
    choose_camera(page)
    camera = page._webcam
    assert camera.calls[:2] == ["refresh", ("open", "Cam A")]
    assert page.camera_panel.isVisibleTo(page) and page.camera_combo.count() == 2
    assert page.stream_chip.caption.text() == "CAMERA" and page.stream_chip.value.text() == "OPENING"
    assert not page.record_button.isEnabled()

    camera.camera_state.emit(True, "1920x1080 · 30 fps")
    assert page.stream_chip.value.text() == "READY" and page.record_button.isEnabled()
    assert "PC camera is ready (1920x1080 · 30 fps)." in page.message.text()
    assert not page.qr_button.isEnabled()
    saved = AppSettings(page._settings._settings.fileName())
    assert saved.get("capture_source") == "camera" and saved.get("pc_camera") == "Cam A"


def test_the_phone_is_not_touched_while_the_pc_camera_is_the_source(page):
    choose_camera(page)
    page._webcam.camera_state.emit(True, "1920x1080 · 30 fps")
    page._on_record_clicked()
    assert page._webcam.calls[-1] == ("start", "calibration", "calibration") and page._controller.calls == []
    page._webcam.take_started.emit("calibration", CAMERA_INFO)
    assert "locked on the camera" in page.message.text() and "phone" not in page.message.text()
    assert page.rec_chip.value.text() == "REC"
    page._on_record_clicked()
    assert page._webcam.calls[-1] == ("stop", "calibration", "s1", "calibration")
    assert page._controller.calls == []


def test_the_lock_message_names_white_balance_when_it_was_locked_too(page):
    choose_camera(page)
    page._webcam.camera_state.emit(True, "1920x1080 · 30 fps")
    page._on_record_clicked()
    lock = {"focus": True, "exposure": True, "white_balance": True}
    page._webcam.take_started.emit("calibration", {**CAMERA_INFO, "lock": lock})
    assert "Exposure, focus and white balance are locked on the camera." in page.message.text()
    page._phase = "idle"
    page._on_record_clicked()  # a camera without a white-balance control: focus and exposure still count
    page._webcam.take_started.emit("calibration", {**CAMERA_INFO, "lock": {**lock, "white_balance": False}})
    assert "Exposure and focus are locked on the camera." in page.message.text()


def test_a_camera_that_refuses_the_lock_is_said_so(page):
    choose_camera(page)
    page._webcam.camera_state.emit(True, "1920x1080 · 30 fps")
    page._on_record_clicked()
    page._webcam.take_started.emit("calibration", {**CAMERA_INFO, "locked": False})
    assert "did not accept the exposure/focus lock" in page.message.text()
    page._phase = "idle"
    page._on_record_clicked()
    page._webcam.take_started.emit("calibration", {**CAMERA_INFO, "locked": None})
    assert "lock" not in page.message.text().replace("recording", "")  # lock switched off: nothing to report


def test_pictures_of_the_camera_reach_the_live_view_and_the_phone_does_not_overwrite_them(page):
    from PySide6.QtGui import QColor, QImage

    choose_camera(page)
    image = QImage(64, 36, QImage.Format.Format_RGB888)
    image.fill(QColor("red"))
    page._webcam.image = image
    page._webcam.frame_ready.emit()
    assert page.live._has_picture and not page.live.pixmap().isNull()
    connect(page)  # a phone status arrives: the live view keeps showing the camera
    connect(page, stream=False)
    assert page.live._has_picture and not page.live.pixmap().isNull()


def test_changing_the_source_or_the_camera_forgets_the_focal_lengths_and_says_why(page):
    page._focal = 880.0
    page._extras = {"anycalib": 900.0}
    page._refresh()
    choose_camera(page)
    assert page.focal_px is None and page._extras == {} and "calibration" in page.record_button.text()
    page._webcam.camera_state.emit(True, "1920x1080 · 30 fps")
    assert "belongs to one camera" in page.message.text()

    page._focal = 900.0  # HandCalib has found one for Cam A; another camera has another lens
    page.camera_combo.setCurrentIndex(1)
    assert page.focal_px is None and page._webcam.calls[-1] == ("open", "Cam B")


def test_the_chosen_methods_survive_a_change_of_camera(page):
    page.check_board.setChecked(True)
    choose_camera(page)
    page.source_combo.setCurrentIndex(page.source_combo.findData("phone"))
    assert page.check_board.isChecked() and page.check_hand.isChecked()


def test_no_camera_found_is_explained(page):
    choose_camera(page, names=())
    assert page.live.text() == "No PC camera was found."
    assert "Connect a webcam" in page.message.text() and page.card.property("state") == "error"
    assert page.camera_combo.count() == 1 and not page.camera_combo.isEnabled()
    assert not page.record_button.isEnabled()
    page.camera_refresh.click()
    assert page._webcam.calls.count("refresh") == 2


def test_refresh_does_not_reopen_the_camera_that_is_running(page):
    choose_camera(page)
    page._webcam.camera_state.emit(True, "1920x1080 · 30 fps")
    page._webcam.cameras_found.emit(["Cam A", "Cam B"])  # same list again
    assert page._webcam.calls.count(("open", "Cam A")) == 1
    page._webcam.cameras_found.emit(["Cam B"])  # Cam A was unplugged: the box changes, the next camera opens
    assert page._webcam.calls[-1] == ("open", "Cam B")


def test_a_failing_camera_ends_the_take_and_tells_the_reason(page):
    choose_camera(page)
    camera = page._webcam
    camera.camera_state.emit(True, "1920x1080 · 30 fps")
    page._on_record_clicked()
    camera.take_started.emit("calibration", CAMERA_INFO)
    camera.camera_state.emit(False, "The camera stopped delivering pictures.")
    assert page._phase == "idle" and page.stream_chip.value.text() == "NOT OPEN"
    assert page.message.text() == "The camera stopped delivering pictures." and page.card.property("state") == "error"
    assert not page.record_button.isEnabled()


def test_the_source_cannot_be_changed_while_a_take_runs(page):
    choose_camera(page)
    page._webcam.camera_state.emit(True, "1920x1080 · 30 fps")
    page._on_record_clicked()
    page._webcam.take_started.emit("calibration", CAMERA_INFO)
    assert not page.source_combo.isEnabled() and not page.camera_combo.isEnabled()
    assert not page.camera_refresh.isEnabled() and not page.check_board.isEnabled()


def test_a_saved_pc_camera_source_starts_the_camera_not_the_phone_receiver(tmp_path, qapp):
    settings = AppSettings(tmp_path / "settings.ini")
    settings.set("capture_source", "camera")
    widget = make_page(tmp_path, settings=settings)
    try:
        widget.start()
        assert widget._webcam.calls == ["refresh"] and widget._controller.calls == []
        widget.source_combo.setCurrentIndex(widget.source_combo.findData("phone"))  # back to the phone
        assert widget._controller.calls == ["begin"] and "close" in widget._webcam.calls
        assert widget.stream_chip.caption.text() == "STREAM"
    finally:
        close_page(widget)


def test_closing_the_window_during_a_pc_camera_take_keeps_the_take(page):
    choose_camera(page)
    page._webcam.camera_state.emit(True, "1920x1080 · 30 fps")
    page._on_record_clicked()
    page._webcam.take_started.emit("calibration", CAMERA_INFO)
    page.shutdown()
    assert ("abort", "s1", "calibration_interrupted") in page._webcam.calls and page._webcam.calls[-1] == "shutdown"


def test_without_pc_camera_support_the_phone_stays_the_only_source(tmp_path, qapp):
    def broken(_parent):
        raise RuntimeError("no camera support")

    widget = CapturePage(AppSettings(tmp_path / "settings.ini"), lambda: tmp_path, controller_factory=FakeController,
                         camera_factory=broken, estimator=FakeEstimator())
    assert not widget.source_combo.isEnabled() and widget._webcam is None
    connect_page = widget._controller.status
    connect_page.emit({"api": True, "stream": True, "record": False})
    assert widget.record_button.isEnabled()
    close_page(widget)


def test_capture_page_explains_a_missing_receiver_instead_of_crashing(tmp_path, qapp):
    def broken(_parent):
        raise ImportError("The PC receiver folder was not found")

    widget = CapturePage(AppSettings(tmp_path / "settings.ini"), lambda: tmp_path, controller_factory=broken)
    assert "not available" in widget.message.text() and not widget.record_button.isEnabled()
    close_page(widget)
