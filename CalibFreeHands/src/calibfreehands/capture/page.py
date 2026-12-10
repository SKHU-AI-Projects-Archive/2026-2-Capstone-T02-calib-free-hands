"""The capture page: live camera picture, the calibration videos, the work video, focal lengths, hand-over.

Calibration methods (any of them, several at once):

  * Checkerboard  - a video of the 8x8 checkerboard; HandCalib's ``calibrator.py`` in checkerboard mode reads the
                    focal length from it (the board is searched in every third picture);
  * Hand          - the plate-spinning video of the right hand (see ``guide.py``: with MediaPipe the program shows
                    the guide, starts the recording by itself when the hand has been still for 3 s, checks the four
                    tilt directions and stops at the end); HandCalib's ``calibrator.py`` in hand mode reads the focal.

Whatever is chosen, AnyCalib and GeoCalib are run on the same picture material (the hand video; when the hand is
not a chosen method, the work video) and their focal lengths are carried along: the processing page then shows the
result of every focal length next to the others.

Flow: [checkerboard video] -> [hand video] -> estimates (progress shown) -> work video -> processing page
(``process_requested`` with the list of (name, focal)).

The pictures come either from the phone (QR code, SRT) or from the PC's own camera (``webcam.py``). A focal length
belongs to one camera, so changing the source or the camera forgets the ones found.
"""

from __future__ import annotations

import re
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QThread, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from calibfreehands.app.i18n import tr
from calibfreehands.app.theme import current_palette
from calibfreehands.calibration.video_focal import FocalEstimateError, estimate_video_focal, sample_pictures
from calibfreehands.handcalib import HandCalibError, estimate_focal
from calibfreehands.handcalib.runner import repo_root

from . import guide as guide_logic
from . import handtrack
from .boardtrack import BoardWorker
from .guide_view import GuideBanner, GuideOverlay
from .history import History
from .history_view import HistoryView
from .live import LiveView

SOURCE_PHONE, SOURCE_CAMERA = "phone", "camera"            # where the pictures come from
ROLE_BOARD, ROLE_HAND, ROLE_WORK = "checkerboard", "calibration", "work"   # the three kinds of take
LEARNED = ("anycalib", "geocalib")                          # calibrators that always run next to the chosen ones
LABELS = {"checkerboard": "Checkerboard", "hand": "Hand calibration", "anycalib": "AnyCalib", "geocalib": "GeoCalib"}
FOCAL_NOTICE = "The focal length belongs to one camera: record a new calibration video with this one."
BOARD_FILE = ("HandCalib", "benchmark", "checkerboard_8x8.html")   # the board to show on a screen (full screen button)
PROCESSING_MESSAGE = "Processing the work video ..."
# The stages of the processing run (see app/main.py STAGE_SHARES) in plain words for the loading bar here.
PROCESS_STAGES = (
    ("Preparing media", "Preparing the video"), ("Hashing source media", "Preparing the video"),
    ("Reading video", "Preparing the video"), ("Estimating focal", "Checking the focal lengths"),
    ("Reconstructing raw poses", "Reconstructing the hand with WiLoR"), ("Creating preview", "Creating the preview"),
    ("Saving comparison results", "Saving the results"),
)


def process_stage_text(stage: str) -> str:
    """What the loading bar says for a stage of the processing run (no model ids, no file names)."""
    for name, text in PROCESS_STAGES:
        if stage.startswith(name):
            return text
    return PROCESSING_MESSAGE


def one_line_summary(report: str) -> str:
    """'600 frames · 20.0 s · 0 gaps' from the verify report (no file paths on screen)."""
    frames = re.findall(r"^frames\s*:\s*(\d+)", report, re.M)
    if not frames:
        return "The recording could not be checked."
    duration = sum(float(x) for x in re.findall(r"^duration\s*:\s*([\d.]+)", report, re.M))
    gaps = sum(int(x) for x in re.findall(r"\):\s*(\d+), estimated dropped frames", report))
    return f"{sum(int(x) for x in frames)} frames  ·  {duration:.1f} s  ·  {gaps} gaps"


def safe_name(name: str, fallback: str = "session") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._")
    return cleaned or fallback


class ChipRow(QWidget):
    """dot + caption on the left, value on the right (same as the phone app and the former PC window)."""

    def __init__(self, caption: str) -> None:
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 2, 0, 2)
        self.dot = QLabel("●")
        self.caption = QLabel(caption)
        self.caption.setProperty("role", "caption")
        self.value = QLabel("")
        self.value.setProperty("role", "mono")
        row.addWidget(self.dot)
        row.addWidget(self.caption)
        row.addStretch(1)
        row.addWidget(self.value)
        self.set("idle", "")

    def set(self, color_name: str, text: str, dot: str = "●") -> None:
        color = getattr(current_palette(), color_name)
        self.dot.setText(dot)
        self.dot.setStyleSheet(f"color: {color}; background: transparent;")
        self.value.setText(tr(text))
        self.value.setStyleSheet(f"color: {color}; font-weight: 700; background: transparent;")


class _CalibrationJob(QThread):
    """Runs the focal length estimates one after the other: ``tasks`` is a list of (name, video) with name one of
    "checkerboard", "hand" (HandCalib in its own Python) or "anycalib", "geocalib" (learned, in this process).
    One task failing does not stop the others."""

    progress = Signal(str, int, int)   # task, current, total
    done = Signal(str, float)          # task, focal in px
    failed = Signal(str, str)          # task, message for the user

    def __init__(self, tasks: list[tuple[str, Path]], python: str, estimator: Callable | None = None) -> None:
        super().__init__()
        self.tasks = [(name, Path(video)) for name, video in tasks]
        self._python = python
        self._estimator = estimator  # tests: (name, video, progress, cancelled) -> focal

    def _estimate(self, name: str, video: Path) -> float:
        progress = lambda current, total: self.progress.emit(name, current, total)  # noqa: E731
        if self._estimator is not None:
            return float(self._estimator(name, video, progress, self.isInterruptionRequested))
        if name in ("checkerboard", "hand"):
            return estimate_focal(video, python=self._python or None, target=name,
                                  progress=lambda _stage, current, total: progress(current, total),
                                  cancelled=self.isInterruptionRequested).focal_px
        return estimate_video_focal(name, sample_pictures(video), progress=progress,
                                    cancelled=self.isInterruptionRequested).focal_px

    def run(self) -> None:
        for name, video in self.tasks:
            if self.isInterruptionRequested():
                return
            try:
                focal = self._estimate(name, video)
            except InterruptedError:
                return
            except (HandCalibError, FocalEstimateError) as exc:
                self.failed.emit(name, str(exc))
            except Exception as exc:  # noqa: BLE001
                self.failed.emit(name, f"{LABELS[name]} failed ({type(exc).__name__}).")
            else:
                self.done.emit(name, focal)


class CapturePage(QWidget):
    # work video, [(name, focal in px), ...] - the focal lengths the processing page compares
    process_requested = Signal(str, object)

    def __init__(self, settings, output_dir: Callable[[], Path], controller_factory=None, camera_factory=None,
                 estimator: Callable | None = None, hand_tracker_factory: Callable | None = None,
                 board_finder: Callable | None = None, remote=None, parent=None) -> None:
        super().__init__(parent)
        # ``remote``: the client of a processing server. With it the focal length estimates run on the server
        # (the estimator hook is its ``estimate``) and the window shows the server's state.
        self._remote = remote
        if remote is not None and estimator is None:
            estimator = remote.estimate
        self._settings = settings
        self._output_dir = output_dir
        self._controller = None
        self._controller_error: str | None = None
        self._webcam = None
        self._receiver_started = False
        self._cameras: list[str] = []
        self._camera_ok = self._camera_opening = False
        self._open_camera_name = ""
        self._notice = ""  # said once with the next status message (the focal length was forgotten)
        self._phase = "idle"  # idle | starting | recording | stopping | calibrating | processing (WiLoR runs)
        self._role = ROLE_HAND
        self._focal: float | None = None          # HandCalib's focal (hand video)
        self._board_focal: float | None = None    # the checkerboard's focal
        self._extras: dict[str, float] = {}       # AnyCalib / GeoCalib
        self._extras_from = ""                    # "hand" or "work": the video they were computed on
        self._task_text: dict[str, tuple[str, str]] = {}   # task -> (color, text) for the rows
        self._job_tasks: set[str] = set()          # the tasks of the estimate that is running (empty: none)
        self._videos: dict[str, Path] = {}        # calibration videos of this session (by role)
        self._api_ok = self._stream_ok = False
        self._started_at: float | None = None
        self._job: _CalibrationJob | None = None
        self._job_total = 0
        self._job_done = 0
        self._job_messages: list[tuple[str, bool]] = []
        self._pending_emit: tuple[str, str, list] | None = None   # (video, summary, items) waiting for the estimates
        self.progress_percent: float | None = None   # the estimates' loading bar, drawn on the live view (None: none)
        self.progress_text = ""                      # what is being estimated now
        self._estimator = estimator
        self._qr = None
        self.session_dir: Path | None = None
        self._session_auto = ""    # date_time of a session that was not given a name
        self._session_used = ""    # folder name the session's files are in
        self._history_cache: tuple[Path, History] | None = None
        self._say_parts: tuple = ()
        self._say_error = False
        self.last_work_video: Path | None = None
        # the shooting guide
        self._guide = guide_logic.GuideSession()
        self._overlay = GuideOverlay()
        self._observation = None
        self._board_found = False
        self._hand_worker = None
        self._board_worker: BoardWorker | None = None
        self._board_finder = board_finder
        if hand_tracker_factory is None and handtrack.available():
            hand_tracker_factory = handtrack.HandTracker
        self._hand_factory = hand_tracker_factory

        try:
            from .controller import CaptureController
            self._controller = (controller_factory or CaptureController)(self)
        except Exception as exc:  # noqa: BLE001 - the page then explains what is missing instead of crashing
            self._controller_error = f"The capture page is not available: {exc}"
        try:
            if camera_factory is None:
                from .webcam import WebcamController
                camera_factory = WebcamController
            self._webcam = camera_factory(self)
        except Exception:  # noqa: BLE001 - the phone still works without the PC camera
            self._webcam = None

        self._build()
        self._load_settings()
        if self._webcam is not None:
            w = self._webcam
            w.cameras_found.connect(self._on_cameras)
            w.camera_state.connect(self._on_camera_state)
            w.frame_ready.connect(self._on_camera_frame)
            w.take_started.connect(self._on_take_started)
            w.take_saved.connect(self._on_take_saved)
            w.take_failed.connect(self._on_take_failed)
        if self._controller is not None:
            c = self._controller
            c.status.connect(self._on_status)
            c.receiver_state.connect(self._on_receiver)
            c.take_started.connect(self._on_take_started)
            c.take_saved.connect(self._on_take_saved)
            c.take_failed.connect(self._on_take_failed)
        else:
            self._say(self._controller_error or "", error=True)
        self.live.set_overlay(self._overlay)
        self.live.frame_shown.connect(self._on_live_frame)
        self._clock = QTimer(self)
        self._clock.setInterval(200)
        self._clock.timeout.connect(self._tick)
        self._clock.start()
        self._guide_clock = QTimer(self)  # the guide hand glides and the countdown runs: 25 times a second
        self._guide_clock.setInterval(40)
        self._guide_clock.timeout.connect(self._guide_tick)
        self._guide_clock.start()
        self._refresh()
        self._refresh_history()
        self.server_info: dict | None = None
        if self._remote is not None:
            self._start_server_monitor()

    # ---- layout -----------------------------------------------------------------------------------------------
    def _build(self) -> None:
        outer = QHBoxLayout(self)
        outer.setContentsMargins(22, 18, 22, 18)
        outer.setSpacing(18)

        left = QVBoxLayout()
        caption = QLabel("LIVE VIEW")
        caption.setProperty("role", "caption")
        left.addWidget(caption)
        s = self._controller.settings if self._controller else {"rtsp_port": 8554, "stream_path": "cam"}
        self.live = LiveView(s["rtsp_port"], s["stream_path"], bool(s.get("live_view", True)))
        left.addWidget(self.live)
        self.guide_banner = GuideBanner(self._overlay)   # the instruction of the guide: under the picture, not over it
        left.addWidget(self.guide_banner)
        left.addStretch(1)
        outer.addLayout(left, 9)   # the live view gets what the controls and the list leave

        divider = QFrame()
        divider.setProperty("role", "divider")
        divider.setFixedWidth(1)
        outer.addWidget(divider)

        # the controls: a column that scrolls when the window is small
        controls = QWidget()
        right = QVBoxLayout(controls)
        right.setContentsMargins(0, 0, 8, 0)
        right.setSpacing(10)
        title = QLabel("Calib-free-hands")
        title.setProperty("role", "title")
        sub = QLabel("Capture")
        sub.setProperty("role", "dim")
        right.addWidget(title)
        right.addWidget(sub)

        chips = QFrame()
        chips.setProperty("role", "card")
        chips_layout = QVBoxLayout(chips)
        self.stream_chip, self.rec_chip = ChipRow("STREAM"), ChipRow("RECORDING")
        chips_layout.addWidget(self.stream_chip)
        chips_layout.addWidget(self.rec_chip)
        self.server_chip = ChipRow("SERVER")   # only with a processing server (the client program)
        chips_layout.addWidget(self.server_chip)
        self.server_chip.setVisible(self._remote is not None)
        right.addWidget(chips)

        source_caption = QLabel("CAMERA SOURCE")
        source_caption.setProperty("role", "caption")
        right.addWidget(source_caption)
        self.source_combo = QComboBox()
        self.source_combo.addItem("Phone (QR)", SOURCE_PHONE)
        self.source_combo.addItem("PC camera", SOURCE_CAMERA)
        self.source_combo.setProperty("i18n_items", True)  # item texts are translated, the data values stay
        right.addWidget(self.source_combo)
        self.camera_panel = QWidget()  # the PC camera's own controls: shown only for that source
        camera_row = QHBoxLayout(self.camera_panel)
        camera_row.setContentsMargins(0, 0, 0, 0)
        self.camera_combo = QComboBox()  # camera names are shown as they are (not translated)
        self.camera_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.camera_refresh = QPushButton("Refresh")
        camera_row.addWidget(self.camera_combo, 1)
        camera_row.addWidget(self.camera_refresh)
        right.addWidget(self.camera_panel)

        method_caption = QLabel("CALIBRATION METHOD")
        method_caption.setProperty("role", "caption")
        right.addWidget(method_caption)
        self.check_board = QCheckBox("Checkerboard calibration")
        self.check_hand = QCheckBox("Hand calibration")
        self.board_button = QPushButton("Show the checkerboard")
        board_row = QHBoxLayout()
        board_row.addWidget(self.check_board)
        board_row.addStretch(1)
        board_row.addWidget(self.board_button)
        right.addLayout(board_row)
        right.addWidget(self.check_hand)
        self.compare_note = QLabel("AnyCalib and GeoCalib are always computed too, to compare.")
        self.compare_note.setProperty("role", "dim")
        self.compare_note.setWordWrap(True)
        right.addWidget(self.compare_note)

        steps = QFrame()
        steps.setProperty("role", "card")
        steps_layout = QVBoxLayout(steps)
        self.step_board = ChipRow("CHECKERBOARD VIDEO")
        self.step_calibration = ChipRow("HAND VIDEO")
        self.step_work = ChipRow("WORK VIDEO")
        # AnyCalib and GeoCalib have no row here: they run along and their focal lengths appear on the Process page
        for row in (self.step_board, self.step_calibration, self.step_work):
            steps_layout.addWidget(row)
        right.addWidget(steps)

        name_caption = QLabel("WORK NAME (optional: it becomes the folder name)")
        name_caption.setProperty("role", "caption")
        right.addWidget(name_caption)
        self.session_edit = QLineEdit("")
        self.session_edit.setPlaceholderText("empty: date and time")
        right.addWidget(self.session_edit)

        self.timer_label = QLabel("00:00:00")
        self.timer_label.setProperty("role", "timer")
        self.timer_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right.addWidget(self.timer_label)

        self.record_button = QPushButton("Start recording")
        self.record_button.setProperty("variant", "start")
        self.record_button.clicked.connect(self._on_record_clicked)
        right.addWidget(self.record_button)

        self.card = QFrame()
        self.card.setProperty("role", "card")
        card_layout = QVBoxLayout(self.card)
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setProperty("role", "mono")
        card_layout.addWidget(self.message)
        self.card.hide()  # only errors are shown in it (see _say)
        right.addWidget(self.card)

        self.auto_check = QCheckBox("Process automatically after the work video")
        self.auto_check.setChecked(True)
        right.addWidget(self.auto_check)

        buttons = QHBoxLayout()
        self.qr_button = QPushButton("Phone QR")
        self.qr_button.clicked.connect(self.open_qr)
        self.folder_button = QPushButton("Open folder")
        self.folder_button.clicked.connect(self._open_folder)
        self.recalibrate_button = QPushButton("Recalibrate")
        self.recalibrate_button.clicked.connect(self.recalibrate)
        buttons.addWidget(self.qr_button)
        buttons.addWidget(self.folder_button)
        buttons.addWidget(self.recalibrate_button)
        buttons.addStretch(1)
        right.addLayout(buttons)
        right.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(controls)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(400)
        outer.addWidget(scroll, 3)

        divider2 = QFrame()
        divider2.setProperty("role", "divider")
        divider2.setFixedWidth(1)
        outer.addWidget(divider2)

        # what was shot: the record, newest first
        history = QVBoxLayout()
        history_caption = QLabel("RECORDINGS")
        history_caption.setProperty("role", "caption")
        history.addWidget(history_caption)
        self.history_empty = QLabel("No recordings yet. The videos you shoot are listed here.")
        self.history_empty.setProperty("role", "dim")
        self.history_empty.setWordWrap(True)
        history.addWidget(self.history_empty)
        self.history_tree = HistoryView()  # like an Explorer window: name, date modified, type, size
        self.history_tree.play_requested.connect(self._play_video)
        self.history_tree.folder_requested.connect(self._open_path)
        history.addWidget(self.history_tree, 1)
        history_box = QWidget()
        history_box.setLayout(history)
        history_box.setMinimumWidth(540)
        history_box.setMaximumWidth(760)
        outer.addWidget(history_box, 5)

    # ---- settings ---------------------------------------------------------------------------------------------
    def _load_settings(self) -> None:
        board, hand = bool(self._settings.get("calib_board")), bool(self._settings.get("calib_hand"))
        self.check_board.setChecked(board)
        self.check_hand.setChecked(hand or not board)  # at least one method is always chosen
        self.check_board.toggled.connect(self._methods_changed)
        self.check_hand.toggled.connect(self._methods_changed)
        self.board_button.setVisible(self.check_board.isChecked())
        self.board_button.clicked.connect(self._show_board)
        saved = self._settings.get("capture_source")
        camera = saved == SOURCE_CAMERA and self._webcam is not None
        self.source_combo.setCurrentIndex(self.source_combo.findData(SOURCE_CAMERA if camera else SOURCE_PHONE))
        self.camera_panel.setVisible(camera)
        self.source_combo.currentIndexChanged.connect(self._on_capture_source_changed)
        self.camera_combo.currentIndexChanged.connect(self._on_camera_picked)
        self.camera_refresh.clicked.connect(self._on_refresh_cameras)
        if self._webcam is None:  # no PC camera support: the phone is the only source
            self.source_combo.setEnabled(False)

    def _methods_changed(self, *_args) -> None:
        if not self.check_board.isChecked() and not self.check_hand.isChecked():
            # never none: the toggle that was just switched off is switched on again
            sender = self.sender()
            blocked = sender.blockSignals(True) if sender is not None else False
            (sender or self.check_hand).setChecked(True)
            if sender is not None:
                sender.blockSignals(blocked)
        self._settings.set("calib_board", self.check_board.isChecked())
        self._settings.set("calib_hand", self.check_hand.isChecked())
        self._settings.sync()
        self.board_button.setVisible(self.check_board.isChecked())
        self._reset_guide()
        self._refresh()

    def _show_board(self) -> None:
        """The checkerboard on a screen: the board page of HandCalib (it has a full-screen button)."""
        path = repo_root().joinpath(*BOARD_FILE)
        if path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        else:
            self._say("The checkerboard page was not found. Print an 8x8 checkerboard (7x7 inner corners).",
                      error=True)

    # ---- state ------------------------------------------------------------------------------------------------
    def _pending(self) -> list[str]:
        """The calibration videos that still have to be shot, in order."""
        pending = []
        if self.check_board.isChecked() and self._board_focal is None:
            pending.append(ROLE_BOARD)
        if self.check_hand.isChecked() and self._focal is None:
            pending.append(ROLE_HAND)
        return pending

    @property
    def focal_px(self) -> float | None:
        """The focal length of the chosen method (the hand's when both are chosen), None until it has one."""
        if self._pending():
            return None
        if self.check_hand.isChecked():
            return self._focal
        return self._board_focal

    def focal_items(self) -> list[tuple[str, float]]:
        """(name, focal) of every focal length that is known and chosen or computed for the comparison."""
        items = []
        if self.check_hand.isChecked() and self._focal is not None:
            items.append((LABELS["hand"], self._focal))
        if self.check_board.isChecked() and self._board_focal is not None:
            items.append((LABELS["checkerboard"], self._board_focal))
        for name in LEARNED:
            if name in self._extras:
                items.append((LABELS[name], self._extras[name]))
        return items

    @property
    def _source(self) -> str:
        """Where the pictures come from: SOURCE_PHONE or SOURCE_CAMERA (the PC's webcam)."""
        return self.source_combo.currentData() or SOURCE_PHONE

    def _active_controller(self):
        return self._webcam if self._source == SOURCE_CAMERA else self._controller

    def _source_ready(self) -> bool:
        """Is there a picture source that a take could start on?"""
        if self._source == SOURCE_CAMERA:
            return self._webcam is not None and self._camera_ok
        return self._controller is not None and self._api_ok and self._stream_ok

    def recalibrate(self) -> None:
        if self._phase != "idle":
            return
        self._forget_calibration()
        self._session_auto = self._session_used = ""   # the next shooting is a new session (a new folder)
        self._say("Record the calibration videos again.")
        self._refresh()

    def _forget_calibration(self) -> None:
        self._focal = self._board_focal = None
        self._extras, self._extras_from, self._videos, self._task_text = {}, "", {}, {}
        self._reset_guide()

    def _refresh(self) -> None:
        idle = self._phase == "idle"
        pending = self._pending()
        self._role = pending[0] if pending else ROLE_WORK
        ready = self._source_ready()
        # chips
        if self._source == SOURCE_CAMERA:
            self.stream_chip.caption.setText(tr("CAMERA"))
            if self._camera_ok:
                self.stream_chip.set("ok", "READY")
            elif self._camera_opening:
                self.stream_chip.set("warn", "OPENING")
            else:
                self.stream_chip.set("idle", "NOT OPEN")
        else:
            self.stream_chip.caption.setText(tr("STREAM"))
            if self._controller is None or not self._api_ok:
                self.stream_chip.set("rec", "NO RECEIVER")
            elif self._stream_ok:
                self.stream_chip.set("ok", "CONNECTED")
            elif self._phase == "recording":
                self.stream_chip.set("warn", "LOST")
            else:
                self.stream_chip.set("idle", "NOT CONNECTED")
        if self._phase == "recording":
            self.rec_chip.set("rec", "REC" if self._source == SOURCE_CAMERA or self._stream_ok else "REC (NO STREAM)")
        elif self._phase in ("starting", "stopping"):
            self.rec_chip.set("warn", self._phase.upper())
        elif self._phase == "calibrating":
            self.rec_chip.set("warn", "CALIBRATING")
        elif self._phase == "processing":
            self.rec_chip.set("warn", "PROCESSING")
        else:
            self.rec_chip.set("idle", "IDLE")
        self._refresh_rows()
        # controls
        recording = self._phase == "recording"
        label = {ROLE_BOARD: "Start checkerboard recording", ROLE_HAND: "Start calibration recording",
                 ROLE_WORK: "Start work recording"}[self._role]
        self.record_button.setText(tr("Stop recording" if recording else label))
        self.record_button.setProperty("variant", "stop" if recording else "start")
        self.record_button.style().unpolish(self.record_button)
        self.record_button.style().polish(self.record_button)
        self.record_button.setEnabled(recording or (idle and ready))
        for widget in (self.check_board, self.check_hand, self.board_button, self.camera_combo, self.camera_refresh):
            widget.setEnabled(idle)
        self.session_edit.setEnabled(self._phase in ("idle",))
        self.source_combo.setEnabled(idle and self._webcam is not None)
        self.camera_combo.setEnabled(idle and bool(self._cameras))
        self.recalibrate_button.setEnabled(idle and (self._focal is not None or self._board_focal is not None))
        self.qr_button.setEnabled(self._controller is not None and self._source == SOURCE_PHONE)
        self.timer_label.setProperty("active", recording)
        self.timer_label.style().unpolish(self.timer_label)
        self.timer_label.style().polish(self.timer_label)
        self._update_overlay_mode()

    def _refresh_rows(self) -> None:
        board, hand = self.check_board.isChecked(), self.check_hand.isChecked()
        self.step_board.setVisible(board)
        self.step_calibration.setVisible(hand)

        def row(chip: ChipRow, role: str, focal: float | None, task: str) -> None:
            color, text = self._task_text.get(task, (None, None))
            if self._phase == "calibrating" and task in self._job_tasks and (focal is not None or task not in self._task_text):
                # found already, but the others (AnyCalib, GeoCalib) are still running: no value yet, all at once
                chip.set("warn", "ESTIMATING")
            elif focal is not None:
                chip.set("ok", f"f = {focal:.2f} px")
            elif task in self._task_text and self._phase == "calibrating":
                chip.set(color, text)
            elif self._phase == "recording" and self._role == role:
                chip.set("rec", "RECORDING")
            elif task in self._task_text:
                chip.set(color, text)
            else:
                chip.set("warn", "TO DO")

        row(self.step_board, ROLE_BOARD, self._board_focal, "checkerboard")
        row(self.step_calibration, ROLE_HAND, self._focal, "hand")
        if self._phase == "processing":
            self.step_work.set("warn", "PROCESSING")
        elif self._role == ROLE_WORK and self._phase == "recording":
            self.step_work.set("rec", "RECORDING")
        elif self._role == ROLE_WORK:
            self.step_work.set("warn", "NEXT")
        else:
            self.step_work.set("idle", "WAITING")

    def refresh_colors(self) -> None:
        """The theme or the language changed: chips and the message are set again."""
        self._refresh()
        self.live.refresh_text()
        self._refresh_history()
        if not self._cameras and self.camera_combo.count():  # the placeholder is not a camera name: translate it
            self.camera_combo.setItemText(0, tr("No camera found"))
        if self._say_parts:
            self._say(*self._say_parts, error=self._say_error)

    def _say(self, *parts: str, error: bool = False) -> None:
        """Show a message (English source text, translated when it is shown). Several parts are joined by a space."""
        self._say_parts, self._say_error = parts, error
        self.message.setText(" ".join(tr(part) for part in parts if part))
        self.card.setProperty("state", "error" if error else "")
        self.card.style().unpolish(self.card)
        self.card.style().polish(self.card)
        # Progress and hints ("video saved", "estimating ...", "processing starts") are said by the live view, the
        # loading bar and the rows already: the box shows up only when something went wrong.
        self.card.setVisible(error and bool(self.message.text()))

    def _tick(self) -> None:
        if self._phase == "recording" and self._started_at is not None:
            seconds = int(time.time() - self._started_at)
            self.timer_label.setText(f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}")
        elif self._phase == "idle":
            self.timer_label.setText("00:00:00")

    # ---- the shooting guide ---------------------------------------------------------------------------------
    def _guide_active(self) -> bool:
        """The hand guide is shown: always, when the hand video is the next take and the pictures are flowing."""
        return (self._hand_factory is not None and self._role == ROLE_HAND
                and self._phase in ("idle", "starting", "recording") and self._source_ready())

    def _board_active(self) -> bool:
        return self._role == ROLE_BOARD and self._phase in ("idle", "recording") and self._source_ready()

    def _reset_guide(self) -> None:
        self._guide.reset()
        self._observation = None

    def _ensure_workers(self) -> None:
        if self._hand_worker is None and self._hand_factory is not None and self._guide_active():
            self._hand_worker = handtrack.HandWorker(self._hand_factory)
            self._hand_worker.observed.connect(self._on_observed)
            self._hand_worker.failed.connect(self._on_hand_failed)
            self._hand_worker.start()
        if self._board_worker is None and self._board_active():
            self._board_worker = BoardWorker(self._board_finder) if self._board_finder else BoardWorker()
            self._board_worker.found.connect(self._on_board_found)
            self._board_worker.start()

    def _on_live_frame(self, image) -> None:
        """A new live picture: the hand or the board is looked for in it, when the guide needs that."""
        self._ensure_workers()
        if self._hand_worker is not None and self._guide_active():
            self._hand_worker.submit(image)
        if self._board_worker is not None and self._board_active():
            self._board_worker.submit(image)

    def _on_observed(self, observation) -> None:
        self._observation = observation

    def _on_board_found(self, found: bool) -> None:
        self._board_found = bool(found)

    def _on_hand_failed(self, message: str) -> None:
        self._hand_worker = None
        self._hand_factory = None  # no guide then (the live view says so); recording by hand still works
        self._reset_guide()
        self._say(message, "Press Start and move the hand as shown in the guide of the README.", error=True)

    def _recording_seconds(self) -> float:
        return time.time() - self._started_at if self._phase == "recording" and self._started_at else 0.0

    def _update_overlay_mode(self) -> None:
        self._overlay.visible = self._guide_active() or self._prompt() is not None

    def _guide_tick(self) -> None:
        now = time.monotonic()
        if self._guide_active():
            observation = self._observation if self._observation is not None and now - self._observation.t < 0.5 else None
            state = self._guide.update(observation, now)
            state.recording = self._phase == "recording"
            if state.start_recording and self._phase == "idle":
                self._begin_take()  # 3 s still, in the right place: the recording starts by itself
            self._overlay.set_state(state, self._recording_seconds())
            self._overlay.visible = True
            if state.stop_recording and self._phase == "recording":
                self._on_record_clicked()  # the fourth step is done: the recording stops by itself
            self.live.update()
            return
        prompt = self._prompt()
        if prompt is None:
            if self._overlay.visible:
                self._overlay.visible = False
                self.live.update()
            return
        message, detail, tone, recording = prompt
        self._overlay.show_prompt(tr(message), tr(detail) if detail else "", tone, self._recording_seconds(), recording,
                                  progress=self.progress_percent if self._phase in ("calibrating", "processing") else None)
        self._overlay.visible = True
        self.live.update()

    def _prompt(self) -> tuple[str, str, str, bool] | None:
        """The big instruction when there is no hand guide: (message, detail, tone, recording) or None (nothing)."""
        if not self._source_ready() and self._phase == "idle":
            return None
        recording = self._phase == "recording"
        if self._phase == "calibrating":
            return ("Estimating the focal length ...", self.progress_text, "warn", False)
        if self._phase == "processing":
            return (PROCESSING_MESSAGE, self.progress_text, "warn", False)
        if self._phase in ("starting", "stopping"):
            return ("Please wait ...", "", "warn", False)
        if self._role == ROLE_BOARD:
            if recording:
                return ("Tilt the checkerboard slowly: left, right, up, down",
                        "Checkerboard found" if self._board_found else "The whole board has to stay in the picture",
                        "ok" if self._board_found else "rec", True)
            if self._board_found:
                return ("Checkerboard found", "Press Start checkerboard recording", "ok", False)
            return ("Show the checkerboard to the camera", "The whole board, large, then press Start", "warn", False)
        if self._role == ROLE_HAND:
            if recording:
                return ("Spin the plate: tilt the hand and go round", "Slowly, 30 degrees, the whole hand in the picture",
                        "warn", True)
            if self._hand_factory is None:  # the guide is not optional: say loudly that it is not working
                return ("The hand guide is not working", "MediaPipe is missing: run run_client.ps1 again", "rec", False)
            return ("Press Start calibration recording", "Right hand, palm to the camera, fingers up", "warn", False)
        if recording:
            return ("Recording the work video", "Press Stop recording when you are done", "warn", True)
        return ("Press Start work recording when you are ready", "", "warn", False)

    # ---- controller signals -----------------------------------------------------------------------------------
    def start(self) -> None:
        """Called when the page is shown for the first time: start the chosen source (receiver or PC camera)."""
        if self._source == SOURCE_CAMERA:
            self._enter_camera()
        else:
            self._start_receiver()

    def _start_receiver(self) -> None:
        """The phone's receiver is only started when the phone is the source (no MediaMTX for a PC camera alone)."""
        if self._controller is None:
            return
        if not self._receiver_started:
            self._receiver_started = True
            self._controller.begin()
        self._say("Waiting for the phone: start the app, it opens the QR scanner.", self._take_notice())

    def _take_notice(self) -> str:
        notice, self._notice = self._notice, ""
        return notice

    def _on_receiver(self, state: str, detail: str) -> None:
        if self._source != SOURCE_PHONE:
            return
        if state in ("busy", "failed"):
            self._say(detail, error=True)
        elif state == "running" and not self._stream_ok:
            self._say("Waiting for the phone: start the app and scan the QR code (Phone QR).")
            if self._qr is None:
                QTimer.singleShot(400, self.open_qr)  # like the PC window: the QR code opens by itself

    def _on_status(self, status: dict) -> None:
        was_stream = self._stream_ok
        self._api_ok, self._stream_ok = bool(status.get("api")), bool(status.get("stream"))
        if self._source == SOURCE_PHONE:
            self.live.set_stream(self._api_ok and self._stream_ok)
            if self._phase == "idle" and self._stream_ok and not was_stream:
                self._say("Phone connected.", self._take_notice(), self._next_hint())
        self._refresh()

    # ---- the PC camera ----------------------------------------------------------------------------------------
    def _on_capture_source_changed(self, _index: int = 0) -> None:
        """The source box: phone or PC camera. Not while a take runs."""
        source = self._source
        self._settings.set("capture_source", source)
        self._settings.sync()
        self._forget_focal()
        self.camera_panel.setVisible(source == SOURCE_CAMERA)
        if source == SOURCE_CAMERA:
            self._enter_camera()
        else:
            self._leave_camera()
        self._refresh()

    def _forget_focal(self) -> None:
        """A focal length belongs to one camera: the ones found are dropped when the camera changes."""
        if self._focal is not None or self._board_focal is not None or self._extras:
            self._forget_calibration()
            self._notice = FOCAL_NOTICE

    def _enter_camera(self) -> None:
        if self._webcam is None:
            return
        self.live.use_external(True, "Looking for cameras ...")
        self._camera_ok = False
        self._say("Looking for cameras ...")  # the notice about the focal length comes with "PC camera is ready"
        self._webcam.refresh_cameras()

    def _leave_camera(self) -> None:
        if self._webcam is not None:
            self._webcam.close_camera()
        self._camera_ok = self._camera_opening = False
        self._open_camera_name = ""
        self.live.use_external(False)
        self._start_receiver()

    def _on_refresh_cameras(self) -> None:
        if self._webcam is not None and self._phase == "idle":
            self._webcam.refresh_cameras()

    def _on_cameras(self, names: list) -> None:
        """The list of PC cameras arrived: fill the box and open the saved (or the first) one."""
        self._cameras = list(names)
        blocked = self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        for name in self._cameras:
            self.camera_combo.addItem(name, name)
        if not self._cameras:
            self.camera_combo.addItem(tr("No camera found"), "")
        else:
            self.camera_combo.setCurrentIndex(max(0, self.camera_combo.findData(self._settings.get("pc_camera"))))
        self.camera_combo.blockSignals(blocked)
        if self._source != SOURCE_CAMERA:
            return
        if not self._cameras:
            self._camera_ok = self._camera_opening = False
            self.live.show_message("No PC camera was found.")
            self._say("No PC camera was found. Connect a webcam and press Refresh.", error=True)
        elif not (self._camera_ok and self.camera_combo.currentData() == self._open_camera_name):
            self._open_selected_camera()  # (a refresh while the same camera runs leaves it alone)
        self._refresh()

    def _on_camera_picked(self, _index: int = 0) -> None:
        if self._source != SOURCE_CAMERA or self._phase != "idle" or not self.camera_combo.currentData():
            return
        self._forget_focal()  # another camera: another lens
        self._open_selected_camera()
        self._refresh()

    def _open_selected_camera(self) -> None:
        name = self.camera_combo.currentData()
        if not name or self._webcam is None:
            return
        self._settings.set("pc_camera", name)
        self._settings.sync()
        self._camera_ok, self._camera_opening, self._open_camera_name = False, True, name
        self.live.show_message("Opening the camera ...")
        self._webcam.open_camera(name)

    def _on_camera_state(self, ok: bool, detail: str) -> None:
        self._camera_opening = False
        self._camera_ok = ok
        if ok:
            if self._phase == "idle":
                self._say(f"PC camera is ready ({detail}).", self._take_notice(), self._next_hint())
        else:
            if self._phase in ("starting", "recording"):  # the controller has dropped the take already
                self._phase, self._started_at = "idle", None
            self._open_camera_name = ""
            self.live.show_message(detail)
            self._say(detail, error=True)
        self._refresh()

    def _on_camera_frame(self) -> None:
        image = self._webcam.take_frame() if self._webcam is not None else None
        if image is not None and self._source == SOURCE_CAMERA:
            self.live.show_image(image)

    def _next_hint(self) -> str:
        if self._role == ROLE_BOARD:
            return "Show the checkerboard to the camera and start the checkerboard recording."
        if self._role == ROLE_HAND:
            if self._guide_active():
                return "Hold the right hand like the guide hand for 3 seconds: the recording starts by itself."
            return "Start the calibration recording and move the whole right hand in front of the camera."
        return "Start the work recording when you are ready."

    # ---- the takes --------------------------------------------------------------------------------------------
    def _on_record_clicked(self) -> None:
        controller = self._active_controller()
        if controller is None:
            return
        if self._phase == "recording":
            self._phase = "stopping"
            self._say("Stopping and checking the recording ...")
            self._refresh()
            controller.stop_take(self._role, self._session_directory(), self._final_stem())
        elif self._phase == "idle":
            if self._guide_active() and self._guide.phase != guide_logic.PHASE_STEPS:
                # started by the button before the 3 s were over: the steps begin now, from the hand's own pose
                normal = self._observation.normal if self._observation is not None else None
                self._guide.begin_steps(time.monotonic(), normal)
            self._begin_take()

    def _begin_take(self) -> None:
        controller = self._active_controller()
        if controller is None or self._phase != "idle":
            return
        if self._role == ROLE_WORK:
            self._adopt_typed_name()
        self._phase = "starting"
        self._say("Starting the recording ...")
        self._refresh()
        controller.start_take(self._role, self._role)

    def _on_take_started(self, role: str, info: dict) -> None:
        self._phase = "recording"
        self._started_at = time.time()
        note = self._lock_note(info)
        what = {ROLE_BOARD: "Checkerboard", ROLE_HAND: "Calibration", ROLE_WORK: "Work"}.get(role, "Work")
        self._say(f"{what} video is recording. Press Stop recording when it is done.", note)
        self._refresh()

    def _lock_note(self, info: dict) -> str:
        """What happened to the exposure/focus lock when the take started (the phone's or the PC camera's)."""
        if info.get("source") == "camera":
            if info.get("locked") is None:  # lock_on_record is off
                return ""
            if not info["locked"]:
                return "The camera did not accept the exposure/focus lock: it may keep adjusting by itself."
            if (info.get("lock") or {}).get("white_balance"):
                return "Exposure, focus and white balance are locked on the camera."
            return "Exposure and focus are locked on the camera."
        if info.get("locked"):
            return "Exposure and focus are locked on the phone."
        if info.get("locked") is None and self._controller.settings.get("lock_on_record"):
            return "The phone could not lock exposure/focus (update the app, or check the network)."
        return ""

    def _on_take_failed(self, role: str, reason: str) -> None:
        self._phase = "idle"
        self._started_at = None
        self._reset_guide()
        self._say(reason, error=True)
        self._refresh()

    def _on_take_saved(self, role: str, paths: list, report: str) -> None:
        self._started_at = None
        self._reset_guide()
        video = Path(paths[0])
        summary = one_line_summary(report)
        self._record_history(role, video, summary)
        if role in (ROLE_BOARD, ROLE_HAND):
            self._videos[role] = video
            if role == ROLE_BOARD:
                self._say(f"Checkerboard video saved ({summary}). Estimating the focal length ...")
                self._start_job([("checkerboard", video)])
            else:
                self._say(f"Calibration video saved ({summary}). Estimating the focal length with HandCalib ...")
                tasks = [("hand", video)] + [(name, video) for name in LEARNED]
                self._extras, self._extras_from = {}, "hand"
                self._start_job(tasks)
            return
        self._phase = "idle"
        self.last_work_video = video
        self._refresh()
        if not self.auto_check.isChecked():
            self._say(f"Work video saved ({summary}). Use \"Process\" to run it, or record another one.")
            return
        if self.check_hand.isChecked():
            self._hand_over(video, summary, self.focal_items())
        else:
            # the hand is not a chosen method: AnyCalib and GeoCalib look at this work video itself (so they are
            # computed again for every work video: the ones of an earlier video do not belong to this one)
            self._say(f"Work video saved ({summary}). Estimating AnyCalib and GeoCalib on it ...")
            self._extras, self._extras_from = {}, "work"
            self._pending_emit = (str(video), summary, self.focal_items())
            self._start_job([(name, video) for name in LEARNED])

    def _hand_over(self, video: Path, summary: str, items: list[tuple[str, float]]) -> None:
        shown = " · ".join(f"{tr(name)} {focal:.0f}" for name, focal in items)
        self._say(f"Work video saved ({summary}). Processing starts with {len(items)} focal lengths:", shown)
        self.process_requested.emit(str(video), items)

    # ---- the processing run (WiLoR) -----------------------------------------------------------------------------
    # It runs in the processing page (calibfreehands.app.shell connects the two); this page only shows the loading
    # bar and says when it is over, so that nobody has to look at the other page.
    def processing_started(self) -> None:
        self._phase = "processing"
        self.progress_percent = 0.0
        self.progress_text = process_stage_text("")
        self._refresh()

    def on_processing_progress(self, percent: int, stage: str) -> None:
        if self._phase == "processing":
            self._set_progress(percent, process_stage_text(stage))

    def on_processing_finished(self, ok: bool, text: str) -> None:
        if self._phase != "processing":
            return
        self._phase = "idle"
        self.progress_percent, self.progress_text = None, ""
        self._refresh()
        if ok:
            self._say("Processing finished. The results are open in the viewer.")
        else:
            self._say(text or "Processing failed.", error=True)

    # ---- the estimates ----------------------------------------------------------------------------------------
    def _start_job(self, tasks: list[tuple[str, Path]]) -> None:
        """Estimate the focal lengths (in the background); the bar and the rows show how far it is."""
        self._phase = "calibrating"
        self._job_tasks = {name for name, _video in tasks}
        self._job_total, self._job_done, self._job_messages = len(tasks), 0, []
        for name, _video in tasks:
            self._task_text[name] = ("warn", "WAITING")
        job = _CalibrationJob(tasks, str(self._settings.get("handcalib_python")), self._estimator)
        job.progress.connect(self._on_job_progress)
        job.done.connect(self._on_job_done)
        job.failed.connect(self._on_job_failed)
        job.finished.connect(self._on_job_finished)
        self._job = job
        self.progress_percent = 0.0
        self._set_progress(0, "Estimating the focal lengths ...")
        job.start()
        self._refresh()

    def _set_progress(self, percent: int, text: str) -> None:
        """The loading bar is part of the live view (the overlay), where the eyes are: percent and what is running."""
        self.progress_percent = max(self.progress_percent or 0.0, float(percent))  # never backwards
        self.progress_text = text

    def _on_job_progress(self, task: str, current: int, total: int) -> None:
        total = max(1, total)
        percent = (self._job_done + min(1.0, current / total)) / max(1, self._job_total) * 100
        self._task_text[task] = ("warn", f"{int(100 * current / total)} %")
        self._set_progress(percent, f"Estimating: {LABELS[task]}")
        self._refresh_rows()

    def _on_job_done(self, task: str, focal: float) -> None:
        self._job_done += 1
        if task == "checkerboard":
            self._board_focal = float(focal)
        elif task == "hand":
            self._focal = float(focal)
        else:
            self._extras[task] = float(focal)
        self._task_text.pop(task, None)
        self._job_messages.append((f"{LABELS[task]}: f = {focal:.2f} px.", False))
        self._set_progress(self._job_done / max(1, self._job_total) * 100, "Estimating the focal lengths ...")
        self._refresh_rows()

    def _on_job_failed(self, task: str, message: str) -> None:
        self._job_done += 1
        self._task_text[task] = ("rec", "FAILED")
        self._job_messages.append((message, True))
        self._refresh_rows()

    def _on_job_finished(self) -> None:
        if self._job is not None and self._job.isInterruptionRequested():
            return
        self._phase = "idle"
        self._job = None
        self._job_tasks = set()
        self.progress_percent, self.progress_text = None, ""
        errors = [text for text, bad in self._job_messages if bad]
        done = [text for text, bad in self._job_messages if not bad]
        pending = self._pending()
        pending_emit, self._pending_emit = self._pending_emit, None
        self._refresh()
        if pending_emit is not None:
            video, summary, items = pending_emit
            items = items + [(LABELS[name], self._extras[name]) for name in LEARNED if name in self._extras]
            self._hand_over(Path(video), summary, items)
            return
        parts = [*done, *errors]
        if pending:
            parts.append("Record the next calibration video." if not errors else "Record that video again.")
        else:
            parts.append("Now record the work video.")
        self._say(*parts, error=bool(errors) and bool(pending))

    # ---- helpers ----------------------------------------------------------------------------------------------
    def _captures_dir(self) -> Path:
        return Path(self._output_dir()) / "captures"

    def _session_name(self) -> str:
        """The folder of this session: the name that was typed, else the date and time of its first take."""
        typed = self.session_edit.text().strip()
        if typed:
            return safe_name(typed)
        if not self._session_auto:
            self._session_auto = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self._session_auto

    def _session_directory(self) -> Path:
        name = self._session_name()
        self._session_used = name
        self.session_dir = self._captures_dir() / name
        return self.session_dir

    def _adopt_typed_name(self) -> None:
        """A name typed after the calibration videos were shot: their folder (named by date and time until now)
        takes the name, so that the whole session is in one folder."""
        typed = safe_name(self.session_edit.text(), "") if self.session_edit.text().strip() else ""
        used = self._session_used
        if not typed or not used or typed == used:
            return
        captures = self._captures_dir()
        old, new = captures / used, captures / typed
        if old.is_dir() and not new.exists():
            try:
                old.rename(new)
            except OSError:
                return
            self._history().rename_folder(used, typed, captures)
            self._videos = {role: Path(str(video).replace(str(old), str(new), 1)) for role, video in self._videos.items()}
            self._session_used = typed
            self._refresh_history()

    def _final_stem(self) -> str:
        if self._role == ROLE_BOARD:
            return "checkerboard"
        if self._role == ROLE_HAND:
            return "calibration"
        folder = self._session_directory()
        taken = {int(m.group(1)) for p in folder.glob("work_*") if (m := re.match(r"work_(\d+)", p.name))}
        return f"work_{max(taken, default=0) + 1:02d}"

    # ---- the record ---------------------------------------------------------------------------------------------
    def _history(self) -> History:
        path = self._captures_dir() / "history.json"
        if self._history_cache is None or self._history_cache[0] != path:
            self._history_cache = (path, History(path))
        return self._history_cache[1]

    def _record_history(self, role: str, video: Path, summary: str) -> None:
        folder = video.parent.name
        self._history().add(role, folder, video, summary)
        self._refresh_history()

    def _refresh_history(self) -> None:
        """The list like an Explorer window: a folder per work, its videos under it (see history_view)."""
        entries = self._history().newest_first()
        self.history_empty.setVisible(not entries)
        self.history_tree.retranslate()
        self.history_tree.set_entries(entries)

    def _play_video(self, path: str) -> None:
        if Path(path).is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _open_path(self, path: str) -> None:
        if Path(path).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def open_qr(self) -> None:
        if self._controller is None:
            return
        if self._qr is not None and self._qr.isVisible():
            self._qr.raise_()
            return
        from .qr import QrDialog
        self._qr = QrDialog(self._controller, self)
        self._qr.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._qr.destroyed.connect(lambda *_: setattr(self, "_qr", None))
        self._qr.show()

    def _open_folder(self) -> None:
        folder = self._session_directory()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # ---- the processing server -----------------------------------------------------------------------------------
    def _start_server_monitor(self) -> None:
        from calibfreehands.remote.monitor import ServerMonitor
        self.server_chip.set("warn", "CHECKING")
        self._server_ok: bool | None = None
        self._monitor = ServerMonitor(self._remote)
        self._monitor.status.connect(self._on_server_status)
        self._monitor.start()

    def _on_server_status(self, info, message: str) -> None:
        """The server answered (``info``) or not (``message`` says why): the chip, and a message when it is lost."""
        ok = info is not None
        self.server_info = info
        if ok:
            gpu = bool(info.get("gpu"))
            text = str(info.get("device", "")) + (" · BUSY" if info.get("busy") else "")
            self.server_chip.set("ok" if gpu else "warn", text or "CONNECTED")
        else:
            self.server_chip.set("rec", "NOT CONNECTED")
        self.server_chip.setToolTip(self._remote.url + ("" if ok else f"\n{message}"))
        if ok != self._server_ok:  # said when it changes, not every few seconds
            first = self._server_ok is None
            self._server_ok = ok
            if not ok:
                self._say(message or "The server could not be reached.", error=True)
            elif not first:
                self._say("The server is back.")

    def shutdown(self) -> None:
        """Window is closing: finish a running take, stop the picture, end the stream and the receiver."""
        monitor = getattr(self, "_monitor", None)
        if monitor is not None:
            monitor.stop()
        self._clock.stop()
        self._guide_clock.stop()
        if self._job is not None and self._job.isRunning():
            self._job.requestInterruption()
            self._job.wait(3000)
        for worker in (self._hand_worker, self._board_worker):
            if worker is not None:
                worker.stop()
        self.live.stop()
        if self._webcam is not None:
            if self._phase == "recording" and self._source == SOURCE_CAMERA:
                # keep what was recorded: the take is closed and saved as <role>_interrupted
                self._webcam.abort_take(self._session_directory(), f"{self._role}_interrupted")
            self._webcam.shutdown()
        if self._controller is None:
            return
        if self._phase == "recording" and self._source == SOURCE_PHONE:
            try:  # do not leave MediaMTX recording with nobody to stop it
                self._controller.recorder.stop()
            except Exception:  # noqa: BLE001
                pass
            self._controller.pc.phone_link.set_hold(self._controller.settings, False)
        self._controller.shutdown()
