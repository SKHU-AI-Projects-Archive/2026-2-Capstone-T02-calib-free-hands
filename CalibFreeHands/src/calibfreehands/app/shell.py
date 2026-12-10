"""The application window: capture page + processing page (the former CalibFreeHands window) in one program.

  Capture  - phone camera (QR connection) or the PC's camera, calibration video and work video
             (see calibfreehands.capture.page)
  Process  - queue, models, results (``MainWindow``, unchanged; it is embedded here as a page)

A finished work video is handed from the first page to the second with the focal lengths found (hand,
checkerboard, AnyCalib, GeoCalib), and processing starts by itself: one result per focal length, shown together in
the result viewer. The window stays on the capture page: its loading bar shows how far the processing is, the
processing page is only for those who want the details.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMainWindow, QTabWidget

from calibfreehands.app.i18n import localize, tr
from calibfreehands.app.main import MainWindow
from calibfreehands.app.settings import AppSettings
from calibfreehands.app.theme import current_palette, register_window, stylesheet, unregister_window
from calibfreehands.capture.page import CapturePage


class AppShell(QMainWindow):
    def __init__(self, settings: AppSettings | None = None, controller_factory=None, camera_factory=None,
                 remote=None) -> None:
        """``remote``: a ``RemoteClient`` - then this is the client program: the focal lengths and the processing are
        done by the server (see calibfreehands.remote); camera, guide, record list and result viewer stay here."""
        settings = settings or AppSettings()
        super().__init__()
        self.setWindowTitle("Calib-free-hands" + (f" - client of {remote.url}" if remote is not None else ""))
        self.processing = MainWindow(settings, remote=remote)
        unregister_window(self.processing)  # it is a page now: this window translates it
        register_window(self)
        self.capture = CapturePage(settings, lambda: Path(self.processing.output_path.text()),
                                   controller_factory=controller_factory, camera_factory=camera_factory,
                                   remote=remote)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.capture, "Capture")
        self.tabs.addTab(self.processing, "Process")
        self.setCentralWidget(self.tabs)
        self.resize(1760, 880)  # room for the live view, the controls and the record list side by side
        self.apply_design()
        localize(self)  # Korean if the saved language is Korean
        self.capture.process_requested.connect(self.process_work_video)
        self.processing.processing_progress.connect(self.capture.on_processing_progress)
        self.processing.processing_finished.connect(self.capture.on_processing_finished)
        QTimer.singleShot(0, self.capture.start)  # start the receiver once the window is up

    def apply_design(self) -> None:
        """Style sheet of the shared design for this window and its pages (not for the result viewers)."""
        self.setStyleSheet(stylesheet(current_palette()))
        capture = getattr(self, "capture", None)
        if capture is not None:
            capture.refresh_colors()

    def retranslate(self) -> None:
        """The language changed (Language box on the Process page): translate both pages."""
        localize(self)
        self.processing.retranslate()
        self.capture.refresh_colors()

    def process_work_video(self, video: str, focals) -> None:
        """Queue the work video and start processing it once per focal length: ``focals`` is a list of
        (name, focal in px) - hand, checkerboard, AnyCalib, GeoCalib - and the viewer shows the results together."""
        page = self.processing
        if page.is_processing:
            self.capture._say("Processing is still running. The work video is saved: add it on the Process page "
                              "when the current run is finished.")
            return
        if isinstance(focals, (int, float)):  # one focal length without a name
            focals = [("Manual focal", float(focals))]
        page._clear_queue()  # the run is for this video only
        page.add_media([video])
        page.use_focals([(tr(name), focal) for name, focal in focals])
        page.start_processing()
        if page.is_processing:
            self.capture.processing_started()  # the loading bar of the capture page follows the run
        else:  # e.g. the user cancelled the question about results that already exist
            self.capture._say("Processing did not start. The work video is saved: start it on the Process page.",
                              error=True)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt name
        self.capture.shutdown()
        self.processing.close()
        super().closeEvent(event)
