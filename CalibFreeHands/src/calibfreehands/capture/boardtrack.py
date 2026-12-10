"""Is the checkerboard in the live picture? (feedback while the checkerboard video is recorded)

The same search the calibration does later (``cv2.findChessboardCornersSB`` for the 7x7 inner corners of the 8x8
board), on the small live picture, so "found" here means the picture is usable there. It runs on the newest picture
only, like the hand tracking.
"""

from __future__ import annotations

import threading
import time

import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from .handtrack import image_to_rgb

PATTERN = (7, 7)  # inner corners of the 8x8 board (HandCalib's default)


def find_board(rgb: np.ndarray) -> bool:
    import cv2
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    found, _corners = cv2.findChessboardCornersSB(gray, PATTERN, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    return bool(found)


class BoardWorker(QThread):
    found = Signal(bool)

    def __init__(self, finder=find_board) -> None:
        super().__init__()
        self._finder = finder
        self._latest: np.ndarray | None = None
        self._lock = threading.Lock()
        self._wake = threading.Event()

    def submit(self, image: QImage) -> None:
        frame = image_to_rgb(image)
        with self._lock:
            self._latest = frame
        self._wake.set()

    def stop(self) -> None:
        self.requestInterruption()
        self._wake.set()
        self.wait(3000)

    def run(self) -> None:
        while not self.isInterruptionRequested():
            self._wake.wait(0.5)
            self._wake.clear()
            with self._lock:
                frame, self._latest = self._latest, None
            if frame is None:
                continue
            try:
                self.found.emit(self._finder(frame))
            except Exception:  # noqa: BLE001 - a picture that cannot be searched is "not found"
                self.found.emit(False)
            time.sleep(0.02)
