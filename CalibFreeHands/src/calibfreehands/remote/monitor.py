"""Keeps an eye on the server for the client's window: is it there, which GPU, is it busy.

A thread that asks ``RemoteClient.health()`` every few seconds and tells the window through a signal; the window
never waits for the network.
"""

from __future__ import annotations

import threading

from PySide6.QtCore import QThread, Signal

from .client import RemoteClient, RemoteError


class ServerMonitor(QThread):
    """``status(info, message)``: ``info`` is the server's health dict, or ``None`` with the reason in ``message``."""

    status = Signal(object, str)

    def __init__(self, client: RemoteClient, interval: float = 4.0) -> None:
        super().__init__()
        self._client, self._interval = client, interval
        self._wake = threading.Event()

    def check_now(self) -> None:
        self._wake.set()

    def stop(self) -> None:
        self.requestInterruption()
        self._wake.set()
        self.wait(5000)

    def run(self) -> None:
        while not self.isInterruptionRequested():
            try:
                self.status.emit(self._client.health(timeout=4.0), "")
            except RemoteError as exc:
                self.status.emit(None, str(exc))
            except Exception as exc:  # noqa: BLE001 - never let the monitor die
                self.status.emit(None, f"{type(exc).__name__}: {exc}")
            self._wake.wait(self._interval)
            self._wake.clear()
