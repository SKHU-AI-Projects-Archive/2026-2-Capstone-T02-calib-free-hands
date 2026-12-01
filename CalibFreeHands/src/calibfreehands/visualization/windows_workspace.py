"""Small Windows-native bridge for title-bar workspace merging."""

from __future__ import annotations

import ctypes
import os
import sys
from datetime import datetime
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter, QTimer
from PySide6.QtGui import QCursor


IS_WINDOWS = sys.platform == "win32"


def _write_native_trace(event: str, **fields) -> None:
    path = os.environ.get("CFH_NATIVE_DRAG_TRACE")
    if not path:
        return
    point = wintypes.POINT()
    cursor = "unknown"
    try:
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(point)):
            cursor = f"{point.x},{point.y}"
    except (AttributeError, OSError):
        pass
    details = " ".join(f"{key}={value}" for key, value in fields.items())
    try:
        with open(path, "a", encoding="utf-8") as trace_file:
            trace_file.write(f"{datetime.now().isoformat(timespec='milliseconds')} {event} "
                             f"cursor={cursor} {details}\n")
    except OSError:
        pass


def workspace_target_behind(controller, source_hwnd: int) -> str | None:
    if not IS_WINDOWS:
        return None
    user32 = ctypes.windll.user32
    enum_windows_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.GetCursorPos.argtypes = (ctypes.POINTER(wintypes.POINT),)
    user32.GetCursorPos.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = (wintypes.HWND,)
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.ScreenToClient.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))
    user32.ScreenToClient.restype = wintypes.BOOL
    user32.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
    user32.GetClientRect.restype = wintypes.BOOL
    user32.EnumWindows.argtypes = (enum_windows_proc, wintypes.LPARAM)
    user32.EnumWindows.restype = wintypes.BOOL
    ctypes.windll.kernel32.GetCurrentProcessId.restype = wintypes.DWORD
    point = wintypes.POINT()
    if not user32.GetCursorPos(ctypes.byref(point)):
        return None
    process_id = ctypes.windll.kernel32.GetCurrentProcessId()
    result: str | None = None
    blocked = False

    @enum_windows_proc
    def visit(hwnd, _parameter):
        nonlocal result, blocked
        hwnd_value = int(hwnd)
        if hwnd_value == source_hwnd or not user32.IsWindowVisible(hwnd):
            return True
        rectangle = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rectangle)):
            return True
        if not (rectangle.left <= point.x < rectangle.right
                and rectangle.top <= point.y < rectangle.bottom):
            return True
        foreground_pid = wintypes.DWORD()
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(foreground_pid))
        if foreground_pid.value != process_id:
            blocked = True
            _write_native_trace("hit-test-blocked", source_hwnd=f"{source_hwnd:#x}",
                                target_hwnd=f"{hwnd_value:#x}", reason="other-process")
            return False
        target = controller._native_workspace_group_for_hwnd(hwnd_value)
        if target is None:
            blocked = True
            _write_native_trace("hit-test-blocked", source_hwnd=f"{source_hwnd:#x}",
                                target_hwnd=f"{hwnd_value:#x}", reason="unregistered-window")
            return False
        client_point = wintypes.POINT(point.x, point.y)
        if not user32.ScreenToClient(hwnd, ctypes.byref(client_point)):
            blocked = True
            _write_native_trace("hit-test-blocked", source_hwnd=f"{source_hwnd:#x}",
                                target_hwnd=f"{hwnd_value:#x}", reason="screen-to-client-failed")
            return False
        client_rect = wintypes.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(client_rect)):
            blocked = True
            _write_native_trace("hit-test-blocked", source_hwnd=f"{source_hwnd:#x}",
                                target_hwnd=f"{hwnd_value:#x}", reason="client-rect-failed")
            return False
        if (client_rect.left <= client_point.x < client_rect.right
                and client_rect.top <= client_point.y < client_rect.bottom):
            result = target
            _write_native_trace("hit-test-accepted", source_hwnd=f"{source_hwnd:#x}",
                                target_hwnd=f"{hwnd_value:#x}", target_group=target,
                                client_rect=(client_rect.left, client_rect.top,
                                             client_rect.right, client_rect.bottom),
                                z_order="front-to-back")
        else:
            blocked = True
            _write_native_trace("hit-test-rejected", source_hwnd=f"{source_hwnd:#x}",
                                target_hwnd=f"{hwnd_value:#x}", reason="outside-client-area")
        return False

    user32.EnumWindows(visit, 0)
    return None if blocked else result


class WindowsWorkspaceMoveFilter(QAbstractNativeEventFilter):
    """Observe native move sessions and merge only on deliberate client-area release."""

    WM_MOVING = 0x0216
    WM_SIZING = 0x0214
    WM_ENTERSIZEMOVE = 0x0231
    WM_EXITSIZEMOVE = 0x0232
    WM_CANCELMODE = 0x001F
    WM_SYSCOMMAND = 0x0112
    WM_KEYDOWN = 0x0100
    SC_SIZE = 0xF000
    SC_MOVE = 0xF010
    VK_ESCAPE = 0x1B

    def __init__(self, controller) -> None:
        super().__init__()
        self.controller = controller
        self._moving_hwnd: int | None = None
        self._interaction = "idle"
        self._pending_interaction = "idle"
        self._cancelled = False
        self._saw_native_move = False
        self._target_group_id: str | None = None

    def nativeEventFilter(self, event_type, message):
        if not IS_WINDOWS or bytes(event_type) != b"windows_generic_MSG":
            return False, 0
        try:
            if not message:
                return False, 0
            native_message = ctypes.cast(int(message), ctypes.POINTER(wintypes.MSG)).contents
            hwnd = int(native_message.hWnd or 0)
            message_id = int(native_message.message)
            wparam = int(native_message.wParam)
        except (TypeError, ValueError, OSError):
            return False, 0

        if message_id == self.WM_SYSCOMMAND:
            command = wparam & 0xFFF0
            if command == self.SC_MOVE:
                self._pending_interaction = "moving"
            elif command == self.SC_SIZE:
                self._pending_interaction = "resizing"
            self._trace("system-command", hwnd, f"command={command:#x}")
        elif message_id == self.WM_ENTERSIZEMOVE:
            self._moving_hwnd = hwnd
            self._interaction = self._pending_interaction
            self._pending_interaction = "idle"
            self._cancelled = False
            self._saw_native_move = False
            self._target_group_id = None
            self._trace("enter", hwnd)
        elif hwnd == self._moving_hwnd and message_id == self.WM_SIZING:
            self._interaction = "resizing"
            self._set_target(None)
            self._trace("resize", hwnd)
        elif hwnd == self._moving_hwnd and message_id == self.WM_MOVING:
            self._saw_native_move = True
            if self._interaction != "resizing":
                self._interaction = "moving"
                target = workspace_target_behind(self.controller, hwnd)
                self._set_target(target)
                source = self.controller._workspace_group_for_hwnd(hwnd)
                preview = getattr(self.controller, "_preview_native_workspace_drop", None)
                if preview is not None:
                    preview(source, target, QCursor.pos())
                self._trace("move", hwnd, f"target={target!r}")
        elif hwnd == self._moving_hwnd and message_id in (self.WM_EXITSIZEMOVE, self.WM_CANCELMODE):
            if message_id == self.WM_CANCELMODE:
                self._cancelled = True
            target_group_id = (workspace_target_behind(self.controller, hwnd)
                               if message_id == self.WM_EXITSIZEMOVE
                               and self._interaction == "moving"
                               and self._saw_native_move and not self._cancelled else None)
            source_group_id = self.controller._workspace_group_for_hwnd(hwnd)
            self._set_target(None)
            self._trace("exit", hwnd,
                        f"state={self._interaction} source={source_group_id!r} "
                        f"target={target_group_id!r} cancelled={self._cancelled}")
            self._moving_hwnd = None
            self._interaction = "idle"
            self._saw_native_move = False
            if target_group_id is not None and source_group_id is not None:
                point = QCursor.pos()
                complete = getattr(self.controller, "_complete_native_workspace_drop", None)
                if complete is None:
                    fallback = self.controller._merge_native_workspace_drop
                    QTimer.singleShot(0, lambda source=source_group_id, target=target_group_id:
                                      fallback(source, target))
                else:
                    QTimer.singleShot(
                        0,
                        lambda source=source_group_id, target=target_group_id, drop_point=point:
                        complete(source, target, drop_point),
                    )
        elif hwnd == self._moving_hwnd and message_id == self.WM_KEYDOWN and wparam == self.VK_ESCAPE:
            self._cancelled = True
            self._set_target(None)
            self._trace("escape-cancel", hwnd)
        return False, 0

    def _set_target(self, group_id: str | None) -> None:
        if group_id == self._target_group_id:
            return
        self._target_group_id = group_id
        self.controller._set_native_workspace_drop_target(group_id)

    def _trace(self, event: str, hwnd: int, detail: str = "") -> None:
        """Write bounded diagnostics only when explicitly enabled for a manual run."""
        _write_native_trace(event, hwnd=f"{hwnd:#x}", state=self._interaction,
                            target=self._target_group_id, detail=detail)

