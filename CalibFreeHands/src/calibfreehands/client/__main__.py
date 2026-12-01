"""Start the client program: ``python -m calibfreehands.client --server http://<server>:8765 [--token T]``.

Without ``--server`` the address of the last run is used; when there is none the program asks for it. The address
and the token are remembered for the next run.
"""

from __future__ import annotations

import argparse
import sys

from calibfreehands.remote import protocol as P


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="calibfreehands.client", description=__doc__.splitlines()[0])
    parser.add_argument("--server", help="address of the processing server, e.g. http://192.168.0.10:8765")
    parser.add_argument("--token", help="access token that the server printed when it started")
    parser.add_argument("--check", action="store_true",
                        help="only test the connection to the server, print its state and exit (no window)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QInputDialog, QLineEdit, QMessageBox

    from calibfreehands.app.settings import AppSettings
    from calibfreehands.remote.client import RemoteClient, RemoteError, normalise_url

    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    settings = AppSettings()
    url = args.server or str(settings.get("server_url"))
    token = args.token if args.token is not None else str(settings.get("server_token"))
    if not url and not args.check:
        url, ok = QInputDialog.getText(None, "Calib-free-hands", "Connection code printed by the server\n"
                                       f"(e.g. 192.168.0.10:{P.DEFAULT_PORT}#token, or just the address):")
        if not ok or not url.strip():
            return 1
        if "#" in url:  # the one-line code: <address>#<token>
            url, token = (part.strip() for part in url.split("#", 1))
        else:
            token, ok = QInputDialog.getText(None, "Calib-free-hands",
                                             "Access token (empty if the server has none):",
                                             QLineEdit.EchoMode.Normal, token)
            if not ok:
                return 1
    try:
        client = RemoteClient(normalise_url(url), token or None)
    except RemoteError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.check:
        try:
            info = client.health()
        except RemoteError as exc:
            print(f"NOT CONNECTED: {exc}", file=sys.stderr)
            return 3
        print(f"CONNECTED: {client.url}  device={info.get('device')}  gpu={info.get('gpu')}  "
              f"busy={info.get('busy')}  queued={info.get('queued')}")
        return 0
    settings.set("server_url", client.url)
    settings.set("server_token", token or "")
    settings.sync()
    try:
        client.health()
    except RemoteError as exc:  # the window opens anyway and shows "NOT CONNECTED"; the server may start later
        QMessageBox.warning(None, "Calib-free-hands", f"{exc}\n\nThe program starts anyway and keeps trying.")
    from calibfreehands.app.main import apply_application_theme
    from calibfreehands.app.shell import AppShell
    from calibfreehands.media.provider import close_shared_media_providers

    apply_application_theme(app, settings.get("theme"))
    window = AppShell(settings, remote=client)
    window.show()
    app.aboutToQuit.connect(close_shared_media_providers)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
