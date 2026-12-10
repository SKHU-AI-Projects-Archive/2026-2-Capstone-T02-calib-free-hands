"""Start the client program: ``python -m calibfreehands.client --server http://<server>:8765 [--token T]``.

Without ``--server`` the address of the last run is used; when there is none the program asks for it. The address
and the token are remembered for the next run (once the server has answered).

The program does not start without a connection to the server: a hand video that cannot be calibrated is of no use.
When the server does not answer the program says so and asks for the address again (or ends, when the address
was given on the command line).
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


def ask_for_server(url: str, token: str) -> tuple[str, str] | None:
    """Ask for the server's connection code (``address#token``) or, when only an address is given, for the token.
    ``url`` and ``token`` are filled in (the last ones). None when the person cancels."""
    from PySide6.QtWidgets import QInputDialog, QLineEdit

    from calibfreehands.app.i18n import tr

    example = f"192.168.0.10:{P.DEFAULT_PORT}#token"
    url, ok = QInputDialog.getText(None, "Calib-free-hands", tr("Connection code printed by the server") + "\n"
                                   + tr("(e.g. {example}, or just the address):").format(example=example),
                                   QLineEdit.EchoMode.Normal, url)
    if not ok or not url.strip():
        return None
    if "#" in url:  # the one-line code: <address>#<token>
        url, token = (part.strip() for part in url.split("#", 1))
        return url, token
    token, ok = QInputDialog.getText(None, "Calib-free-hands", tr("Access token (empty if the server has none):"),
                                     QLineEdit.EchoMode.Normal, token)
    return (url.strip(), token) if ok else None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QMessageBox

    from calibfreehands.app.i18n import set_language, tr
    from calibfreehands.app.settings import AppSettings
    from calibfreehands.remote.client import RemoteClient, RemoteError, normalise_url

    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    settings = AppSettings()
    set_language(settings.get("language"))   # the start windows come before the program window: Korean unless chosen otherwise
    url = args.server or str(settings.get("server_url"))
    token = args.token if args.token is not None else str(settings.get("server_token"))
    must_ask = not url
    while True:
        if must_ask and not args.check:
            answer = ask_for_server(url, token)
            if answer is None:
                return 1
            url, token = answer
        try:
            client = RemoteClient(normalise_url(url), token or None)
            info = client.health()
            break
        except RemoteError as exc:
            print(f"NOT CONNECTED: {exc}", file=sys.stderr)
            if args.check:
                return 3
            QMessageBox.critical(None, "Calib-free-hands", f"{exc}\n\n" + tr(
                "The program cannot start without the server: a hand video cannot be calibrated without it. "
                "Check that the server is running (run_server.ps1) and that the code is right."))
            if args.server:
                return 3   # the address came from the command line: asking again would not change it
            must_ask = True   # the saved (or typed) code did not answer: ask again, with it filled in
    if args.check:
        print(f"CONNECTED: {client.url}  device={info.get('device')}  gpu={info.get('gpu')}  "
              f"busy={info.get('busy')}  queued={info.get('queued')}")
        return 0
    settings.set("server_url", client.url)   # remembered only once the server has answered
    settings.set("server_token", token or "")
    settings.sync()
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
