"""The client program does not start without the server: no window, nothing remembered, and it asks again."""

import pytest
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox

from calibfreehands.app.settings import AppSettings
from calibfreehands.client import __main__ as client_main
from calibfreehands.remote import client as remote_client
from calibfreehands.remote.client import RemoteError


class Harness:
    def __init__(self, monkeypatch, tmp_path, qapp, reachable=()):
        self.reachable = set(reachable)      # addresses (as normalised) that answer
        self.errors, self.questions, self.windows, self.answers = [], [], [], []
        self.settings = AppSettings(tmp_path / "client.ini")
        owner = self

        def health(client_self, timeout=5.0):
            if client_self.url not in owner.reachable:
                raise RemoteError("unreachable", f"No answer from {client_self.url}")
            return {"device": "cuda", "gpu": "GPU", "busy": False, "queued": 0}

        class Window:
            def __init__(self, settings, remote=None):
                owner.windows.append(remote.url)

            def show(self):
                pass

        monkeypatch.setattr(remote_client.RemoteClient, "health", health)
        monkeypatch.setattr("calibfreehands.app.settings.AppSettings", lambda: self.settings)
        monkeypatch.setattr("calibfreehands.app.shell.AppShell", Window)
        monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: self.errors.append(a[2])))

        def get_text(parent, title, label, echo=None, text=""):
            self.questions.append(text)
            return self.answers.pop(0) if self.answers else ("", False)

        monkeypatch.setattr(QInputDialog, "getText", staticmethod(get_text))
        monkeypatch.setattr(QApplication, "exec", lambda *a: 0)


def test_a_server_that_does_not_answer_stops_the_start_and_remembers_nothing(monkeypatch, tmp_path, qapp):
    h = Harness(monkeypatch, tmp_path, qapp)
    assert client_main.main(["--server", "192.168.0.10:8765", "--token", "t"]) == 3
    assert len(h.errors) == 1 and h.windows == [] and h.questions == []   # no window, no second question
    assert h.settings.get("server_url") == ""                              # the wrong address is not saved


def test_a_remembered_address_that_does_not_answer_is_asked_again_and_cancelling_ends(monkeypatch, tmp_path, qapp):
    h = Harness(monkeypatch, tmp_path, qapp)
    h.settings.set("server_url", "http://10.0.0.5:8765")
    h.answers = [("", False)]                                              # the person cancels the box
    assert client_main.main([]) == 1
    assert len(h.errors) == 1 and h.windows == []
    assert h.questions == ["http://10.0.0.5:8765"]                         # the box came with the old address filled in
    assert h.settings.get("server_url") == "http://10.0.0.5:8765"          # (untouched)


def test_a_corrected_code_starts_the_program_and_is_remembered(monkeypatch, tmp_path, qapp):
    h = Harness(monkeypatch, tmp_path, qapp, reachable={"http://10.0.0.9:8765"})
    h.settings.set("server_url", "http://10.0.0.5:8765")
    h.answers = [("10.0.0.9:8765#secret", True)]
    assert client_main.main([]) == 0
    assert h.windows == ["http://10.0.0.9:8765"]
    assert h.settings.get("server_url") == "http://10.0.0.9:8765" and h.settings.get("server_token") == "secret"
    assert len(h.errors) == 1                                              # only the first, wrong one was reported


def test_a_reachable_server_starts_the_program_without_questions(monkeypatch, tmp_path, qapp):
    h = Harness(monkeypatch, tmp_path, qapp, reachable={"http://10.0.0.5:8765"})
    h.settings.set("server_url", "http://10.0.0.5:8765")
    assert client_main.main([]) == 0
    assert h.windows == ["http://10.0.0.5:8765"] and h.errors == [] and h.questions == []


def test_check_only_reports_and_never_opens_a_box(monkeypatch, tmp_path, qapp, capsys):
    h = Harness(monkeypatch, tmp_path, qapp)
    assert client_main.main(["--check", "--server", "10.0.0.5:8765"]) == 3
    assert h.errors == [] and h.questions == [] and "NOT CONNECTED" in capsys.readouterr().err
