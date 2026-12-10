import os

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication


@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
    app = QApplication.instance() or QApplication([])
    return app


@pytest.fixture(autouse=True)
def english_by_default(request, monkeypatch):
    """The program starts in Korean, but the tests are written against the English texts: they use English unless a
    test says ``@pytest.mark.real_language_default`` (it then sees the default a user gets)."""
    if request.node.get_closest_marker("real_language_default") is None:
        from calibfreehands.app.settings import AppSettings
        monkeypatch.setitem(AppSettings.defaults, "language", "en")


def pytest_configure(config):
    config.addinivalue_line("markers", "real_language_default: do not force English as the default language")
