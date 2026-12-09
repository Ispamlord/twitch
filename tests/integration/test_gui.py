import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")


def test_gui_constructs_and_closes(qt_app):
    from PySide6.QtWidgets import QApplication

    from video_highlight.core.config import AppConfig
    from video_highlight.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow(AppConfig())
    window.show()
    app.processEvents()
    assert window.run_button.isEnabled()
    window.close()
    from PySide6.QtTest import QTest

    for _ in range(50):
        if window.safe_close:
            break
        QTest.qWait(20)
    assert window.safe_close
