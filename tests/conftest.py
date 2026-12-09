import shutil
from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="session")
def qt_app():
    """Qt requires exactly one QApplication lifetime per test process."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    # Offscreen Windows does not always discover the system font directory.
    from PySide6.QtCore import QStandardPaths
    from PySide6.QtGui import QFont, QFontDatabase

    for location in QStandardPaths.standardLocations(QStandardPaths.StandardLocation.FontsLocation):
        font = Path(location) / "segoeui.ttf"
        if font.exists():
            QFontDatabase.addApplicationFont(str(font))
            app.setFont(QFont("Segoe UI", 9))
            break
    yield app
    app.processEvents()


@pytest.fixture(autouse=True, scope="session")
def limited_threads():
    torch.set_num_threads(2)


@pytest.fixture
def media_tools():
    binaries = {}
    for name in ("ffmpeg", "ffprobe"):
        executable = shutil.which(name)
        if executable is None:
            candidates = list(Path(".tools/ffmpeg").glob(f"*/bin/{name}.exe"))
            executable = str(candidates[0].resolve()) if candidates else None
        if executable is None:
            pytest.skip(f"{name} not installed")
        binaries[name] = executable
    return binaries
