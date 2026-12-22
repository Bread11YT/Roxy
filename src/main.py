"""Application entrypoint with single-instance lock and pre-launch 2D/3D chooser."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QDialog

from .companion_window import CompanionWindow
from .config import load_settings
from .widgets import CharacterSelectDialog

SERVER_NAME = "NeoPatisserieDesktopCompanion_SingleInstance"


def _parse_cli_mode(argv: list[str]) -> str | None:
    if "--2d" in argv:
        return "2d"
    if "--3d" in argv:
        return "3d"
    if "--mode" in argv:
        idx = argv.index("--mode")
        if idx + 1 < len(argv) and argv[idx + 1].lower() in ("2d", "3d"):
            return argv[idx + 1].lower()
    return None


def main() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("Neo Patisserie Companion")

    # Prevent duplicate instances when double-clicking shortcut repeatedly
    probe = QLocalSocket()
    probe.connectToServer(SERVER_NAME)
    if probe.waitForConnected(200):
        probe.write(b"ping")
        probe.waitForBytesWritten(200)
        probe.close()
        return 0

    chosen_mode = _parse_cli_mode(sys.argv[1:])
    if chosen_mode is None:
        settings = load_settings()
        dlg = CharacterSelectDialog(initial_mode=settings.character_mode or "3d")
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return 0
        chosen_mode = dlg.selected_mode

    server = QLocalServer()
    QLocalServer.removeServer(SERVER_NAME)
    server.listen(SERVER_NAME)

    win = CompanionWindow(character_mode=chosen_mode)

    def _on_second_launch() -> None:
        sock = server.nextPendingConnection()
        if sock is not None:
            sock.waitForReadyRead(100)
            sock.close()
        win.notify_already_running()

    server.newConnection.connect(_on_second_launch)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
