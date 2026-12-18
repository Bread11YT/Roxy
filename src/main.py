"""Application entrypoint with single-instance lock for Neo Patisserie Companion."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication

from .companion_window import CompanionWindow

SERVER_NAME = "NeoPatisserieDesktopCompanion_SingleInstance"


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

    server = QLocalServer()
    QLocalServer.removeServer(SERVER_NAME)
    server.listen(SERVER_NAME)

    win = CompanionWindow()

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
