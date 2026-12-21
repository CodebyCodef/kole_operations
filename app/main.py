"""Entry point.

Order matters: ``QT_API`` has to be in the environment before qtpy (and through
it pyvistaqt) picks a binding, so ``app.config`` is imported first and nothing
else touches Qt before it.
"""

from __future__ import annotations

import sys

from . import config  # noqa: F401  -- sets QT_API, creates the user folder
from .utils.logger import get_logger, setup_logging
from .utils.settings import Settings


def main(argv: list[str] | None = None) -> int:
    setup_logging(verbose="--verbose" in (argv or sys.argv))
    log = get_logger("main")

    from PySide6.QtWidgets import QApplication

    from .ui.main_window import MainWindow

    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(config.APP_NAME)
    app.setApplicationVersion(config.APP_VERSION)

    settings = Settings.load()
    window = MainWindow(settings)
    window.show()

    log.info("started %s %s", config.APP_NAME, config.APP_VERSION)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
