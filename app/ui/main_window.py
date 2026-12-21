"""Application shell: header, four tabs, theme and language."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QLabel,
                               QMainWindow, QPushButton, QTabWidget,
                               QVBoxLayout, QWidget)

from ..config import (APP_NAME, APP_VERSION, LANGUAGES, QSS_PATH, THEME_DARK,
                      THEME_LIGHT)
from ..utils.i18n import set_language, t
from ..utils.logger import get_logger
from ..utils.settings import Settings
from .page_kole import KolePage
from .page_occlusion import OcclusionPage
from .page_repair import RepairPage
from .page_split import SplitPage

__all__ = ["MainWindow"]

log = get_logger("window")


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__()
        self.settings = settings or Settings.load()
        set_language(self.settings.language)

        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")
        self.resize(self.settings.window_width, self.settings.window_height)
        self.setMinimumSize(1100, 720)

        self.kole = KolePage(self)
        self.occlusion = OcclusionPage(self)
        self.repair = RepairPage(self)
        self.split = SplitPage(self)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("tabs")
        self.tabs.addTab(self.kole, t("tab.kole"))
        self.tabs.addTab(self.occlusion, t("tab.occlusion"))
        self.tabs.addTab(self.repair, t("tab.repair"))
        self.tabs.addTab(self.split, t("tab.split"))

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_header())
        root.addWidget(self.tabs, 1)
        self.setCentralWidget(central)

        for page in (self.kole, self.occlusion, self.repair, self.split):
            page.status_message.connect(self._on_status)

        self.statusBar().showMessage(t("status.ready"))
        self._apply_theme(self.settings.theme)

    # ----------------------------------------------------------------- header
    def _build_header(self) -> QWidget:
        header = QFrame()
        header.setObjectName("header")
        row = QHBoxLayout(header)
        row.setContentsMargins(18, 10, 18, 10)
        row.setSpacing(12)

        title = QLabel(APP_NAME)
        title.setObjectName("appTitle")
        row.addWidget(title)

        subtitle = QLabel(t("app.subtitle"))
        subtitle.setObjectName("muted")
        row.addWidget(subtitle)

        row.addStretch(1)

        self.btn_theme = QPushButton(
            t("theme.dark") if self.settings.theme == THEME_LIGHT else t("theme.light"))
        self.btn_theme.setObjectName("ghost")
        self.btn_theme.setCursor(Qt.PointingHandCursor)
        self.btn_theme.clicked.connect(self._toggle_theme)
        row.addWidget(self.btn_theme)

        self.combo_lang = QComboBox()
        for code, name in LANGUAGES.items():
            self.combo_lang.addItem(name, code)
        index = self.combo_lang.findData(self.settings.language)
        self.combo_lang.setCurrentIndex(max(0, index))
        self.combo_lang.currentIndexChanged.connect(self._change_language)
        row.addWidget(self.combo_lang)

        version = QLabel(f"v{APP_VERSION}")
        version.setObjectName("muted")
        row.addWidget(version)
        return header

    # ------------------------------------------------------------------ theme
    def _toggle_theme(self) -> None:
        new = THEME_DARK if self.settings.theme == THEME_LIGHT else THEME_LIGHT
        self.settings.theme = new
        self._apply_theme(new)

    def _apply_theme(self, theme: str) -> None:
        dark = theme == THEME_DARK
        qss = QSS_PATH.read_text(encoding="utf-8") if QSS_PATH.exists() else ""
        self.setStyleSheet(qss + ("\n" + _DARK_OVERRIDES if dark else ""))
        self.btn_theme.setText(t("theme.light") if dark else t("theme.dark"))
        for page in (self.kole, self.occlusion, self.repair, self.split):
            page.viewer.apply_theme(dark)

    # --------------------------------------------------------------- language
    def _change_language(self, index: int) -> None:
        code = self.combo_lang.itemData(index)
        if code == self.settings.language:
            return
        self.settings.language = code
        self._on_status(t("lang.restart"))

    def _on_status(self, message: str) -> None:
        self.statusBar().showMessage(message, 8000)

    # ------------------------------------------------------------------- exit
    def closeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self.settings.window_width = self.width()
        self.settings.window_height = self.height()
        self.settings.depth_mm = self.kole.depth_slider.value() / 10.0
        self.settings.mode = "thin" if self.kole.radio_thin.isChecked() else "normal"
        self.settings.extra_smooth = self.kole.chk_extra.isChecked()
        self.settings.aprox = self.kole.chk_aprox.isChecked()
        try:
            self.settings.save()
        except OSError:
            log.exception("could not save settings")
        super().closeEvent(event)


_DARK_OVERRIDES = """
QWidget { background: #1b1f27; color: #e6e9ef; }
QFrame#header, QFrame#footer { background: #141821; }
QWidget#sidePanel { background: #20252f; }
QTabBar::tab { background: #262c38; color: #cfd6e4; }
QTabBar::tab:selected { background: #2f7fed; color: white; }
QPushButton { background: #2a3140; color: #e6e9ef; border-color: #3a4353; }
QPushButton#primary { background: #2f7fed; color: white; }
QLineEdit, QPlainTextEdit, QListWidget, QComboBox, QDoubleSpinBox {
    background: #151a22; color: #e6e9ef; border-color: #3a4353; }
QSlider::groove:horizontal { background: #3a4353; }
"""
