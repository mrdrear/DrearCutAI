"""Premium dark-purple visual theme for DrearCut AI."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPalette, QPixmap
from PySide6.QtWidgets import QApplication

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
BG = "#0A0711"
BG_DEEP = "#07040D"
SURFACE = "#130F1F"
SURFACE_2 = "#1A1429"
SURFACE_3 = "#221A35"
BORDER = "#2B2140"
BORDER_SOFT = "#241B36"
TEXT = "#F5F1FF"
TEXT_SOFT = "#C9BFE3"
MUTED = "#9588B5"
MUTED_DARK = "#6F638C"
ACCENT = "#8B5CF6"
ACCENT_LIGHT = "#B69CFF"
ACCENT_DARK = "#6D3FE0"
MAGENTA = "#D946EF"
SUCCESS = "#34D399"
WARNING = "#FBBF24"
DANGER = "#FB7185"
INFO = "#60A5FA"


def resource_path(*parts: str) -> Path:
    from ..paths import resources_dir

    return resources_dir().joinpath(*parts)


def app_icon() -> QIcon:
    icon_path = resource_path("logo.svg")
    if icon_path.is_file():
        return QIcon(str(icon_path))
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.transparent)
        from PySide6.QtGui import QPainter, QLinearGradient, QBrush

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        gradient = QLinearGradient(0, 0, size, size)
        gradient.setColorAt(0, QColor(ACCENT))
        gradient.setColorAt(1, QColor(MAGENTA))
        painter.setBrush(QBrush(gradient))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(0, 0, size, size, size * 0.26, size * 0.26)
        painter.end()
        icon.addPixmap(pixmap)
    return icon


# ---------------------------------------------------------------------------
# Stylesheet
# ---------------------------------------------------------------------------
QSS = """
* {
    outline: none;
}
QWidget {
    color: #F5F1FF;
    font-family: "Segoe UI", "Inter", "Arial";
    font-size: 10pt;
    selection-background-color: #6D3FE0;
    selection-color: #FFFFFF;
}
QMainWindow, QWidget#appRoot, QWidget#pageRoot {
    background: #0A0711;
}
QToolTip {
    background: #1A1429;
    color: #F5F1FF;
    border: 1px solid #3B2D58;
    border-radius: 6px;
    padding: 6px 9px;
    font-size: 9pt;
}

/* ---------------- Scroll areas ---------------- */
QScrollArea, QScrollArea > QWidget > QWidget {
    background: transparent;
    border: none;
}
QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #372A50;
    border-radius: 4px;
    min-height: 36px;
}
QScrollBar::handle:vertical:hover { background: #514070; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QScrollBar:horizontal {
    background: transparent;
    height: 10px;
    margin: 2px;
}
QScrollBar::handle:horizontal {
    background: #372A50;
    border-radius: 4px;
    min-width: 36px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

/* ---------------- Sidebar ---------------- */
QFrame#sidebar {
    background: #0D0917;
    border-right: 1px solid #21182F;
}
QLabel#brandTitle {
    font-size: 16pt;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: 0.5px;
}
QLabel#brandSubtitle {
    color: #8F7FB0;
    font-size: 8.5pt;
    letter-spacing: 2px;
    text-transform: uppercase;
}
QLabel#sectionCaption {
    color: #6F638C;
    font-size: 8pt;
    font-weight: 700;
    letter-spacing: 1.6px;
}
QPushButton#navButton {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 10px;
    color: #B7AAD1;
    font-size: 10pt;
    font-weight: 500;
    text-align: left;
    padding: 10px 13px;
}
QPushButton#navButton:hover {
    background: #171122;
    color: #F5F1FF;
}
QPushButton#navButton:checked {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2A1B4A, stop:1 #1B1330);
    border: 1px solid #49337A;
    color: #FFFFFF;
    font-weight: 600;
}
QFrame#sidebarFooter {
    background: #120D1D;
    border: 1px solid #241B36;
    border-radius: 12px;
}

/* ---------------- Cards ---------------- */
QFrame#card {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #151022, stop:1 #110D1C);
    border: 1px solid #261D38;
    border-radius: 14px;
}
QFrame#card:hover { border: 1px solid #33264C; }
QFrame#cardSoft {
    background: #120E1C;
    border: 1px solid #20182F;
    border-radius: 12px;
}
QFrame#heroCard {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #221046, stop:0.48 #1B1235, stop:1 #120D20);
    border: 1px solid #422A70;
    border-radius: 18px;
}
QFrame#accentLine {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #8B5CF6, stop:1 #D946EF);
    border-radius: 2px;
}
QFrame#divider { background: #21182F; max-height: 1px; border: none; }
QFrame#vdivider { background: #21182F; max-width: 1px; border: none; }

/* ---------------- Typography ---------------- */
QLabel#pageTitle {
    font-size: 24pt;
    font-weight: 700;
    color: #FFFFFF;
}
QLabel#pageSubtitle { color: #998BB9; font-size: 10pt; }
QLabel#cardTitle { font-size: 13pt; font-weight: 600; color: #F7F3FF; }
QLabel#cardSubtitle { color: #998BB9; font-size: 9pt; }
QLabel#heroTitle {
    font-size: 27pt;
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.15;
}
QLabel#heroText { color: #C6B8E6; font-size: 10.5pt; }
QLabel#sectionTitle { font-size: 15pt; font-weight: 600; color: #F5F1FF; }
QLabel#muted { color: #9588B5; }
QLabel#tinyMuted { color: #7E719C; font-size: 8.5pt; }
QLabel#strong { font-weight: 600; color: #F5F1FF; }
QLabel#accentText { color: #B69CFF; font-weight: 600; }
QLabel#dangerText { color: #FB7185; }
QLabel#successText { color: #34D399; }
QLabel#mono { font-family: "Cascadia Mono", "Consolas"; font-size: 9pt; color: #B9ACD6; }

/* ---------------- Buttons ---------------- */
QPushButton {
    background: #1B142A;
    border: 1px solid #302448;
    border-radius: 9px;
    color: #E9E2FA;
    padding: 9px 16px;
    font-weight: 500;
}
QPushButton:hover { background: #241A38; border-color: #46336B; color: #FFFFFF; }
QPushButton:pressed { background: #170F25; }
QPushButton:disabled { color: #6C6182; background: #151020; border-color: #231B33; }
QPushButton[variant="primary"] {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7C4DFF, stop:1 #A855F7);
    border: 1px solid #A077FF;
    color: #FFFFFF;
    font-weight: 600;
    padding: 10px 20px;
}
QPushButton[variant="primary"]:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #8A5DFF, stop:1 #C05CFF);
}
QPushButton[variant="primary"]:disabled {
    background: #2A2140;
    border-color: #382A55;
    color: #8A7CA8;
}
QPushButton[variant="ghost"] {
    background: transparent;
    border: 1px solid transparent;
    color: #A293C2;
    padding: 7px 10px;
}
QPushButton[variant="ghost"]:hover { background: #1A1329; color: #FFFFFF; }
QPushButton[variant="danger"] {
    background: #2A1220;
    border: 1px solid #5B2338;
    color: #FF9DAE;
}
QPushButton[variant="danger"]:hover { background: #391729; border-color: #7D2E47; }
QPushButton[variant="success"] {
    background: #10251F;
    border: 1px solid #1F5B47;
    color: #6EE7B7;
}
QPushButton[variant="chip"] {
    background: #151020;
    border: 1px solid #2A2040;
    border-radius: 14px;
    color: #AFA2CB;
    padding: 6px 14px;
    font-size: 9pt;
}
QPushButton[variant="chip"]:hover { border-color: #533A86; color: #EADFFF; }
QPushButton[variant="chip"]:checked {
    background: #2A1B4A;
    border: 1px solid #7C4DFF;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#iconButton {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 5px;
    color: #A293C2;
}
QPushButton#iconButton:hover { background: #211830; color: #FFFFFF; }
QPushButton#linkButton {
    background: transparent;
    border: none;
    color: #B69CFF;
    padding: 2px;
    text-align: left;
    font-weight: 600;
}
QPushButton#linkButton:hover { color: #D7C4FF; text-decoration: underline; }

/* ---------------- Inputs ---------------- */
QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: #100C19;
    border: 1px solid #2B2140;
    border-radius: 8px;
    color: #F3EEFF;
    padding: 8px 10px;
    selection-background-color: #6D3FE0;
}
QLineEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border: 1px solid #7C4DFF;
}
QLineEdit:disabled, QSpinBox:disabled, QComboBox:disabled { color: #6F638C; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox::down-arrow {
    image: none;
    width: 0;
    height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid #A293C2;
    margin-right: 9px;
}
QComboBox QAbstractItemView {
    background: #171122;
    border: 1px solid #32254E;
    border-radius: 8px;
    color: #F3EEFF;
    selection-background-color: #3A2860;
    padding: 4px;
    outline: none;
}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {
    width: 0;
    border: none;
}
QCheckBox { color: #C9BFE3; spacing: 8px; }
QCheckBox::indicator {
    width: 17px;
    height: 17px;
    border-radius: 5px;
    border: 1px solid #3A2C56;
    background: #100C19;
}
QCheckBox::indicator:hover { border-color: #6D4BA8; }
QCheckBox::indicator:checked {
    background: #7C4DFF;
    border: 1px solid #A077FF;
    image: url(__CHECK__);
}
QRadioButton { color: #C9BFE3; spacing: 8px; }
QRadioButton::indicator {
    width: 16px; height: 16px; border-radius: 8px;
    border: 1px solid #3A2C56; background: #100C19;
}
QRadioButton::indicator:checked { background: #7C4DFF; border: 4px solid #C9B6FF; }
QSlider::groove:horizontal {
    height: 4px;
    background: #2A2040;
    border-radius: 2px;
}
QSlider::sub-page:horizontal { background: #7C4DFF; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #FFFFFF;
    width: 16px;
    margin: -6px 0;
    border-radius: 8px;
}
QSlider::handle:horizontal:hover { background: #E8DDFF; }

/* ---------------- Progress ---------------- */
QProgressBar {
    background: #191226;
    border: 1px solid #2A2040;
    border-radius: 6px;
    text-align: center;
    color: #E9E2FA;
    font-size: 8.5pt;
    min-height: 16px;
    max-height: 16px;
}
QProgressBar::chunk {
    border-radius: 5px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7C4DFF, stop:1 #D946EF);
}
QProgressBar#thin { max-height: 6px; min-height: 6px; border-radius: 3px; }
QProgressBar#thin::chunk { border-radius: 3px; }

/* ---------------- Tabs ---------------- */
QTabWidget::pane { border: none; background: transparent; }
QTabBar::tab {
    background: transparent;
    color: #8F82AD;
    padding: 9px 16px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 500;
}
QTabBar::tab:hover { color: #E4DAF6; }
QTabBar::tab:selected {
    color: #FFFFFF;
    border-bottom: 2px solid #8B5CF6;
    font-weight: 600;
}

/* ---------------- Dialogs ---------------- */
QDialog { background: #0D0916; }
QMessageBox { background: #0D0916; }
QDialogButtonBox QPushButton { min-width: 90px; }

/* ---------------- Menus ---------------- */
QMenu {
    background: #171122;
    border: 1px solid #32254E;
    border-radius: 10px;
    padding: 6px;
    color: #E9E2FA;
}
QMenu::item { padding: 7px 22px 7px 12px; border-radius: 6px; }
QMenu::item:selected { background: #2E2049; }
QMenu::separator { height: 1px; background: #2B2140; margin: 5px 8px; }

/* ---------------- Tables / lists ---------------- */
QListWidget, QTableWidget, QTreeWidget {
    background: transparent;
    border: none;
    outline: none;
}
QListWidget::item { border: none; padding: 0; }
QHeaderView::section {
    background: #140F20;
    color: #9588B5;
    border: none;
    padding: 8px;
}

/* ---------------- Status bar ---------------- */
QStatusBar {
    background: #0A0711;
    color: #8F82AD;
    border-top: 1px solid #1D1530;
    font-size: 9pt;
}
QStatusBar::item { border: none; }

/* ---------------- Tooltips / misc ---------------- */
QLabel#badge {
    background: #211834;
    border: 1px solid #34264D;
    border-radius: 9px;
    color: #C3B6DD;
    padding: 3px 9px;
    font-size: 8.5pt;
}
QLabel#badge[role="success"] { background: #10251F; border-color: #1F5B47; color: #6EE7B7; }
QLabel#badge[role="warning"] { background: #2B2110; border-color: #5D4A1D; color: #FCD34D; }
QLabel#badge[role="danger"] { background: #2A1220; border-color: #5B2338; color: #FDA4AF; }
QLabel#badge[role="accent"] { background: #241640; border-color: #4C3482; color: #C4B5FD; }
QLabel#badge[role="info"] { background: #101E2E; border-color: #23425F; color: #93C5FD; }

QFrame#dropZone {
    background: #0F0B18;
    border: 1.5px dashed #3A2C56;
    border-radius: 14px;
}
QFrame#dropZone[dragActive="true"] {
    background: #1B1230;
    border: 1.5px dashed #A78BFA;
}
QFrame#thumbFrame {
    background: #0B0812;
    border: 1px solid #2A2040;
    border-radius: 10px;
}
QFrame#rowCard {
    background: #120E1C;
    border: 1px solid #221A35;
    border-radius: 12px;
}
QFrame#rowCard:hover { background: #171125; border-color: #34264F; }
QFrame#warningBanner {
    background: #251A10;
    border: 1px solid #57401C;
    border-radius: 10px;
}
QFrame#infoBanner {
    background: #101A2C;
    border: 1px solid #233E5C;
    border-radius: 10px;
}
QFrame#successBanner {
    background: #10231E;
    border: 1px solid #1D5140;
    border-radius: 10px;
}
QFrame#dangerBanner {
    background: #28111C;
    border: 1px solid #572236;
    border-radius: 10px;
}
QFrame#toast {
    background: #1C1430;
    border: 1px solid #4A3577;
    border-radius: 12px;
}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(BG))
    palette.setColor(QPalette.WindowText, QColor(TEXT))
    palette.setColor(QPalette.Base, QColor(SURFACE))
    palette.setColor(QPalette.AlternateBase, QColor(SURFACE_2))
    palette.setColor(QPalette.ToolTipBase, QColor(SURFACE_2))
    palette.setColor(QPalette.ToolTipText, QColor(TEXT))
    palette.setColor(QPalette.Text, QColor(TEXT))
    palette.setColor(QPalette.Button, QColor(SURFACE_2))
    palette.setColor(QPalette.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.BrightText, QColor("#FFFFFF"))
    palette.setColor(QPalette.Link, QColor(ACCENT_LIGHT))
    palette.setColor(QPalette.Highlight, QColor(ACCENT))
    palette.setColor(QPalette.HighlightedText, QColor("#FFFFFF"))
    palette.setColor(QPalette.Disabled, QPalette.Text, QColor(MUTED_DARK))
    palette.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(MUTED_DARK))
    app.setPalette(palette)

    check_icon = resource_path("check.svg")
    qss = QSS.replace("__CHECK__", check_icon.as_posix()) if check_icon.is_file() else QSS.replace("__CHECK__", "")
    app.setStyleSheet(qss)

    font = QFont("Segoe UI", 10)
    font.setHintingPreference(QFont.PreferFullHinting)
    app.setFont(font)
    app.setWindowIcon(app_icon())


def make_font(size: int, weight: int = QFont.Normal) -> QFont:
    font = QFont("Segoe UI", size)
    font.setWeight(QFont.Weight(weight))
    return font


def button(text: str, variant: str = "", tooltip: str = "") -> "QPushButton":
    from PySide6.QtWidgets import QPushButton

    widget = QPushButton(text)
    if variant:
        widget.setProperty("variant", variant)
        widget.setCursor(Qt.PointingHandCursor)
    if tooltip:
        widget.setToolTip(tooltip)
    return widget


def accent_pixmap(width: int, height: int, radius: int = 0) -> QPixmap:
    from PySide6.QtGui import QBrush, QLinearGradient, QPainter

    pixmap = QPixmap(width, height)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    gradient = QLinearGradient(0, 0, width, height)
    gradient.setColorAt(0, QColor(ACCENT))
    gradient.setColorAt(1, QColor(MAGENTA))
    painter.setBrush(QBrush(gradient))
    painter.setPen(Qt.NoPen)
    painter.drawRoundedRect(0, 0, width, height, radius, radius)
    painter.end()
    return pixmap
