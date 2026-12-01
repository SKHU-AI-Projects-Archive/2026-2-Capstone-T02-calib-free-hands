"""The list of recordings on the capture page, laid out like a Windows Explorer window in the details view.

Columns: Name, Date modified, Type, Size. A work is a folder ("File folder") and its videos are the files under it
(``checkerboard.mp4``, ``calibration.mp4``, ``work_01.mp4`` ... "MP4 video", size in KB as Explorer shows it). Click a
header to sort (newest first to begin with); double-click a video to play it, a folder to open it; the right button
offers the same. The record behind the list is ``history.py``.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QMenu, QTreeWidget, QTreeWidgetItem

from calibfreehands.app.i18n import language, tr
from calibfreehands.app.theme import FONT_MONO, current_palette

from .history import Entry

COLUMNS = ("Name", "Date modified", "Type", "Size")
SORT_ROLE = Qt.ItemDataRole.UserRole + 1
PATH_ROLE = Qt.ItemDataRole.UserRole


def explorer_date(when: datetime) -> str:
    """'2026-11-24 12:32 PM' (English) or '2026-11-24 오후 12:32' (Korean), like the Explorer column."""
    hour = when.hour % 12 or 12
    ampm = tr("AM" if when.hour < 12 else "PM")
    clock = f"{hour}:{when.minute:02d}"
    day = when.strftime("%Y-%m-%d")
    return f"{day} {ampm} {clock}" if language() == "ko" else f"{day} {clock} {ampm}"


def explorer_size(path: Path) -> tuple[str, int]:
    """('20,480 KB', bytes): Explorer rounds up to whole kilobytes. ('', 0) when the file is not there."""
    try:
        size = path.stat().st_size
    except OSError:
        return "", 0
    return f"{math.ceil(size / 1024):,} KB", size


ICON = 18
KIND_OF_FILE = {"checkerboard.mp4": "checkerboard", "calibration.mp4": "calibration"}


def _canvas() -> tuple[QPixmap, QPainter]:
    pixmap = QPixmap(ICON * 2, ICON * 2)  # drawn at twice the size: sharp on a high-resolution screen
    pixmap.setDevicePixelRatio(2.0)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    return pixmap, painter


def folder_icon(color: str) -> QIcon:
    """A flat folder (a tab and a body with round corners) in the app's amber."""
    pixmap, painter = _canvas()
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    tab = QPainterPath()
    tab.addRoundedRect(QRectF(1.5, 3.0, 7.0, 4.5), 1.5, 1.5)
    body = QPainterPath()
    body.addRoundedRect(QRectF(1.5, 5.2, 15.0, 10.0), 2.0, 2.0)
    painter.drawPath(tab.united(body))
    painter.end()
    return QIcon(pixmap)


def video_icon(color: str) -> QIcon:
    """A flat clip: a rounded frame with a play triangle, coloured by the kind of video."""
    pixmap, painter = _canvas()
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(color), 1.6))
    painter.drawRoundedRect(QRectF(2.0, 3.0, 14.0, 12.0), 2.5, 2.5)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    painter.drawPolygon(QPolygonF([QPointF(7.4, 6.2), QPointF(7.4, 11.8), QPointF(12.0, 9.0)]))
    painter.end()
    return QIcon(pixmap)


def kind_color(file_name: str) -> str:
    palette = current_palette()
    kind = KIND_OF_FILE.get(file_name, "work")
    return {"checkerboard": palette.text_dim, "calibration": "#5FC2DF", "work": palette.ok}[kind]


class _Row(QTreeWidgetItem):
    """A row that sorts by the value of its column (a date by time, a size by bytes), not by its text."""

    def __lt__(self, other: QTreeWidgetItem) -> bool:  # noqa: D105 - Qt
        column = self.treeWidget().sortColumn() if self.treeWidget() else 0
        a, b = self.data(column, SORT_ROLE), other.data(column, SORT_ROLE)
        if a is None or b is None:
            a, b = self.text(column).lower(), other.text(column).lower()
        return a < b


class HistoryView(QTreeWidget):
    play_requested = Signal(str)     # path of a video
    folder_requested = Signal(str)   # path of a folder

    def __init__(self) -> None:
        super().__init__()
        self.setColumnCount(len(COLUMNS))
        self.setRootIsDecorated(False)      # the works stay open, like the group lines of a list: no arrows
        self.setItemsExpandable(False)
        self.setIndentation(14)
        self.setUniformRowHeights(True)
        self.setAlternatingRowColors(False)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setIconSize(QSize(ICON, ICON))
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setSortingEnabled(True)
        self.itemDoubleClicked.connect(self._double_clicked)
        self.customContextMenuRequested.connect(self._menu)
        header = self.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2, 3):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        header.setSortIndicatorShown(True)
        header.setMinimumSectionSize(60)
        self.sortByColumn(1, Qt.SortOrder.DescendingOrder)   # newest first, until a header is clicked
        self.apply_theme()
        self.retranslate()

    def apply_theme(self) -> None:
        """The list in the look of the other cards: the surface colour, a hairline outline with round corners, a dim bold
        small header like the captions, roomy rows, a soft hover, no focus frame."""
        p = current_palette()
        self.setStyleSheet(f"""
            QTreeWidget {{ background: {p.surface}; border: 1px solid {p.outline}; border-radius: 8px; outline: 0;
                           padding: 2px; }}
            QTreeWidget::item {{ height: 32px; padding: 0 4px; border: none; border-radius: 6px; }}
            QTreeWidget::item:hover {{ background: {p.surface_alt}; }}
            QTreeWidget::item:selected {{ background: {p.outline}; color: {p.text}; }}
            QHeaderView {{ background: {p.surface}; border: none; }}
            QHeaderView::section {{ background: {p.surface}; color: {p.text_dim}; font-size: 8.5pt; font-weight: 700;
                                    border: none; border-bottom: 1px solid {p.outline}; padding: 8px 10px; }}
            """)
        self._folder_icon = folder_icon(p.warn)

    def retranslate(self) -> None:
        self.setHeaderLabels([tr(name) for name in COLUMNS])
        self.headerItem().setData(3, Qt.ItemDataRole.TextAlignmentRole,
                                  int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter))

    # ---- content -------------------------------------------------------------------------------------------------
    def set_entries(self, entries: list[Entry]) -> None:
        """Fill the list: one folder row per work, a file row per video under it."""
        column, order = self.sortColumn(), self.header().sortIndicatorOrder()  # keeps the sorting the user chose
        self.setSortingEnabled(False)
        self.clear()
        self.apply_theme()  # the theme may have changed since the last time
        palette = current_palette()
        dim, gone = QBrush(QColor(palette.text_dim)), QBrush(QColor(palette.idle))
        group_fill = QBrush(QColor(palette.surface_alt))
        bold, mono = QFont(self.font()), QFont(FONT_MONO)
        bold.setBold(True)
        mono.setPointSizeF(self.font().pointSizeF() * 0.95)
        groups: dict[str, list[Entry]] = {}
        for entry in entries:
            groups.setdefault(entry.folder, []).append(entry)
        for folder, items in groups.items():
            folder_path = Path(items[0].file).parent
            newest = max(entry.stamp for entry in items)
            top = _Row([folder, explorer_date(newest), tr("File folder"), ""])
            top.setIcon(0, self._folder_icon)
            top.setData(0, PATH_ROLE, str(folder_path))
            for c in range(len(COLUMNS)):  # a work is a group line: bold name, a soft band behind the whole line
                top.setBackground(c, group_fill)
                top.setForeground(c, dim)
            top.setForeground(0, QBrush(QColor(palette.text)))
            top.setFont(0, bold)
            top.setData(0, Qt.ItemDataRole.UserRole + 2, "folder")
            top.setData(1, SORT_ROLE, newest.timestamp())
            top.setToolTip(0, str(folder_path))
            for entry in items:
                path = Path(entry.file)
                size_text, size = explorer_size(path)
                row = _Row([path.name, explorer_date(entry.stamp), tr("MP4 video"), size_text])
                row.setIcon(0, video_icon(kind_color(path.name)))
                for c in (1, 2, 3):
                    row.setForeground(c, dim)
                row.setFont(3, mono)
                row.setData(0, PATH_ROLE, entry.file)
                row.setData(0, Qt.ItemDataRole.UserRole + 2, "video" if size_text else "missing")
                row.setData(1, SORT_ROLE, entry.stamp.timestamp())
                row.setData(3, SORT_ROLE, size)
                row.setData(3, Qt.ItemDataRole.TextAlignmentRole,
                            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter))
                tip = tr(entry.summary) if entry.summary else ""
                if not size_text:  # moved or deleted since: still listed, dimmed
                    tip = f"{tr('The file is gone')}  {tip}".strip()
                    for c in range(len(COLUMNS)):
                        row.setForeground(c, gone)
                    row.setIcon(0, video_icon(palette.idle))
                for c in range(len(COLUMNS)):
                    row.setToolTip(c, tip)
                top.addChild(row)
            self.addTopLevelItem(top)
            top.setExpanded(True)
        self.setSortingEnabled(True)
        self.sortByColumn(column, order)

    # ---- reading it back (for the page and the tests) ------------------------------------------------------------
    def folders(self) -> list[str]:
        return [self.topLevelItem(i).text(0) for i in range(self.topLevelItemCount())]

    def files(self) -> list[tuple[str, ...]]:
        """The rows of the videos, top to bottom, as the tuples of their column texts."""
        rows = []
        for i in range(self.topLevelItemCount()):
            top = self.topLevelItem(i)
            for j in range(top.childCount()):
                child = top.child(j)
                rows.append(tuple(child.text(c) for c in range(len(COLUMNS))))
        return rows

    # ---- using it ------------------------------------------------------------------------------------------------
    def _kind(self, item: QTreeWidgetItem) -> str:
        return item.data(0, Qt.ItemDataRole.UserRole + 2)

    def _double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        path = item.data(0, PATH_ROLE)
        if not path:
            return
        if self._kind(item) == "folder":
            self.folder_requested.emit(path)
        elif self._kind(item) == "video":
            self.play_requested.emit(path)

    def _menu(self, position: QPoint) -> None:
        item = self.itemAt(position)
        if item is None:
            return
        path = item.data(0, PATH_ROLE)
        menu = QMenu(self)
        play = menu.addAction(tr("Play")) if self._kind(item) == "video" else None
        folder = menu.addAction(tr("Open folder"))
        chosen = menu.exec(self.viewport().mapToGlobal(position))
        if chosen is None:
            return
        if chosen is play:
            self.play_requested.emit(path)
        elif chosen is folder:
            self.folder_requested.emit(path if self._kind(item) == "folder" else str(Path(path).parent))
