from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import List, Optional, Tuple

import pyembroidery as pe
from pyembroidery.EmbFunctions import decode_embroidery_command
from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QTransform
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QTabWidget,
)


# ---- Core model (yours, independent of pyembroidery) ----

class Cmd(IntEnum):
    STITCH = 0
    JUMP = 1
    TRIM = 2
    STOP = 3
    COLOR_CHANGE = 4
    END = 5
    NEEDLE_SET = 6
    NO_COMMAND = 7  # internal convenience


# Map pyembroidery's command constants to our Cmd
_PE_TO_CMD = {
    pe.STITCH: Cmd.STITCH,
    pe.JUMP: Cmd.JUMP,
    pe.TRIM: Cmd.TRIM,
    pe.STOP: Cmd.STOP,
    pe.COLOR_CHANGE: Cmd.COLOR_CHANGE,
    pe.END: Cmd.END,
    pe.NEEDLE_SET: Cmd.NEEDLE_SET,
    pe.NO_COMMAND: Cmd.NO_COMMAND,
}

_CMD_TO_PE = {v: k for k, v in _PE_TO_CMD.items()}


@dataclass
class Stitch:
    x: float
    y: float
    cmd: Cmd
    thread_index: Optional[int] = None  # resolved while importing


@dataclass
class Thread:
    r: int
    g: int
    b: int
    name: str = "Thread"


@dataclass
class Document:
    stitches: List[Stitch]
    threads: List[Thread]
    name: str = "Untitled"


def _qt_color_from_thread(t: Thread) -> QColor:
    return QColor(int(t.r), int(t.g), int(t.b))


def _to_scene_point(x: float, y: float, flip_y: bool = True) -> Tuple[float, float]:
    return (x, -y) if flip_y else (x, y)


def import_from_pyembroidery(pattern: pe.EmbPattern, name: str) -> Document:
    # Normalize thread-change info if present in encoded commands
    stitches: List[Stitch] = []
    threads: List[Thread] = []

    # Pull threadlist colors if available
    for th in getattr(pattern, "threadlist", []) or []:
        # pyembroidery thread color is typically stored as an int or has get_red/green/blue depending on version.
        # We'll try a few common representations safely.
        r = g = b = 0
        if hasattr(th, "get_red"):
            r, g, b = int(th.get_red()), int(th.get_green()), int(th.get_blue())
        elif hasattr(th, "color"):  # often 0xRRGGBB
            c = int(th.color) & 0xFFFFFF
            r, g, b = (c >> 16) & 0xFF, (c >> 8) & 0xFF, c & 0xFF
        elif hasattr(th, "hex_color"):
            hx = str(th.hex_color).lstrip("#")
            if len(hx) == 6:
                r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
        nm = getattr(th, "description", None) or getattr(th, "name", None) or "Thread"
        threads.append(Thread(r, g, b, str(nm)))

    # Default palette fallback if file has no colors
    if not threads:
        threads = [
            Thread(0, 0, 0, "Black"),
            Thread(200, 0, 0, "Red"),
            Thread(0, 120, 220, "Blue"),
            Thread(0, 150, 0, "Green"),
        ]

    current_thread = 0

    # pattern.stitches are [x, y, command_int] (command has extra bits sometimes)
    for x, y, cmd_int in pattern.stitches:
        cmd, thread, needle, order = decode_embroidery_command(int(cmd_int))
        # cmd is a pyembroidery constant (STITCH/JUMP/...)
        our_cmd = _PE_TO_CMD.get(cmd, Cmd.NO_COMMAND)

        # Update current thread on explicit thread change info if present
        if our_cmd in (Cmd.COLOR_CHANGE, Cmd.NEEDLE_SET):
            # `thread` can be None if unknown in file; otherwise it's an index into threadlist
            if thread is not None:
                current_thread = int(thread) % max(1, len(threads))
            else:
                # advance as a reasonable default for COLOR_CHANGE with unknown thread index
                current_thread = (current_thread + 1) % max(1, len(threads))

        # Most commands still carry x,y; we'll keep them for continuity
        ti = current_thread if our_cmd in (Cmd.STITCH, Cmd.JUMP) else current_thread
        stitches.append(Stitch(float(x), float(y), our_cmd, ti))

    return Document(stitches=stitches, threads=threads, name=name)


def export_to_pyembroidery(doc: Document) -> pe.EmbPattern:
    pattern = pe.EmbPattern()

    # Rebuild threadlist
    for t in doc.threads:
        emb_t = pe.EmbThread()
        # pyembroidery supports setting color; store as 0xRRGGBB
        emb_t.color = (int(t.r) << 16) | (int(t.g) << 8) | int(t.b)
        emb_t.description = t.name
        pattern.add_thread(emb_t)

    # Emit stitches
    for s in doc.stitches:
        pe_cmd = _CMD_TO_PE.get(s.cmd, pe.NO_COMMAND)
        pattern.stitches.append([float(s.x), float(s.y), int(pe_cmd)])

    return pattern


# ---- UI ----

class StitchView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(self.renderHints() | QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.ScrollHandDrag)  # pan with mouse drag
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

    def wheelEvent(self, event):
        if event.angleDelta().y() == 0:
            return
        scale = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(scale, scale)

    def fit_all(self):
        items = self.scene().itemsBoundingRect()
        if items.isNull():
            return
        self.fitInView(items.adjusted(-10, -10, 10, 10), Qt.KeepAspectRatio)

    def zoom(self, factor: float):
        self.scale(factor, factor)

    def rotate_view(self, degrees: float):
        self.rotate(degrees)

    def translate_view(self, dx: float, dy: float):
        self.translate(dx, dy)

    def reset_view(self):
        self.setTransform(QTransform())


def build_scene(doc: Document, scene: QGraphicsScene, highlight_path: Optional[QPainterPath] = None):
    scene.clear()
    if not doc.stitches:
        return

    # Stitch coords are often in "embroidery units"; we just display raw units.
    # Flip Y so it feels like typical screen coords (optional). Comment out if you dislike.
    flip_y = True

    # Pens
    jump_pen = QPen(QColor(140, 140, 140))
    jump_pen.setWidthF(0.8)
    jump_pen.setStyle(Qt.DashLine)

    # Build one path item per thread for stitches; jumps as separate path
    stitch_paths: List[QPainterPath] = [QPainterPath() for _ in doc.threads]
    jump_path = QPainterPath()

    # Walk segments
    prev = None  # type: Optional[Tuple[float, float]]
    for s in doc.stitches:
        if s.cmd == Cmd.END:
            break

        x, y = _to_scene_point(s.x, s.y, flip_y=flip_y)

        if prev is None:
            prev = (x, y)
            continue

        x0, y0 = prev

        if s.cmd == Cmd.JUMP:
            jump_path.moveTo(x0, y0)
            jump_path.lineTo(x, y)
        elif s.cmd == Cmd.STITCH:
            ti = int(s.thread_index or 0) % max(1, len(doc.threads))
            stitch_paths[ti].moveTo(x0, y0)
            stitch_paths[ti].lineTo(x, y)
        else:
            # Non-motion commands: ignore for drawing
            pass

        prev = (x, y)

    # Add stitch items
    for i, path in enumerate(stitch_paths):
        if path.isEmpty():
            continue
        item = QGraphicsPathItem(path)
        pen = QPen(_qt_color_from_thread(doc.threads[i]))
        pen.setWidthF(1.0)
        item.setPen(pen)
        scene.addItem(item)

    # Add jump item
    if not jump_path.isEmpty():
        jitem = QGraphicsPathItem(jump_path)
        jitem.setPen(jump_pen)
        scene.addItem(jitem)

    if highlight_path and not highlight_path.isEmpty():
        hitem = QGraphicsPathItem(highlight_path)
        hpen = QPen(QColor(255, 190, 40))
        hpen.setWidthF(2.4)
        hitem.setPen(hpen)
        scene.addItem(hitem)

    scene.setSceneRect(scene.itemsBoundingRect().adjusted(-20, -20, 20, 20))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Emb Editor MVP")
        self.resize(1100, 800)

        self.view = StitchView()
        self.setCentralWidget(self.view)

        self.color_list = QListWidget()
        self.color_list.setIconSize(QSize(96, 48))
        self.color_list.currentRowChanged.connect(self._on_color_selected)

        self.object_list = QListWidget()
        self.object_list.setIconSize(QSize(96, 48))
        self.object_list.currentRowChanged.connect(self._on_object_selected)

        self.layer_tabs = QTabWidget()
        self.layer_tabs.addTab(self.color_list, "Colors")
        self.layer_tabs.addTab(self.object_list, "Objects")
        self.layer_dock = QDockWidget("Layers", self)
        self.layer_dock.setWidget(self.layer_tabs)
        self.layer_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.addDockWidget(Qt.RightDockWidgetArea, self.layer_dock)

        self.doc: Optional[Document] = None
        self.current_path: Optional[Path] = None
        self._selected_color_index: Optional[int] = None
        self._selected_object_index: Optional[int] = None

        self._make_actions()
        self._make_menus()

    def _make_actions(self):
        self.act_open = QAction("Open", self)
        self.act_open.triggered.connect(self.open_file)

        self.act_save_pes = QAction("Save As PES", self)
        self.act_save_pes.triggered.connect(self.save_as_pes)

        self.act_fit = QAction("Fit", self)
        self.act_fit.triggered.connect(self.view.fit_all)

        self.act_zoom_in = QAction("Scale Up", self)
        self.act_zoom_in.setShortcut("Ctrl+=")
        self.act_zoom_in.triggered.connect(lambda: self.scale_model(1.15))

        self.act_zoom_out = QAction("Scale Down", self)
        self.act_zoom_out.setShortcut("Ctrl+-")
        self.act_zoom_out.triggered.connect(lambda: self.scale_model(1 / 1.15))

        self.act_rotate_left = QAction("Rotate Left", self)
        self.act_rotate_left.setShortcut("Ctrl+[")
        self.act_rotate_left.triggered.connect(lambda: self.rotate_model(-15))

        self.act_rotate_right = QAction("Rotate Right", self)
        self.act_rotate_right.setShortcut("Ctrl+]")
        self.act_rotate_right.triggered.connect(lambda: self.rotate_model(15))

        self.act_pan_left = QAction("Pan Left", self)
        self.act_pan_left.setShortcut("Ctrl+Left")
        self.act_pan_left.triggered.connect(lambda: self.translate_model(-30, 0))

        self.act_pan_right = QAction("Pan Right", self)
        self.act_pan_right.setShortcut("Ctrl+Right")
        self.act_pan_right.triggered.connect(lambda: self.translate_model(30, 0))

        self.act_pan_up = QAction("Pan Up", self)
        self.act_pan_up.setShortcut("Ctrl+Up")
        self.act_pan_up.triggered.connect(lambda: self.translate_model(0, -30))

        self.act_pan_down = QAction("Pan Down", self)
        self.act_pan_down.setShortcut("Ctrl+Down")
        self.act_pan_down.triggered.connect(lambda: self.translate_model(0, 30))

        self.act_reset_view = QAction("Reset View", self)
        self.act_reset_view.setShortcut("Ctrl+0")
        self.act_reset_view.triggered.connect(self.view.reset_view)

        self.act_show_layers = QAction("Layers", self)
        self.act_show_layers.setCheckable(True)
        self.act_show_layers.setChecked(True)
        self.act_show_layers.toggled.connect(self.layer_dock.setVisible)
        self.layer_dock.visibilityChanged.connect(self.act_show_layers.setChecked)

        self.act_exit = QAction("Exit", self)
        self.act_exit.triggered.connect(self.close)

    def _make_menus(self):
        mfile = self.menuBar().addMenu("File")
        mfile.addAction(self.act_open)
        mfile.addAction(self.act_save_pes)
        mfile.addSeparator()
        mfile.addAction(self.act_exit)

        mview = self.menuBar().addMenu("View")
        mview.addAction(self.act_fit)
        mview.addAction(self.act_zoom_in)
        mview.addAction(self.act_zoom_out)
        mview.addSeparator()
        mview.addAction(self.act_rotate_left)
        mview.addAction(self.act_rotate_right)
        mview.addSeparator()
        mview.addAction(self.act_pan_left)
        mview.addAction(self.act_pan_right)
        mview.addAction(self.act_pan_up)
        mview.addAction(self.act_pan_down)
        mview.addSeparator()
        mview.addAction(self.act_reset_view)
        mview.addSeparator()
        mview.addAction(self.act_show_layers)

    def _thread_segments(self) -> Tuple[List[List[Tuple[float, float, float, float]]], List[int]]:
        if not self.doc or not self.doc.stitches:
            return [], []

        segs: List[List[Tuple[float, float, float, float]]] = [
            [] for _ in self.doc.threads
        ]
        stitch_counts = [0 for _ in self.doc.threads]

        prev: Optional[Tuple[float, float]] = None

        for s in self.doc.stitches:
            if s.cmd == Cmd.END:
                break

            x, y = _to_scene_point(s.x, s.y, flip_y=True)
            if prev is None:
                prev = (x, y)
                continue

            x0, y0 = prev

            if s.cmd == Cmd.STITCH:
                ti = int(s.thread_index or 0) % max(1, len(self.doc.threads))
                segs[ti].append((x0, y0, x, y))

            if s.cmd == Cmd.STITCH:
                ti = int(s.thread_index or 0) % max(1, len(self.doc.threads))
                stitch_counts[ti] += 1

            prev = (x, y)

        return segs, stitch_counts

    def _object_segments(
        self,
    ) -> Tuple[List[List[Tuple[float, float, float, float]]], List[int], List[Tuple[int, int, int]]]:
        if not self.doc or not self.doc.stitches:
            return [], [], []

        objects: List[List[Tuple[float, float, float, float]]] = []
        stitch_counts: List[int] = []
        object_colors: List[Tuple[int, int, int]] = []

        current: List[Tuple[float, float, float, float]] = []
        current_count = 0
        current_color: Optional[Tuple[int, int, int]] = None
        prev: Optional[Tuple[float, float]] = None

        for s in self.doc.stitches:
            if s.cmd == Cmd.END:
                break

            x, y = _to_scene_point(s.x, s.y, flip_y=True)
            if prev is None:
                prev = (x, y)
                continue

            x0, y0 = prev

            if s.cmd == Cmd.STITCH:
                if current_color is None:
                    ti = int(s.thread_index or 0) % max(1, len(self.doc.threads))
                    t = self.doc.threads[ti]
                    current_color = (int(t.r), int(t.g), int(t.b))
                current.append((x0, y0, x, y))
                current_count += 1
            else:
                if current:
                    objects.append(current)
                    stitch_counts.append(current_count)
                    object_colors.append(current_color or (30, 30, 30))
                    current = []
                    current_count = 0
                    current_color = None

            prev = (x, y)

        if current:
            objects.append(current)
            stitch_counts.append(current_count)
            object_colors.append(current_color or (30, 30, 30))

        return objects, stitch_counts, object_colors

    def _layer_pixmap(self, segments: List[Tuple[float, float, float, float]], color: Tuple[int, int, int]) -> QPixmap:
        pm = QPixmap(96, 48)
        pm.fill(Qt.white)
        if not segments:
            return pm

        xs = []
        ys = []
        for x0, y0, x1, y1 in segments:
            xs.extend([x0, x1])
            ys.extend([y0, y1])

        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)
        dx = max(maxx - minx, 1e-6)
        dy = max(maxy - miny, 1e-6)

        margin = 3.0
        avail_w = pm.width() - 2 * margin
        avail_h = pm.height() - 2 * margin
        scale = min(avail_w / dx, avail_h / dy)

        painter = QPainter(pm)
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor(*color))
        pen.setWidthF(1.2)
        painter.setPen(pen)

        for x0, y0, x1, y1 in segments:
            sx0 = (x0 - minx) * scale + margin
            sy0 = (y0 - miny) * scale + margin
            sx1 = (x1 - minx) * scale + margin
            sy1 = (y1 - miny) * scale + margin
            painter.drawLine(sx0, sy0, sx1, sy1)

        painter.end()
        return pm

    def _update_layers(self):
        self.color_list.clear()
        self.object_list.clear()
        if not self.doc:
            return

        segments, stitch_counts = self._thread_segments()
        entries = []
        for i, t in enumerate(self.doc.threads):
            entries.append((int(t.r), int(t.g), int(t.b), i, t))

        entries.sort(key=lambda e: (e[0], e[1], e[2], e[3]))

        for r, g, b, i, t in entries:
            name = t.name or f"Thread {i}"
            item = QListWidgetItem()
            item.setText(f"{name} (T{i}) - {stitch_counts[i]} stitches")
            item.setIcon(QIcon(self._layer_pixmap(segments[i], (r, g, b))))
            self.color_list.addItem(item)

        obj_segments, obj_counts, obj_colors = self._object_segments()
        for i, segments in enumerate(obj_segments, start=1):
            item = QListWidgetItem()
            item.setText(f"Object {i} - {obj_counts[i - 1]} stitches")
            item.setIcon(QIcon(self._layer_pixmap(segments, obj_colors[i - 1])))
            self.object_list.addItem(item)

    def _doc_bbox(self) -> Optional[Tuple[float, float, float, float]]:
        if not self.doc or not self.doc.stitches:
            return None
        xs = []
        ys = []
        for s in self.doc.stitches:
            xs.append(s.x)
            ys.append(s.y)
        if not xs:
            return None
        return (min(xs), min(ys), max(xs), max(ys))

    def _apply_transform(self, delta: QTransform):
        if not self.doc:
            return
        for s in self.doc.stitches:
            p = delta.map(QPointF(s.x, s.y))
            s.x = float(p.x())
            s.y = float(p.y())
        self._refresh_scene()
        self._update_layers()

    def rotate_model(self, degrees: float):
        bbox = self._doc_bbox()
        if not bbox:
            return
        minx, miny, maxx, maxy = bbox
        cx = (minx + maxx) / 2.0
        cy = (miny + maxy) / 2.0
        t = QTransform()
        t.translate(cx, cy)
        t.rotate(degrees)
        t.translate(-cx, -cy)
        self._apply_transform(t)

    def scale_model(self, factor: float):
        bbox = self._doc_bbox()
        if not bbox:
            return
        minx, miny, maxx, maxy = bbox
        cx = (minx + maxx) / 2.0
        cy = (miny + maxy) / 2.0
        t = QTransform()
        t.translate(cx, cy)
        t.scale(factor, factor)
        t.translate(-cx, -cy)
        self._apply_transform(t)

    def translate_model(self, dx: float, dy: float):
        t = QTransform()
        t.translate(dx, dy)
        self._apply_transform(t)

    def open_file(self):
        fn, _ = QFileDialog.getOpenFileName(
            self,
            "Open embroidery file",
            "",
            "Embroidery Files (*.pes *.dst *.exp *.jef *.vp3 *.pec *.xxx *.u01 *.csv *.json);;All Files (*)",
        )
        if not fn:
            return

        self.open_path(fn)

    def _segments_to_path(self, segments: List[Tuple[float, float, float, float]]) -> QPainterPath:
        path = QPainterPath()
        for x0, y0, x1, y1 in segments:
            path.moveTo(x0, y0)
            path.lineTo(x1, y1)
        return path

    def _current_highlight_path(self) -> Optional[QPainterPath]:
        if not self.doc:
            return None

        if self._selected_color_index is not None:
            segs, _ = self._thread_segments()
            if 0 <= self._selected_color_index < len(segs):
                return self._segments_to_path(segs[self._selected_color_index])

        if self._selected_object_index is not None:
            obj_segs, _, _ = self._object_segments()
            if 0 <= self._selected_object_index < len(obj_segs):
                return self._segments_to_path(obj_segs[self._selected_object_index])

        return None

    def _refresh_scene(self):
        highlight = self._current_highlight_path()
        build_scene(self.doc, self.view.scene(), highlight_path=highlight)

    def _on_color_selected(self, row: int):
        if row < 0:
            self._selected_color_index = None
        else:
            self._selected_color_index = row
            self._selected_object_index = None
            if self.object_list.currentRow() != -1:
                self.object_list.blockSignals(True)
                self.object_list.setCurrentRow(-1)
                self.object_list.blockSignals(False)
        self._refresh_scene()

    def _on_object_selected(self, row: int):
        if row < 0:
            self._selected_object_index = None
        else:
            self._selected_object_index = row
            self._selected_color_index = None
            if self.color_list.currentRow() != -1:
                self.color_list.blockSignals(True)
                self.color_list.setCurrentRow(-1)
                self.color_list.blockSignals(False)
        self._refresh_scene()

    def open_path(self, path_str: str):
        path = Path(path_str)
        if not path.exists():
            QMessageBox.warning(self, "Open failed", f"File not found: {path}")
            return

        try:
            pattern = pe.read(str(path))
            doc = import_from_pyembroidery(pattern, name=path.name)
        except Exception as e:
            QMessageBox.critical(self, "Open failed", str(e))
            return

        self.doc = doc
        self.current_path = path
        self._selected_color_index = None
        self._selected_object_index = None
        self._refresh_scene()
        self.view.fit_all()
        self._update_layers()
        self.setWindowTitle(f"Emb Editor MVP - {self.doc.name}")

    def save_as_pes(self):
        if not self.doc:
            QMessageBox.information(self, "Nothing to save", "Open a file first.")
            return

        fn, _ = QFileDialog.getSaveFileName(
            self,
            "Save as PES",
            str((self.current_path or Path("output.pes")).with_suffix(".pes")),
            "PES Files (*.pes)",
        )
        if not fn:
            return

        try:
            pattern = export_to_pyembroidery(self.doc)
            pe.write_pes(pattern, fn)
        except Exception as e:
            QMessageBox.critical(self, "Save failed", str(e))


def _parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument(
        "-f",
        "--file",
        dest="file",
        help="Embroidery file to open (for example: .pes)",
    )
    return parser.parse_args(argv)


def main():
    args = _parse_args(sys.argv[1:])
    app = QApplication(sys.argv)
    w = MainWindow()
    if args.file:
        w.open_path(args.file)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
