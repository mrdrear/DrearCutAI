"""Render the DrearCut AI logo into a multi-resolution Windows .ico file."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer


def main() -> int:
    root = Path(__file__).resolve().parent
    svg = root / "drearcut" / "resources" / "logo.svg"
    target = root / "drearcut" / "resources" / "app.ico"
    if not svg.is_file():
        print(f"Logo not found: {svg}")
        return 1
    app = QGuiApplication(sys.argv)
    renderer = QSvgRenderer(str(svg))
    if not renderer.isValid():
        print("SVG could not be loaded")
        return 1
    images = []
    for size in (16, 24, 32, 48, 64, 128, 256):
        image = QImage(size, size, QImage.Format_ARGB32)
        image.fill(Qt.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.Antialiasing)
        renderer.render(painter)
        painter.end()
        images.append(image)
    from PIL import Image

    pil_images = []
    for image in images:
        image = image.convertToFormat(QImage.Format_RGBA8888)
        width, height = image.width(), image.height()
        buffer = image.constBits()
        data = bytes(buffer)
        stride = image.bytesPerLine()
        rows = [data[index * stride : index * stride + width * 4] for index in range(height)]
        pil = Image.frombytes("RGBA", (width, height), b"".join(rows))
        pil_images.append(pil)
    pil_images[-1].save(
        target,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print(f"Wrote {target} ({target.stat().st_size} bytes)")
    app.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
