"""Frame sources and drawing helpers."""
from pathlib import Path
from typing import Iterator
from .pipeline import UNKNOWN

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ESC, SPACE = 27, 32


def parse_source(source: str | int) -> str | int:
    """'0' -> 0 (camera index), anything else stays a path/URL."""
    return int(source) if isinstance(source, str) and source.isdigit() else source


def is_image(source) -> bool:
    return isinstance(source, (str, Path)) and Path(source).suffix.lower() in IMAGE_EXTS


def iter_images(folder) -> Iterator[tuple[Path, "cv2.Mat"]]:
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() in IMAGE_EXTS:
            yield path, cv2.imread(str(path))


def iter_frames(source) -> Iterator["cv2.Mat"]:
    """Camera index, video file / stream URL."""
    cap = cv2.VideoCapture(parse_source(source))
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def draw_faces(frame, faces):
    for f in faces:
        x1, y1, x2, y2 = f.bbox
        color = (0, 200, 0) if f.name != UNKNOWN else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{f.name} {f.similarity:.2f}", (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame
