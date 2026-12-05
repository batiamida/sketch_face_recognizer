from pathlib import Path

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ESC, SPACE = 27, 32


def parse_source(source):
    """Turn a digit string like '0' into a camera index; paths and URLs stay as they are."""
    return int(source) if isinstance(source, str) and source.isdigit() else source


def is_image(source):
    """True if the source is a path to an image file rather than a camera or video."""
    return isinstance(source, (str, Path)) and Path(source).suffix.lower() in IMAGE_EXTS


def iter_images(folder):
    """Yield (path, image) for every image in the folder. The image is None if it can't be read."""
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() in IMAGE_EXTS:
            yield path, cv2.imread(str(path))


def iter_frames(source):
    """Yield frames from a camera, video file or stream until it ends."""
    cap = cv2.VideoCapture(parse_source(source))
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def draw_faces(frame, results):
    """Draw a box and 'name score' for each result: green when recognised, red when unknown."""
    for (x1, y1, x2, y2), name, score, _ in results:
        color = (0, 200, 0) if name != "unknown" else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{name} {score:.2f}", (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame
