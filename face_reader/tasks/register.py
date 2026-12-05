import cv2

from ..index import FaceIndex
from ..pipeline import load_models, get_faces
from ..sources import iter_images, iter_frames, ESC, SPACE


def run(s, *, name=None, folder=None, source=0, overwrite=False):
    """Add faces to the index using the buffalo_s embedder.

    From a folder: one face per photo, named after the file unless --name is given.
    From a camera or video: press SPACE to save the current face, ESC to finish.
    """
    detector, embedder = load_models(s, s.embed_model)
    try:
        if overwrite:
            raise FileNotFoundError
        index = FaceIndex.load(s.index_dir)
    except FileNotFoundError:
        index = FaceIndex(embedder.dim)
    start = len(index.names)

    def enroll(img, person):
        faces = get_faces(detector, img, s.face_size, largest_only=True)
        if faces:
            index.add(embedder(faces[0][1]), person)
        return bool(faces)

    if folder:
        for path, img in iter_images(folder):
            if img is None or not enroll(img, name or path.stem):
                print("skipped (no image or no face):", path)
    else:
        if not name:
            raise SystemExit("--name is required when registering from a camera/video")
        for frame in iter_frames(source):
            cv2.imshow("SPACE = enroll, ESC = quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == SPACE:
                print("enrolled" if enroll(frame, name) else "no face in frame")
            elif key == ESC:
                break
        cv2.destroyAllWindows()

    index.save(s.index_dir)
    print(f"index {start} -> {len(index.names)} faces in {s.index_dir}")
