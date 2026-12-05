import cv2

from ..index import FaceIndex
from ..pipeline import load_models, get_faces
from ..sources import is_image, iter_frames, draw_faces, ESC


def run(s, *, source=0, show=True):
    """Find the people in an image, video or camera stream by searching the index with the sketch embedder."""
    if s.query_embed_model is None:
        raise SystemExit("set --query-embed-model (or READER_QUERY_EMBED_MODEL) to the sketch embedder")
    detector, embedder = load_models(s, s.query_embed_model)
    index = FaceIndex.load(s.index_dir)
    print("index size:", len(index.names))

    def identify(img):
        """For every face return (bbox, name, best score, top-k hits); the name is 'unknown' below the threshold."""
        out = []
        for bbox, crop in get_faces(detector, img, s.face_size):
            hits = index.search(embedder(crop), s.top_k)
            name, score = hits[0] if hits else ("unknown", -1.0)
            out.append((bbox, name if score >= s.match_threshold else "unknown", score, hits))
        return out

    if is_image(source):
        img = cv2.imread(str(source))
        if img is None:
            raise SystemExit(f"cannot read image: {source}")
        results = identify(img)
        for bbox, name, score, hits in results:
            print(name, f"{score:.3f}", "| top-k:", [(n, round(h, 3)) for n, h in hits])
        if show:
            cv2.imshow("recognize (any key = close)", draw_faces(img, results))
            cv2.waitKey(0)
    else:
        for frame in iter_frames(source):
            results = identify(frame)
            if show:
                cv2.imshow("recognize (ESC = quit)", draw_faces(frame, results))
                if cv2.waitKey(1) & 0xFF == ESC:
                    break
            elif results:
                print(", ".join(f"{n} {sc:.2f}" for _, n, sc, _ in results))
    cv2.destroyAllWindows()
