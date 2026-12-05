import openvino as ov
from insightface.utils import face_align

from .models import build_detector, Embedder


def load_models(s, embed_model):
    """Load the face detector and an embedder for the given model (buffalo_s or the sketch one)."""
    core = ov.Core()
    core.set_property({"CACHE_DIR": str(s.cache_dir)})
    detector = build_detector(core, s.det_model, s.det_size, s.device, s.det_thresh)
    return detector, Embedder(core, embed_model, s.face_size, s.device)


def get_faces(detector, img_bgr, face_size, largest_only=False):
    """Detect faces and return a (bbox, aligned crop) pair for each. With largest_only, just the biggest face."""
    bboxes, kpss = detector.detect(img_bgr, max_num=1 if largest_only else 0,
                                   metric="max" if largest_only else "default")
    if kpss is None:
        return []
    return [(b[:4].astype(int), face_align.norm_crop(img_bgr, k, face_size)) for b, k in zip(bboxes, kpss)]
