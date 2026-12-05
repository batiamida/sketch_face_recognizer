import numpy as np
from openvino import Layout, Type
from openvino.preprocess import PrePostProcessor, ColorFormat


class Embedder:
    """Turns an aligned BGR face crop into a unit-length embedding.

    The same class serves the buffalo_s model (register) and the sketch model (recognize).
    """

    def __init__(self, core, model_path, face_size=112, device="CPU"):
        ppp = PrePostProcessor(core.read_model(model_path))
        inp = ppp.input()
        inp.tensor().set_element_type(Type.u8).set_shape([1, face_size, face_size, 3]) \
            .set_layout(Layout("NHWC")).set_color_format(ColorFormat.BGR)
        inp.model().set_layout(Layout("NCHW"))
        # the model gets RGB scaled to [-1, 1], the same as insightface feeds buffalo_s
        inp.preprocess().convert_color(ColorFormat.RGB).convert_element_type(Type.f32) \
            .mean(127.5).scale(127.5)
        self.compiled = core.compile_model(ppp.build(), device, {"PERFORMANCE_HINT": "LATENCY"})
        self.dim = self.compiled.output(0).shape[1]

    def __call__(self, crop_bgr):
        out = self.compiled(np.ascontiguousarray(crop_bgr[None]))[0][0]
        return (out / max(float(np.linalg.norm(out)), 1e-12)).astype(np.float32)
