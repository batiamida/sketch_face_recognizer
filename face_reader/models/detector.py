# SCRFD imports onnxruntime, so it must be installed even though inference runs on OpenVINO
from insightface.model_zoo import SCRFD


class _Meta:
    """The name and shape that insightface reads from a session's inputs and outputs."""
    def __init__(self, name, shape):
        self.name, self.shape = name, list(shape)


class OVDetectorSession:
    """Wraps an OpenVINO compiled model so insightface's SCRFD can use it like an onnxruntime session."""
    def __init__(self, compiled):
        self._c = compiled
        self._in = [_Meta(i.get_any_name(), i.shape) for i in compiled.inputs]
        self._out = [_Meta(o.get_any_name(), o.shape) for o in compiled.outputs]

    def get_inputs(self):  return self._in
    def get_outputs(self): return self._out
    def set_providers(self, providers): pass

    def run(self, output_names, input_feed):
        res = self._c([input_feed[self._in[0].name]])
        return [res[o] for o in self._c.outputs]


def build_detector(core, det_model, det_size, device="CPU", det_thresh=0.5):
    """Load the SCRFD model on OpenVINO and return an insightface detector. det_size is (width, height)."""
    model = core.read_model(det_model)
    # SCRFD reads the input size from the model, so it has to be fixed rather than dynamic
    model.reshape([1, 3, det_size[1], det_size[0]])
    compiled = core.compile_model(model, device, {"PERFORMANCE_HINT": "LATENCY"})
    detector = SCRFD(session=OVDetectorSession(compiled))
    detector.prepare(ctx_id=-1, input_size=det_size, det_thresh=det_thresh)
    return detector
