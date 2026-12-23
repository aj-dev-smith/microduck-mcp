"""A stand-in `onnxruntime` module for tests that never load a real network.

`factory(path)` makes the session. The rest is the surface the sim's
policy_session() touches (SessionOptions, ExecutionMode, the keyword
arguments), so a stub routes through the same call the daemon makes."""

import types


class SessionOptions:
    def __init__(self):
        self.intra_op_num_threads = 0
        self.inter_op_num_threads = 0
        self.execution_mode = None
        self.config = {}

    def add_session_config_entry(self, key, value):
        self.config[key] = value


def fake_onnxruntime(factory):
    mod = types.ModuleType("onnxruntime")
    mod.SessionOptions = SessionOptions
    mod.ExecutionMode = types.SimpleNamespace(ORT_SEQUENTIAL="sequential",
                                              ORT_PARALLEL="parallel")
    mod.InferenceSession = (lambda path, sess_options=None, providers=None, **kw:
                            factory(path))
    return mod
