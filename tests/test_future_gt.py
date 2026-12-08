import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from uof.io.synthetic import make_synthetic_scene
from uof.io.future_gt import build_future_unknown


def test_build_from_meta():
    sc = make_synthetic_scene(seed=3)
    fut = build_future_unknown(sc)
    assert len(fut) == sc.meta["T_fut"]
    assert all(f.dtype == bool for f in fut)
    assert all(f.shape == sc.semantics.shape for f in fut)
    assert sum(f.sum() for f in fut) > 0


def test_missing_meta_raises():
    sc = make_synthetic_scene(seed=3)
    sc.meta = dict(sc.meta)
    sc.meta.pop("future_unknown_world", None)
    try:
        build_future_unknown(sc)
        raise AssertionError("应抛 NotImplementedError")
    except NotImplementedError:
        pass
