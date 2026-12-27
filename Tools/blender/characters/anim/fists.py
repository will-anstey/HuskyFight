"""Empty hands: two punches. Both hands on a big box: the care package."""
import numpy as np

from actions import STAND
from author import SHAPES, flip, keyed, ref
from personal import hold


def fist(side, at, point=(0, 0.05, -1), palm=(0, -1, 0), elbow=(0.55, -0.85, 0.15)):
    s = 1 if side == "R" else -1
    m = lambda v: tuple(np.asarray(v, float) * [s, 1, 1])
    return {"hand" + side: m(at), "point" + side: m(point), "palm" + side: m(palm), "elb" + side: m(elbow), "ik" + side: 1, "fing" + side: SHAPES["fist"]}


def punch(side):
    """A straight punch out of the hips. The other fist stays at the chin. The feet are the same for both sides, so that nobody shuffles between two of them."""
    a = ref().ankle
    stance = dict(ankL=(-0.12, a, -0.12), ankR=(0.13, a, 0.12), footL=(0, -4, 0), footR=(0, 32, 0))
    guard = dict(fist("R", (0.125, 1.375, -0.235), (-0.25, 0.80, -0.55), (-0.80, 0.0, 0.45)), **fist("L", (0.115, 1.385, -0.255), (-0.25, 0.80, -0.55), (-0.80, 0.0, 0.45)))
    chin = fist("L", (0.090, 1.415, -0.185), (-0.20, 0.92, -0.35), (-0.85, 0.0, 0.40))
    keys = [(0.0, dict(guard, hips=(0, -0.045, 0.0), hipsR=(3, 6, 0), spine=(5, 4, 0), gaze=(0, 0, 0, 1), clavR=(2, 2), clavL=(2, 2))),
            (0.05, dict(guard, **fist("R", (0.175, 1.345, -0.130), (-0.10, 0.45, -0.85), (-0.85, -0.35, 0.1)), hips=(0.012, -0.055, 0.030), hipsR=(1, 18, 2), spine=(2, 18, 3), clavR=(3, -8), ears=(12, 0, 12, 0), tail=(112, 24, 8, 6))),
            (0.12, dict(chin, **fist("R", (0.020, 1.420, -0.640), (-0.10, 0.02, -1), (-0.15, -1, 0), (0.75, -0.65, 0.0)), hips=(-0.012, -0.070, -0.075), hipsR=(8, -16, -2), spine=(12, -26, -3), gaze=(1, 0, 0, 1), clavR=(5, 20), clavL=(4, -4), jaw=(4,))),
            (0.17, dict(chin, **fist("R", (0.005, 1.415, -0.655), (-0.12, 0.0, -1), (-0.20, -1, 0), (0.75, -0.65, 0.0)), hips=(-0.014, -0.072, -0.080), hipsR=(9, -18, -2), spine=(13, -29, -3), clavR=(5, 21), jaw=(2,), tail=(140, 34, -12, -9))),
            (0.29, dict(guard, **fist("R", (0.105, 1.385, -0.330), (-0.20, 0.55, -0.80), (-0.70, -0.45, 0.30)), hips=(0, -0.055, -0.020), hipsR=(5, -2, 0), spine=(8, -8, 0), clavR=(3, 6))),
            (0.46, dict(guard, hips=(0, -0.045, 0.0), hipsR=(3, 6, 0), spine=(5, 4, 0), clavR=(2, 2), clavL=(2, 2), jaw=(0,), ears=(0, 0, 0, 0), tail=(128, 30, 0, 0)))]
    base = dict(STAND, **guard)
    if side == "L":
        keys = [(t, flip(k)) for t, k in keys]
        base = flip({k: v for k, v in base.items() if not isinstance(v, str)})
    base.update(stance)
    return keyed(keys, 0.46, base=base, lag=0.4), {"loop": False, "events": [{"time": 0.12, "name": "hit"}]}


def hold_box():
    """Upright in front of the belly, one palm on each side."""
    y, z, half = 1.075, -0.375, 0.151
    k = dict(hold((half, y, z), (0, 1, 0), (-1, 0, 0)), **hold((-half, y, z), (0, 1, 0), (1, 0, 0), "L"), elbR=(0.75, -0.75, 0.35), elbL=(-0.75, -0.75, 0.35), fingR="open", fingL="open",
             spine=(-4, 0, 0), hips=(0, -0.012, 0.0), clavR=(-2, 4), clavL=(-2, 4), gaze=(0, 0, 0, 1))
    return keyed([(0.0, k), (1.0, dict(k, spine=(-5, 0, 0)))], 2.0, loop=True, base=dict(STAND)), {"loop": True}


def build():
    return {"punch_r": punch("R"), "punch_l": punch("L"), "hold_box": hold_box()}
