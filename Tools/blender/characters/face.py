"""Face shaping and landmarks on the shared topology. numpy only, blender axes.

Landmarks are vertex numbers on the character's right side; the left side comes from the mirror table.
"""
import numpy as np

MID = {"nose_tip": 8014, "nose_base": 8009, "nose_bridge": 2832, "nasion": 8019, "glabella": 8023, "forehead": 8029, "lip_top": 8007, "lip_up": 8005, "lip_low": 7986,
       "lip_bottom": 7982, "chin_fold": 7978, "chin": 9281, "menton": 7972, "throat": 8047, "crown": 8063}
SIDE = {"mouth_corner": 1698, "ala": 1784, "eye_in": 1566, "eye_out": 1591, "lid_up": 2082, "lid_low": 1593, "crease": 2262}
# Loops from the middle outwards, right side.
LIP_LINE_UP = [8005, 10471, 1779, 1814, 1635, 1634, 1655, 1668, 2061]
LIP_LINE_LOW = [7986, 1886, 1885, 1884, 1883, 1882, 2061]
LIP_UP = [LIP_LINE_UP, [8006, 10498, 2231, 2232, 2233, 2234, 2235, 2236, 2430, 2431, 2237, 2238], [8007, 10444, 1636, 1752, 1806, 1697, 1637, 1792, 2426, 2427, 1930, 1698]]
LIP_LOW = [LIP_LINE_LOW, [7985, 1537], [7984, 2246, 2245, 2244, 2243, 2242, 2241, 2240, 2239], [7983, 1702, 1807, 1701, 1823, 1770, 2060, 1700, 1699], [7982, 1632, 1808, 1631, 1824, 1769, 2059, 2057, 2054]]
BROW = [2024, 2025, 1776, 1775, 1774, 2076, 1773, 1798, 1772]
LASH_UP = [1584, 1598, 2254, 1585, 1586, 2150, 1587, 1588, 1589, 1590, 2494, 1591]
LASH_LOW = [1584, 1570, 2251, 1558, 2155, 1559, 1560, 2157, 1561, 2758, 1597, 1591]

DEFAULTS = dict(eye=0.0, eye_open=0.0, eye_tilt=0.0, eye_space=0.0, eye_up=0.0, lid_heavy=0.0, brow=0.0, brow_up=0.0, brow_tilt=0.0, nose_w=0.0, nose_l=0.0, nose_out=0.0, nose_tip=0.0, bridge=0.0,
                bridge_w=0.0, mouth_w=0.0, lip_up=0.0, lip_low=0.0, mouth_z=0.0, smile=0.0, chin_w=0.0, chin_l=0.0, chin_out=0.0, jaw_w=0.0, jaw_low=0.0, cheek=0.0, cheekbone=0.0,
                forehead=0.0, face_w=0.0, face_l=0.0, ear=0.0, ear_out=0.0, neck_soft=0.0, age=0.0, asym=0.35)


def sides(d, name):
    i = SIDE[name] if isinstance(name, str) else name
    return i, int(d["mirror"][i])


def shape(v, d, W, bones, **k):
    """Displaces the face. All sizes are millimetres on the scan (an adult of about 1.70 m), except eye (relative size),
    eye_tilt and brow_tilt (degrees) and smile, age, eye_open (0..1)."""
    q = dict(DEFAULTS)
    unknown = set(k) - set(q)
    if unknown:
        raise KeyError(f"unknown face values {unknown}")
    q.update(k)
    v = v.copy()
    head = np.clip(W[:, bones.index("head")] + 0.35 * W[:, bones.index("neck")], 0, 1)
    head = np.where(v[:, 2] > 1.44 / 1.70 * v[:, 2].max() * 0.995, np.maximum(head, 0.9), head)
    mm = 0.001

    def push(c, r, move, sharp=1.0):
        """Gaussian push around a point. r: radius in mm, a number or x y z."""
        nonlocal v
        r = np.broadcast_to(np.asarray(r, float), (3,)) * mm
        w = np.exp(-((((v - c) / r) ** 2).sum(1)) ** sharp) * head
        v = v + w[:, None] * np.asarray(move, float) * mm
        return w

    def both(name, r, move, offset=(0, 0, 0), sharp=1.0):
        for i, sg in zip(sides(d, name), (1, -1)):
            push(v[i] + np.asarray(offset, float) * mm * [sg, 1, 1], r, np.asarray(move, float) * [sg, 1, 1], sharp)

    P = lambda n: v[MID[n]] if n in MID else v[SIDE[n]]
    # Overall proportions around the middle of the face
    mid = P("nose_bridge")
    if q["face_w"]:
        f = np.exp(-(((v[:, 2] - mid[2] + 0.02) / 0.09) ** 2)) * head * np.clip((v[:, 1] + 0.02) / 0.08, 0, 1)
        v[:, 0] += np.sign(v[:, 0]) * np.clip(np.abs(v[:, 0]) / 0.05, 0, 1) * f * q["face_w"] * mm
    if q["face_l"]:
        top = P("nasion")[2]
        t = np.clip((top - v[:, 2]) / (top - P("menton")[2]), 0, 1)
        under = np.clip((v[:, 2] - P("throat")[2] + 0.005) / 0.02, 0, 1)
        v[:, 2] -= t * q["face_l"] * mm * head * np.where(v[:, 1] > 0.03, 1, np.clip(v[:, 1] / 0.03, 0, 1)) * under
    if q["forehead"]:
        push(P("forehead"), (60, 45, 34), (0, q["forehead"], 0))
    if q["brow"]:
        both(BROW[4], (24, 22, 9), (0, q["brow"], 0))
        push(P("glabella"), (16, 20, 11), (0, q["brow"] * 0.8, 0))
    if q["brow_up"] or q["brow_tilt"]:
        for n, t in ((2025, -1.0), (1774, 0.0), (1798, 1.0)):
            both(n, (13, 20, 8), (0, 0, q["brow_up"] + t * q["brow_tilt"]))
    # Eyes: the lids and the socket scale around the eyeball, so that the lids stay on it.
    for s, face in ((1, 3), (-1, 2)):
        idx = np.unique(d["quads"][d["face_set"] == face])
        pts = v[idx]
        a = np.concatenate([2 * pts, np.ones((len(pts), 1))], 1)
        c = np.linalg.lstsq(a, (pts ** 2).sum(1), rcond=None)[0][:3]
        inner, outer = v[sides(d, "eye_in")[0 if s > 0 else 1]], v[sides(d, "eye_out")[0 if s > 0 else 1]]
        dist = np.linalg.norm((v - c) / [1.12, 1.25, 1.0], axis=1)
        w = np.clip(1 - (dist - 0.0135) / 0.016, 0, 1)
        w = w * w * (3 - 2 * w) * head
        w[idx] = 1
        move = np.zeros_like(v)
        move += (v - c) * q["eye"]
        ang = np.radians(q["eye_tilt"]) * s
        rel = v - c
        move += np.stack([rel[:, 0] * (np.cos(ang) - 1) - rel[:, 2] * np.sin(ang), 0 * ang * rel[:, 1], rel[:, 0] * np.sin(ang) + rel[:, 2] * (np.cos(ang) - 1)], 1)
        move += np.array([s * q["eye_space"], 0, q["eye_up"]]) * mm
        v = v + move * w[:, None]
    for amount, name, down in ((q["eye_open"], "lid_up", 1.0), (-q["lid_heavy"], "lid_up", 1.0), (q["eye_open"] * 0.4, "lid_low", -1.0)):
        if amount:
            both(name, (9.5, 9, 3.2), (0, 0.35 * amount * down, amount * down))
    # Nose
    if q["nose_l"]:
        push(P("nose_tip") * [1, 1, 1] + np.array([0, -0.004, -0.004]), (14, 16, 11), (0, 0, -q["nose_l"]))
    if q["nose_out"]:
        push(P("nose_tip"), (11, 14, 9), (0, q["nose_out"], 0))
        push(P("nose_bridge"), (9, 12, 9), (0, q["nose_out"] * 0.45, 0))
    if q["nose_tip"]:
        push(P("nose_tip"), (8, 10, 6), (0, 0.2 * q["nose_tip"], q["nose_tip"]))
    if q["bridge"]:
        push(v[8018], (9, 12, 11), (0, q["bridge"], 0))
        push(P("nasion"), (9, 12, 7), (0, q["bridge"] * 0.7, 0))
    if q["bridge_w"]:
        for i in (8016, 8018):
            for s in (1, -1):
                push(v[i] + [s * 0.008, -0.004, 0], (6, 9, 8), (s * q["bridge_w"], 0, 0))
    if q["nose_w"]:
        both("ala", (7, 11, 8), (q["nose_w"], 0, 0), (0, 0, -1))
        push(P("nose_tip"), (9, 9, 7), (0, -0.25 * q["nose_w"], 0))
    # Mouth
    corner = P("mouth_corner")
    lipz = (P("lip_up")[2] + P("lip_low")[2]) / 2
    if q["mouth_z"]:
        push(np.array([0, P("lip_up")[1], lipz]), (34, 25, 11), (0, 0, q["mouth_z"]))
    if q["mouth_w"]:
        both("mouth_corner", (11, 14, 8), (q["mouth_w"], -0.3 * q["mouth_w"], 0))
    half = abs(corner[0])
    inside = np.exp(-(np.abs(v[:, 0]) / (half * 0.86)) ** 4) * head * (v[:, 1] > P("lip_up")[1] - 0.030)
    if q["lip_up"]:
        t = (v[:, 2] - lipz) / (P("lip_top")[2] - lipz)
        w = np.interp(t, [-0.05, 0.05, 0.55, 1.0, 1.9], [0, 0.15, 0.75, 1.0, 0]) * inside
        v[:, 2] += w * q["lip_up"] * mm
        v[:, 1] += np.interp(t, [-0.05, 0.1, 0.55, 1.0, 1.7], [0, 0.6, 1.0, 0.45, 0]) * inside * q["lip_up"] * 0.75 * mm
    if q["lip_low"]:
        t = (lipz - v[:, 2]) / (lipz - P("lip_bottom")[2])
        w = np.interp(t, [-0.05, 0.05, 0.55, 1.0, 1.9], [0, 0.15, 0.75, 1.0, 0]) * inside
        v[:, 2] -= w * q["lip_low"] * mm
        v[:, 1] += np.interp(t, [-0.05, 0.1, 0.55, 1.0, 1.7], [0, 0.6, 1.0, 0.45, 0]) * inside * q["lip_low"] * 0.75 * mm
    if q["smile"]:
        s = q["smile"]
        both("mouth_corner", (12, 16, 9), (4.2 * s, -2.6 * s, 3.6 * s))
        both("mouth_corner", (15, 18, 13), (1.0 * s, 1.8 * s, 1.5 * s), (13, -4, 17))      # the cheeks bunch up
        both("lid_low", (12, 10, 5), (0, 0.4 * s, 1.0 * s), (0, 0, -1.5))
        push(np.array([0, P("lip_top")[1], P("lip_top")[2]]), (13, 14, 5), (0, -0.6 * s, -0.5 * s))
    # Lower face
    ch = P("chin")
    if q["chin_l"]:
        push(np.array([0, ch[1] - 0.02, P("menton")[2]]), (30, 42, 17), (0, 0, -q["chin_l"]))
    if q["chin_out"]:
        push(ch, (20, 24, 14), (0, q["chin_out"], 0))
    if q["chin_w"]:
        for s in (1, -1):
            push(ch + [s * 0.017, -0.012, -0.004], (13, 20, 13), (s * q["chin_w"], 0, 0))
    gon = np.array([0.058, 0.045, P("lip_low")[2] - 0.006])
    if q["jaw_w"]:
        for s in (1, -1):
            push(gon * [s, 1, 1], (24, 32, 24), (s * q["jaw_w"], 0, 0))
    if q["jaw_low"]:
        for s in (1, -1):
            push(gon * [s, 1, 1], (24, 32, 18), (0, 0, -q["jaw_low"]))
    if q["cheek"]:
        for s in (1, -1):
            push(np.array([s * 0.047, 0.100, lipz + 0.012]), (18, 24, 20), (s * q["cheek"], q["cheek"] * 0.5, 0))
    if q["cheekbone"]:
        for s in (1, -1):
            push(np.array([s * 0.058, 0.092, P("lid_low")[2] - 0.012]), (15, 22, 10), (s * q["cheekbone"], q["cheekbone"] * 0.5, 0))
    if q["neck_soft"]:
        push(np.array([0, ch[1] - 0.045, P("menton")[2] - 0.004]), (36, 26, 13), (0, 1.0 * q["neck_soft"], -q["neck_soft"]))
    if q["age"]:
        a = q["age"]
        for s in (1, -1):
            push(np.array([s * 0.036, 0.118, lipz - 0.006]), (13, 16, 13), (s * 0.8 * a, 0.4 * a, -2.2 * a))      # jowls
            push(np.array([s * 0.030, 0.130, lipz + 0.020]), (7, 12, 12), (0, -1.6 * a, 0))                       # fold beside the mouth
            push(np.array([s * 0.032, 0.132, P("lid_low")[2] - 0.008]), (9, 8, 4), (0, 0.9 * a, -0.6 * a))        # bags
            push(np.array([s * 0.058, 0.100, lipz + 0.024]), (13, 18, 15), (-1.4 * s * a, -1.0 * a, 0))           # hollower temples and cheeks
    if q["ear"] or q["ear_out"]:
        for s, face in ((1, 5), (-1, 4)):
            idx = np.unique(d["quads"][d["face_set"] == face])
            c = v[idx].mean(0) - [s * 0.008, 0, 0]
            w = np.zeros(len(v))
            w[idx] = np.clip((np.abs(v[idx, 0]) - (np.abs(v[idx, 0]).min())) / 0.006, 0, 1)
            v += (v - c) * (w * q["ear"])[:, None]
            v[:, 0] += s * w * q["ear_out"] * mm * np.clip((c[1] + 0.012 - v[:, 1]) / 0.03, 0, 1)
    if q["asym"]:
        r = np.random.default_rng(int(abs(sum((i + 1) * float(x) for i, x in enumerate(q.values()))) * 1000) % 2 ** 32)
        for _ in range(9):
            c = np.array([r.uniform(-0.05, 0.05), r.uniform(0.08, 0.15), r.uniform(P("menton")[2], P("glabella")[2])])
            push(c, r.uniform(16, 30), r.normal(size=3) * q["asym"])
    return v


def jaw_weights(d):
    """(jaw 0..1, share of the neck weight that is allowed), once per vertex, from the male scan."""
    v = d["male_scan"]
    P = lambda n: v[MID[n]]
    fs, quads, mirror = d["face_set"], d["quads"], d["mirror"]
    hinge = np.array([0.036, 1.548])
    ang = np.degrees(np.arctan2(hinge[1] - v[:, 2], v[:, 1] - hinge[0]))
    line = np.degrees(np.arctan2(hinge[1] - (P("lip_up")[2] + P("lip_low")[2]) / 2, P("lip_up")[1] - 0.004 - hinge[0]))
    out = np.clip((np.abs(v[:, 0]) - 0.020) / 0.022, 0, 1)             # 0 near the lips, 1 out on the cheek
    soft = 2.5 + 13 * out
    t = np.clip((ang - line + soft * (0.0 + 0.35 * out)) / (2 * soft) + 0.5, 0, 1)
    jaw = t * t * (3 - 2 * t)
    ids = lambda sets: np.unique(quads[np.isin(fs, sets)][quads[np.isin(fs, sets)] >= 0])
    up = [i for l in LIP_UP for i in l if i not in (2061, 1698, 1930, 2238, 2237)]
    low = [i for l in LIP_LOW for i in l if i not in (2061, 1699, 2239, 2054)]
    lo, hi = np.unique(np.r_[low, mirror[low]]), np.unique(np.r_[up, mirror[up]])
    jaw[ids([8])], jaw[ids([7])] = 1, 0
    jaw[lo], jaw[hi] = 1, 0
    for i in (2061, 1698, 1699, 2238, 2239, 2237, 2442, 2443):
        jaw[[i, mirror[i]]] = 0.45
    # Behind the chin the skin of the throat follows only a little.
    s = np.clip((v[:, 1] - 0.085) / 0.035, 0, 1)
    jaw *= np.where(v[:, 2] < P("menton")[2] + 0.02, s, 1) * np.clip((v[:, 1] - 0.02) / 0.03, 0, 1)
    head = np.zeros(len(v), bool)
    head[ids([17, 22, 7, 8, 2, 3, 4, 5])] = True
    jaw[~head] = 0
    p0, p1 = np.array([P("menton")[1], P("menton")[2]]), np.array([-0.045, 1.505])
    n = np.array([-(p1 - p0)[1], (p1 - p0)[0]])
    n = n / np.linalg.norm(n) * np.sign((p1 - p0)[0] * -1)
    n = n if n[1] > 0 else -n
    dist = (v[:, [1, 2]] - p0) @ n
    neck = 1 - np.clip((dist + 0.040) / 0.050, 0, 1)
    neck = neck * neck * (3 - 2 * neck)
    neck[~head] = 1
    return jaw, neck
