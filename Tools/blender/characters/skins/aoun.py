"""President Aoun: navy suit, white shirt, blue tie, round olive glasses, and the playful sneakers he is known for."""
import numpy as np

from kit import paint as P
from kit import wear as W
from kit.geo import smoothstep
from kit.paint import lin
from kit.sdf import V, ell, smax, solid, tidy

NAVY, BLUE, WHITE = "#1C2541", "#3C62C0", "#F3F4F6"
BUTTON, HEM, THIGH = 1.105, 0.822, 0.081
STRIPE = "#4A5C94"
DIP = (0.10, 0.90, 0.012)                                    # edges at the neck stay high at the sides
RING = dict(rx=0.078, ry=0.077, y0=0.002, base=1.45, slope=0.30, flare=0.0, lean=0.30)


def build(H):
    from kit import ops
    from kit.part import Part
    j = H.j
    parts = [H.head(2500, scalp=0.45, density=2.1, tone="#E2B799", brows="#1E1A18", brow=1.9, age=0.9, blush=0.9, shaved=0.34), H.eyes(iris=lin("#3A2412")), H.lashes(0.003), H.teeth(), H.hand(660, tone="#E2B799")]
    gap = lambda z: np.where(z > BUTTON, (z - BUTTON) * 0.235, np.where(z < 0.99, (np.maximum(0.99 - z, 0) / 0.2) ** 1.5 * 0.062, -0.02))
    rows = ((HEM, 0.196, 0.140, -0.122), (0.90, 0.192, 0.142, -0.126), (0.97, 0.184, 0.148, -0.121), (1.05, 0.173, 0.156, -0.101), (1.12, 0.170, 0.158, -0.095), (1.20, 0.184, 0.159, -0.106), (1.30, 0.200, 0.158, -0.124), (1.38, 0.202, 0.138, -0.127))
    jacket, jo = W.suit(H, rows, HEM, gap, neck=RING, stand=1.498, slope=DIP, thigh=THIGH, knee=0.071, paint="jacket")
    parts.append(jacket)
    lap = W.ride(W.lapels(H, jo, BUTTON - 0.004, 1.388, 0.130, 0.076, 1.460, hole=lambda q: W.neck_ring(q, **RING), back=0.043, edge=(1.498, DIP), tris=640, height=0.0074, paint="lapels", density=1.1), jacket)
    W.hollow(jacket, lap)
    parts.append(lap)
    parts.append(W.buttons(jo, H, [(-0.003, BUTTON - 0.004), (-0.003, BUTTON - 0.098)], 0.0095, color="#0E1220"))
    shirt, so = W.shirt_front(H, ease=0.004, high=1.516, slope=DIP, lean=(0.010, 0.042), band=(0.068, 0.066), paint="shirt")
    W.ride(shirt, jacket, free=(0.014, 0.040))
    collar = W.ride(W.collar(H, so, high=1.516, slope=DIP, depth=0.0215, height=0.0050, color=WHITE, density=1.1), shirt)
    W.hollow(collar, lap, jacket, reach=0.025)
    parts += [shirt, collar, W.ride(W.tie(H, so, 1.05, 1.452, color=BLUE), shirt), W.cuffs(H, color=WHITE)]
    # Pocket square.
    c = W.onto(jo, -0.110, 1.330, lift=0.001)
    puff = lambda p: smax(np.minimum(np.minimum(ell(p, c + V(-0.014, 0, 0.004), (0.018, 0.0085, 0.020)), ell(p, c + V(0.004, 0.001, 0.009), (0.017, 0.0085, 0.020))), ell(p, c + V(0.020, 0.0015, 0.002), (0.015, 0.008, 0.018))), c[2] - 0.006 - p[:, 2], 0.001)
    g = solid(puff, c - 0.04, c + 0.04, 0.0020, 1)
    low = ops.decimate(g, 90)
    tidy(low, np.zeros(len(low.f), int))
    parts.append(Part("puff", H.weigh(low, 10, 0), g, paint="tie", color="#F2F4FA", mark="#4B73CF", pitch=0.0080, size=0.0014, drop=1, density=1.2))
    parts.append(W.trousers(H, thigh=THIGH, hem=0.0725, knee=0.072, floor=0.032, crease=0.0055, stack=0.6, folds=0.75, bend=0.0050, color=NAVY, pin=STRIPE, weave="twill", scale=0.0018, shade=0.05))
    parts.append(W.shoes(H, "sneaker", paint="sneaker", upper="#B8202C", sole="#F2F0EA", lace="#F2F0EA", heel_tab=NAVY))
    parts += W.glasses(H, radius=0.0238, wire=0.0022, down=0.0025)
    return parts, {}


def paint_jacket(px, c, **o):
    x, y, z = px.p.T
    P.suit(px, c, NAVY, STRIPE, amount=0.20, **o)
    front = px.n[:, 1] > 0.15
    body = px.q[:, 0] < c.j["upperarm_r"][0] + 0.05
    # Pockets with flaps, breast welt, front edge, darts, buttons on the sleeve.
    u, v = np.abs(x) - 0.128, z - 0.945 + 0.10 * (np.abs(x) - 0.128)
    s = np.maximum(np.abs(u) - 0.066, np.abs(v) - 0.022)
    f = front & body
    px.h += 0.0013 * px.on(s) * f
    px.groove(np.where(f, s, 1), 0.0022, 0.0007, 0.4).stitches(np.where(f, s + 0.004, 1), u + v, 0.004)
    u, v = x + 0.110, z - 1.318 - 0.12 * (x + 0.110)
    s = np.maximum(np.abs(u) - 0.046, np.abs(v) - 0.0095)
    px.h += 0.0010 * px.on(s) * f
    px.groove(np.where(f, s, 1), 0.0020, 0.0006, 0.4)
    px.groove(np.where(f & (z < BUTTON) & (z > 0.90), x + 0.010, 1), 0.0022, 0.0010, 0.5)
    px.groove(np.where(front & body & (z < 1.30), np.abs(x) - 0.098 - 0.03 * (1.30 - z), 1), 0.0020, 0.0004, 0.25)
    t = c.arm(px.q)
    e, w = c.j["forearm_r"], c.j["hand_r"]
    ax = (w - e) / np.linalg.norm(w - e)
    side = np.array([0, -1.0, 0]) + ax * ax[1]
    side /= np.linalg.norm(side)
    out = np.cross(ax, side)
    d = px.q - e
    for k in range(4):
        l = d @ ax - np.linalg.norm(w - e) * 0.83 + 0.013 * k
        r = np.hypot(l, d @ out * 1.0) - 0.0052
        px.lay(px.on(r) * (d @ side > 0) * ~body, "#0E1220", 0.3, lift=0.0012)


def paint_lapels(px, c, **_):
    P.cloth(px, c, NAVY, 0.76, "twill", 0.0018, 0.00012, 0.05, 0.05, 0.02)
    px.edges(lin(NAVY) * 1.5, 0.35)


def paint_shirt(px, c, **_):
    P.cloth(px, c, WHITE, 0.72, "plain", 0.0016, 0.00008, 0.03, 0.02, 0.015)
    x, z = px.p[:, 0], px.p[:, 2]
    f = (px.n[:, 1] > 0.2) & (z < 1.44)
    px.groove(np.where(f, np.abs(x) - 0.017, 1), 0.0016, 0.0004, 0.15)


def paint_sneaker(px, c, **o):
    P.shoe(px, c, **o)
    fo, A = c.foot_frame()
    a, f, u = ((px.p - fo) @ A.T).T
    # Our own paw print on the outside.
    k = o["form"]
    y, z = f - k["bend"] + 0.045, u - k["ledge"] - 0.019
    d = np.hypot(y / 1.15, z + 0.003) - 0.0062
    for dy, dz in ((-0.0095, 0.0045), (-0.0035, 0.0098), (0.0040, 0.0098), (0.0100, 0.0045)):
        d = np.minimum(d, np.hypot(y - dy, z - dz) - 0.0027)
    px.lay(px.on(d) * (px.n @ A[0] > 0.4), "#F2F0EA", 0.6, lift=0.0004)
