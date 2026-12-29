"""West Village F, storeys 3 to 7: puts the faces of the inner walls on the lines of the floor plan.

The plan draws a wall between two rooms as two lines. The border of the rooms runs somewhere between them, and with one thickness for each pair of rooms there
would be a step of a few centimetres wherever a wall gets thicker on one side only, while the plan has one straight line. So every wall moves until both
faces lie on their lines. Where several lines come into question, those of the room itself count most, then those that also fit the next piece of the wall.
Where the plan has no line, that of the next piece goes on. The insides of shafts and blocks stay as they were."""
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from interior_geom import polygons

REACH = 0.2          # how far a face may move
NONE = 0.2           # what a side without a line is worth: a line that runs along a small part of a wall only does not turn all of it
BORDER = 0.008       # the border of the two rooms stays at least this far inside the wall
CASED = {(6, "618")}  # rooms where the plan shows a casing by the back of the kitchen only
GUARD = 0.06         # beside the steps of flats 22 and 28 the plan has a slim board, no wall: the ways on both sides need every centimetre


def turn(w):
    """How far a wall may turn (sine): a short piece more, where the border of the rooms runs askew to a corner."""
    return float(np.clip(0.15 / w.L, 0.06, 0.25))


def _pieces(w, near, Q, U, rooms):
    """The lines beside a wall in its own frame: (from, to, z there, z there, rooms, slope)."""
    C = []
    for i in near:
        if abs(U[i, 0] * w.d[1] - U[i, 1] * w.d[0]) > turn(w):
            continue
        x, z = (Q[i] - w.p) @ w.d, (Q[i] - w.p) @ w.n
        x, z = (x, z) if x[0] < x[1] else (x[::-1], z[::-1])
        a, b = max(x[0], 0.0), min(x[1], w.L)
        if b - a > min(0.12, 0.5 * w.L):
            m = float((z[1] - z[0]) / (x[1] - x[0])) if x[1] - x[0] > 0.3 else 0.0
            z = np.interp((a, b), x, z)
            if abs(z.mean()) < w.t / 2 + REACH:
                C.append((a, b, float(z[0]), float(z[1]), rooms[i], m))
    return C


def _lines(w, C, span):
    """Pieces in one line together: (z at the start of the wall, slope, part of the wall it runs along, the same for each room, where it begins, where it ends).
    `span` is the length of the wall without its doors."""
    out, seen = [], []
    length = lambda G: min(1.0, shapely.length(shapely.union_all([LineString([(c[0], 0), (c[1], 0)]) for c in G])) / span) if G else 0.0
    for a, b, za, zb, _, m0 in sorted(C, key=lambda c: c[0] - c[1]):
        m = m0
        G = [j for j, c in enumerate(C) if abs((c[2] + c[3]) / 2 - (za + zb) / 2 - m * ((c[0] + c[1]) / 2 - (a + b) / 2)) < 0.006]
        if any(set(G) <= g for g in seen):
            continue
        seen.append(set(G))
        G = [C[j] for j in G]
        x, z = np.array([c[:2] for c in G]).ravel(), np.array([c[2:4] for c in G]).ravel()
        g = np.repeat([c[1] - c[0] for c in G], 2)
        cx, cz = np.average(x, weights=g), np.average(z, weights=g)
        if np.ptp(x) > 0.6:
            m = float((g * (x - cx) * (z - cz)).sum() / (g * (x - cx) ** 2).sum())
        out.append((float(cz - m * cx), m, length(G), {k: length([c for c in G if k in c[4]]) for k in set().union(*(c[4] for c in G))}, min(x), max(x)))
    return out


def _step(s):
    """What a step of s metres between two pieces of a wall is worth: none is good, a small one bad, a large one is another wall."""
    s = abs(s)
    return float(np.interp(s, (0.003, 0.012, 0.1, 0.14), (0.4, -0.2, -0.2, 0.0)))


class Lines:
    """The lines of the plan that are faces of walls, on one storey."""

    def __init__(self, S):
        rows = S.L["faces"]
        self.Q = np.stack([S.pt(np.array([r[1:3] for r in rows])), S.pt(np.array([r[3:5] for r in rows]))], 1)
        self.U = self.Q[:, 1] - self.Q[:, 0]
        self.U /= np.hypot(*self.U.T)[:, None]
        self.rooms = [set(r[0].split("|")) - {""} for r in rows]
        self.known = set().union(*self.rooms)
        self.tree = shapely.STRtree(shapely.linestrings(self.Q))
        D = [d for d in S.L["doors"] + S.L["closets"] if "at" in d]
        self.doors, self.widths = S.pt(np.array([d["at"] for d in D])), np.array([d.get("w", 0.9) for d in D])

    def pieces(self, w):
        return _pieces(w, self.tree.query(shapely.buffer(LineString([w.p, w.q]), w.t / 2 + REACH + 0.02)), self.Q, self.U, self.rooms)

    def openings(self, w):
        """Doors in a wall: (middle, width)."""
        x, z = (self.doors - w.p) @ w.d, (self.doors - w.p) @ w.n
        return [(float(a), float(b)) for a, b in zip(x[abs(z) < 0.4], self.widths[abs(z) < 0.4]) if 0 < a < w.L]

    def beside(self, w):
        return _lines(w, self.pieces(w), max(w.L - sum(b for _, b in self.openings(w)), 0.4 * w.L))

    def keys(self, w, sg):
        """The names under which the plan knows the rooms on one side of a wall."""
        k = {s.opts.get("plan") or "" for s in sides(w, sg)}
        return k | {x[:-1] for x in k if x not in self.known}


def shaft(s):
    return s.type in ("stair", "elevator")


def sides(w, sg):
    return getattr(w, "sides", ((w.a,), (w.b,)))[0 if sg > 0 else 1]


def _chain(C, w, sg, keys, doors):
    """The best line along one side of a wall as a polyline: pieces that go on from one to the next, also across a door. [(along the wall, z), ...]"""
    C = sorted((c for c in C if min(c[2], c[3]) * sg > -0.15), key=lambda c: c[0])
    own = lambda c: any(k in c[4] for k in keys)
    best = {}
    for j in range(len(C) - 1, -1, -1):
        c = C[j]
        value, after = 0.0, None
        for i in range(j + 1, len(C)):
            n = C[i]
            gap = n[0] - c[1]
            door = gap < 1.5 and any(c[1] - 0.1 < x < n[0] + 0.1 for x in doors)
            if gap > -0.05 and (gap < 0.05 or door) and abs(c[3] + c[5] * gap / 2 - n[2] + n[5] * gap / 2) < (0.008 if gap < 0.05 else 0.025) and best[i][0] > value:
                value, after = best[i][0], i
        best[j] = ((1.2 if own(c) else 0.7) * (c[1] - c[0]) - abs((c[2] + c[3]) / 2 * sg - w.t / 2) * (c[1] - c[0]) + value, after)
    if not best:
        return []
    j, X = max(best, key=lambda j: best[j][0]), []
    while j is not None:
        X += [(C[j][0], C[j][2]), (C[j][1], C[j][3])]
        j = best[j][1]
    return X


def bends(S, walls):
    """The corridors are slightly curved, their walls bend every few metres. The border of the rooms may run straight there: the wall gets a joint at each bend."""
    if not S.L.get("faces"):
        return walls
    S.faces, out = Lines(S), []
    for w in walls:
        X = []
        if w.style == "wall" and w.a is not None and w.L > 1.2 and not S.guard(w):
            C = S.faces.pieces(w)
            at = [x for x, _ in S.faces.openings(w)]
            for sg in (1, -1):
                if any(s.solid or shaft(s) for s in sides(w, sg)):
                    continue
                line = _chain(C, w, sg, S.faces.keys(w, sg), at)
                if len(line) > 2:
                    line = shapely.get_coordinates(shapely.simplify(LineString(line), 0.006))
                    X += [float(x) for x, _ in line[1:-1]]
        x = [(w.p, 0.0)]
        for c in sorted(X):
            for s in at:                                                     # a door stays in one piece
                if abs(s - c) < 0.6:
                    c = s + (0.6 if c > s else -0.6)
            if c - x[-1][1] > 0.35 and w.L - c > 0.35:
                x.append((w.at(c), c))
        if len(x) == 1:
            out.append(w)
            continue
        x.append((w.q, w.L))
        for (p, _), (q, _) in zip(x, x[1:]):
            v = type(w)(p, q, w.a, w.b, w.t, w.style)
            v.sides = [list(sides(w, 1)), list(sides(w, -1))]
            out.append(v)
    return out


def _casing(S, w, sg, state, U):
    """Behind some kitchens and tubs the plan has a second line that runs askew to the wall: a casing of the pipes, up to 20 cm deep at one end. It fills the wedge."""
    z, m, t = state[:3]
    least = 0.5 if any((S.lv, s.opts.get("plan")) in CASED for s in sides(w, sg)) else 0.8
    best = None
    for u, z0, mm, _, x0, x1 in U:
        x0, x1 = 0.0 if x0 < 0.25 else x0, w.L if x1 > w.L - 0.25 else x1
        for x, b in S.faces.openings(w):                                     # not in front of a door
            b = b / 2 + 0.1
            if x0 < x + b and x1 > x - b:
                x0, x1 = max(((x0, x - b), (x + b, x1)), key=lambda v: v[1] - v[0])
        gap = [(z0 + mm * x - z - m * x) * sg - t / 2 for x in (x0, x1)]
        if u > least and x1 - x0 > 0.5 and max(gap) > 0.06 and min(gap) > -0.01 and (best is None or u > best[0]):
            best = u, x0, x1, z0, mm
    if best is None:
        return []
    _, x0, x1, z0, mm = best
    return [Polygon([w.p + w.d * x + w.n * y for x, y in ((x0, z0 + mm * x0), (x1, z0 + mm * x1), (x1, z + m * x1), (x0, z + m * x0))])]


def on_lines(S, walls, meet):
    if not S.L.get("faces"):
        return
    index = {id(w): k for k, w in enumerate(walls)}
    guards = [w for w in walls if S.guard(w)]
    for w in guards:
        w.put(w.p, w.q, GUARD)
    use = [k for k, w in enumerate(walls) if w.style == "wall" and w.a is not None and w.L > 0.2 and w not in guards]
    seen = {(k, sg): not any(s.solid or shaft(s) for s in sides(walls[k], sg)) for k in use for sg in (1, -1)}

    # the lines that each side may lie on, with what they are worth
    U1 = {}
    for k in use:
        w = walls[k]
        G = S.faces.beside(w)
        for sg in (1, -1):
            keys, H = S.faces.keys(w, sg), []
            for z0, m, cover, own, x0, x1 in G if seen[k, sg] else ():
                z = (z0 + m * w.L / 2) * sg
                o = max((own.get(x, 0.0) for x in keys), default=0.0)
                if z > (-0.13 if o > 0.3 else -0.025) and abs(z - w.t / 2) < REACH:
                    H.append((1.2 * o + 0.7 * (cover - o) - abs(z - w.t / 2) - 5 * abs(m) * w.L * (1 - cover), z0, m, max(cover * w.L, 0.05), x0, x1))
            U1[k, sg] = list(H)
            for g in H:                                                      # the wall bends at a door: straight on from one line to the other
                for h in H:
                    if g[4] < 0.3 and h[5] > w.L - 0.3 and g[5] < h[4] + 0.1 and abs(g[2] - h[2]) > 0.008:
                        m = (h[1] + h[2] * w.L - g[1]) / w.L
                        off = max(abs(g[1] + g[2] * g[5] - g[1] - m * g[5]), abs(h[1] + h[2] * h[4] - g[1] - m * h[4]))
                        if off < 0.06:
                            U1[k, sg].append((sum(x[0] + 5 * abs(x[2]) * w.L * (1 - x[3] / w.L) for x in (g, h)) - 2 * off, g[1], m, g[3] + h[3], 0.0, w.L))

    # the pieces that go on in line with each end, also across the short piece of a jog
    along = lambda o, w: abs(o.d[0] * w.d[1] - o.d[1] * w.d[0]) < max(turn(o), turn(w)) + 0.01
    def ahead(k, e, far=True):
        w = walls[k]
        for o, oe in meet.get(2 * k + e, ()):
            j = index[id(o)]
            if j in used and along(o, w) and (o.d @ w.d > 0) == (oe != e):
                yield j, oe, 1 if o.n @ w.n > 0 else -1
            elif far and o.L < 0.2:
                for v, ve in meet.get(2 * j + 1 - oe, ()):
                    i = index[id(v)]
                    if i in used and i != k and along(v, w) and (v.d @ w.d > 0) == (ve != e):
                        yield i, ve, 1 if v.n @ w.n > 0 else -1
    used = set(use)
    flow = lambda A, B: any(x is y or not (x.solid or y.solid) and S.fl.relation(x, y) == "open" for x in A for y in B)
    line = {}
    for k in use:
        line[k] = []
        for e in (0, 1):
            for j, je, same in ahead(k, e):
                F = [sg for sg in (1, -1) if seen[k, sg] and seen[j, sg * same] and flow(sides(walls[k], sg), sides(walls[j], sg * same))]
                if F and all(j != x[0] for x in line[k]):
                    line[k].append((j, je, e, same, F))
    state = {k: (0.0, 0.0, walls[k].t, False, False) for k in use}           # middle at the start, slope, thickness, side a on a line, side b on a line
    door = {(k, e) for k in use for x, _ in S.faces.openings(walls[k]) for e in (0, 1) if (walls[k].L - x if e else x) < 0.9}      # ends beside a door

    def face(k, sg, x):
        z, m, t = state[k][:3]
        return z + m * x + sg * t / 2

    def beside(k, st):
        """How well a wall in this state goes on in the next ones."""
        w, v = walls[k], 0.0
        for j, je, e, same, F in line[k]:
            o = walls[j]
            c = ((w.q if e else w.p) + (o.q if je else o.p)) / 2
            x, y = float((c - w.p) @ w.d), float((c - o.p) @ o.d)
            for sg in F:
                P = o.p + o.d * y + o.n * face(j, sg * same, y)
                s = abs(float((P - w.p) @ w.n) - (st[0] + st[1] * x + sg * st[2] / 2))
                if (k, e) in door or (j, je) in door:                        # it turns a little later on
                    s = max(0.0, s - 0.02)
                v += _step(s) * min(1.0, o.L / 0.4) * (1.0 if state[j][3 if sg * same > 0 else 4] else 0.3)
        return v

    def options(k):
        w, h, c = walls[k], walls[k].t / 2, walls[k].L / 2
        A = {sg: [(NONE, None, 0.0, 0.0, c)] + [(*g[:4], c) for g in U1[k, sg]] for sg in (1, -1)}      # worth, z at the start, slope, weight, where it must fit best
        for j, je, e, same, F in line[k]:
            o = walls[j]
            for sg in F:
                if state[j][3 if sg * same > 0 else 4]:
                    P = np.array([o.p + o.d * y + o.n * face(j, sg * same, y) for y in (0.0, o.L)])
                    x, z = (P - w.p) @ w.d, (P - w.p) @ w.n
                    m = float((z[1] - z[0]) / (x[1] - x[0])) if o.L > 0.5 else 0.0
                    z0 = float(z[je] - m * x[je])
                    if (z0 + m * c) * sg > -0.025 and abs((z0 + m * c) * sg - h) < REACH:
                        A[sg] += [(-abs((z0 + m * c) * sg - h), z0, m, 0.05, x) for x in (c, w.L * e)]
        hung = shaft(w.a) or shaft(w.b)
        for ua, za, ma, ga, xa in A[1]:
            for ub, zb, mb, gb, xb in A[-1]:
                if za is None and zb is None:
                    yield ua + ub, (0.0, 0.0, w.t, False, False)
                    continue
                if (xa != c or xb != c) and None not in (za, zb) and abs(ma - mb) > 0.015:      # a wedge
                    continue
                m = 0.0 if hung else (ma * ga + mb * gb) / (ga + gb)
                a = None if za is None else za + ma * xa + m * (c - xa)
                b = None if zb is None else zb + mb * xb + m * (c - xb)
                a = a if a is not None else h if not seen[k, 1] else b + 2 * h
                b = b if b is not None else -h if not seen[k, -1] else a - 2 * h
                a, b = max(a, b + 0.08) if w.a.solid else a, min(b, a - 0.08) if w.b.solid else b      # inside a block nobody sees it
                t = a - b
                if not 0.05 < t < 0.5 or "elevator" in (w.a.type, w.b.type) and abs(a + b) / 2 > 0.035:
                    continue
                yield ua + ub - (0.3 if not 0.06 < t < 0.45 else 0.0), ((a + b) / 2 - m * c, m, t, za is not None, zb is not None)

    order = sorted(use, key=lambda k: -max((x[0] for sg in (1, -1) for x in U1[k, sg]), default=0.0) * min(walls[k].L, 2.0))
    for k in order:
        state[k] = max(options(k), key=lambda x: x[0])[1]
    for _ in range(8):
        change = 0
        for k in order:
            if line[k]:
                best = max(((u + beside(k, st), st) for u, st in options(k)), key=lambda x: x[0])[1]
                change += max(abs(x - y) for x, y in zip(best[:3], state[k][:3])) > 1e-4
                state[k] = best
        if not change:
            break
    for k in use:                                                            # a wall that bends at its door: turn it a little, so that it meets the next piece
        w, D = walls[k], S.faces.openings(walls[k])
        for j, je, e, same, F in line[k]:
            o = walls[j]
            P = [o.p + o.d * o.L * je + o.n * face(j, sg * same, o.L * je) for sg in F if state[j][3 if sg * same > 0 else 4]]
            s = [float((x - w.p) @ w.n) - face(k, sg, w.L * e) for x, sg in zip(P, [sg for sg in F if state[j][3 if sg * same > 0 else 4]])]
            if not s or max(map(abs, s)) < 0.006 or max(s) - min(s) > 0.02:
                continue
            s = sum(s) / len(s)
            for x, b in D if (k, e) in door else ():
                if (w.L - x if e else x) < 0.9 and abs(s) < 0.07 and abs(s) * max(0.0, (x if e else w.L - x) - b / 2) / w.L < 0.02:
                    z, m, t, *on = state[k]
                    state[k] = (z, m + s / w.L, t, *on) if e else (z + s, m - s / w.L, t, *on)
                    break

    cased = {id(g) for g in getattr(S, "casings", ())}                       # derive() may come a second time
    S.fl.columns = [c for c in S.fl.columns if id(c[0]) not in cased]
    S.casings = [g for k in use for sg in (1, -1) if seen[k, sg] for g in _casing(S, walls[k], sg, state[k], U1[k, sg])]
    S.fl.columns += [(g, None) for g in S.casings]
    for k in use:
        w, (z, m, t, a, b) = walls[k], state[k]
        if not (a or b):
            continue
        z = np.array([z, z + m * w.L])
        for sg, s, o in ((1, w.a, w.b), (-1, w.b, w.a)):                     # the border lies outside the wall: this strip goes to the room on that side
            d = BORDER - (z * sg + t / 2)
            if d.max() > 0.002 and not shaft(o):
                d = np.maximum(d, 0.0) + 0.002
                strip = shapely.buffer(Polygon([w.p, w.q, w.q - w.n * sg * d[1], w.p - w.n * sg * d[0]]), 0)
                for r, g in ((s, shapely.union_all([s.poly, strip], grid_size=1e-3)), (o, shapely.difference(o.poly, strip, grid_size=1e-3))):
                    r.poly = max(polygons(g), key=lambda p: p.area)
        if shaft(w.a) or shaft(w.b):
            z = np.clip(z, BORDER - t / 2, t / 2 - BORDER)
        w.put(w.p + w.n * z[0], w.q + w.n * z[1], t)
    for j, v in enumerate(walls):                                            # a short piece in line with a longer one goes along with it
        if v.style != "wall" or v.a is None or v.L > 0.2:
            continue
        best = None
        for e in (0, 1):
            for o, _ in meet.get(2 * j + e, ()):
                k = index[id(o)]
                if k in used and abs(o.d @ v.d) > 0.95 and (best is None or o.L > best.L):
                    same = 1 if o.n @ v.n > 0 else -1
                    fit = [flow(sides(v, sg), sides(o, sg * same)) or all(s.solid for s in sides(v, sg)) for sg in (1, -1)]      # inside a block nobody sees it
                    if all(fit) or v.L < 0.1 and any(fit):
                        best = o
        if best:
            p, q = (x + best.n * ((best.p - x) @ best.n) for x in (v.p, v.q))
            v.put(p, q, best.t)
    for v in walls:                                                          # partitions of wardrobes that hang on a wall: up to its middle
        if v.a is None:
            for e in (0, 1):
                end = v.q if e else v.p
                for k in use:
                    w = walls[k]
                    x, z = (end - w.p) @ w.d, (end - w.p) @ w.n
                    if 0 < x < w.L and abs(z) < w.t / 2 + 0.15 and abs(v.d @ w.n) > 0.7:
                        end = end - v.d * z / (v.d @ w.n)
                        v.put(*((v.p, end) if e else (end, v.q)), v.t)
                        break
