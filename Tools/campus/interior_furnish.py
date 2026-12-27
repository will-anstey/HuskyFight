"""Furniture, lamps, signs and loot by type of room."""
import math
import zlib

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

import interior_props as props
from interior_geom import TAG, fwd, orect, polygons, right, yaw_of, shrink
from interior_model import CIRCULATION
from interior_room import Room, obb

COLORS = ("teal", "orange", "navy", "grey", "yellow", "black")


# ---------------------------------------------------------------- helpers

def posters(R, n, walls=None):
    for _ in range(n):
        R.on_wall(f"poster_{R.rnd.randint(2, 32):02d}", walls or R.walls(1.0))


def bins(R, near=None):
    """Trash and recycling side by side."""
    near = R.door_point() if near is None else near
    for e, a, b in sorted(R.spots(1.0, 0, 0.95, 0.08, low=True), key=lambda x: np.hypot(*(x[0].at(np.clip((near - x[0].p) @ x[0].d, x[1], x[2])) - near)))[:6]:
        s = float(np.clip((near - e.p) @ e.d, a + 0.5, b - 0.5))
        if R.stand(e, "trash_bin", s - 0.25) and R.stand(e, "recycling_bin", s + 0.25):
            return True
    return False


def chairs_at(R, name, p, yaw, w, d, sides="fb", per=2, pull=0.08, jitter=0.12):
    """Chairs around a table w x d at p. Sides f b l r as seen from the table's front."""
    r, f = right(yaw), fwd(yaw)
    z = props.size(props.pick(name))[1] / 2
    n = 0
    for side in sides:
        if side in "fb":
            sg = 1 if side == "f" else -1
            for i in range(per):
                q = p + r * ((i + 0.5) / per - 0.5) * w * (0.92 if per > 1 else 1) + f * sg * (d / 2 + z * pull_in(name) + pull)
                n += R.put(name, q, yaw + (math.pi if sg > 0 else 0) + R.rnd.uniform(-jitter, jitter), pad=-0.03)
        else:
            sg = 1 if side == "r" else -1
            q = p + r * sg * (w / 2 + z * pull_in(name) + pull)
            n += R.put(name, q, yaw + (-math.pi / 2 if sg > 0 else math.pi / 2) + R.rnd.uniform(-jitter, jitter), pad=-0.03)
    return n


def pull_in(name):
    return 0.75


def round_table(R, p, table="table_round", chair="chair_cafe", n=4):
    """Round or small square table; the chairs are tucked in a little."""
    a0 = R.rnd.uniform(0, 1.5) if table == "table_round" else math.atan2(R.d[1], R.d[0]) + R.rnd.uniform(-0.1, 0.1)
    d = props.size(props.pick(table))[0] / 2
    if not R.free(obb(p[0], p[1], d + 0.35, d + 0.35, a0, 0, 0.74)):
        return False
    R.put(table, p, a0, pad=-0.14 if table == "table_round" else -0.02, check=False)
    for i in range(n):
        a = a0 + 2 * math.pi * i / n + (R.rnd.uniform(-0.12, 0.12) if n > 4 else 0)
        q = np.asarray(p) + np.array([math.cos(a), math.sin(a)]) * (d + 0.24)
        R.put(chair, q, yaw_of(np.asarray(p) - q) + R.rnd.uniform(-0.15, 0.15), pad=-0.05)
    return True


def sofa_group(R, p, yaw, color=None, table="table_cafe"):
    """Sofa, two armchairs and a low table; yaw = the way the sofa looks."""
    c = color or R.rnd.choice(COLORS)
    c2 = R.rnd.choice(COLORS)
    f, r = fwd(yaw), right(yaw)
    p = np.asarray(p, float)
    if not R.put(f"sofa_{c}", p, yaw):
        return False
    R.put(table, p + f * 1.05, yaw + 0.1)
    for sg in (-1, 1):
        R.put(f"armchair_{c2}", p + f * 1.5 + r * sg * 1.15, yaw + math.pi / 2 * -sg + R.rnd.uniform(-0.25, 0.25))
    return True


def board_wall(R, want_screen=True, min_w=2.6, avoid_door=True):
    """The wall that the room looks at: few openings, away from the doors, as wide as possible."""
    best = None
    for e in R.walls(2.7):
        fr = e.free(0.85, 2.1, 0.15)
        if not fr:
            continue
        a, b = max(fr, key=lambda x: x[1] - x[0])
        if b - a < min_w:
            continue
        depth = sight(R, e.at((a + b) / 2, 0.05), e.n)
        sc = min(b - a, 7) + min(depth, 9) * 0.8 - (4 if e.windows > 0.2 * e.L else 0) - (2.5 if e.door and avoid_door else 0)
        sc += 1.5 * abs(float(e.n @ R.d))              # side walls, so that the daylight comes from the side
        if best is None or sc > best[0]:
            best = (sc, e, a, b, depth)
    return best[1:] if best else None


def sight(R, p, d, reach=40.0):
    g = shapely.intersection(R.net, LineString([p, p + d * reach]))
    if g.is_empty:
        return 0.0
    g = min(getattr(g, "geoms", [g]), key=lambda x: x.distance(Point(p)))
    return float(((shapely.get_coordinates(g) - p) @ d).max())


def front(R, e, a, b, screen=True, podium=True, wide=True):
    """Boards, projection screen and lectern on the wall e between a and b. Returns the middle along the wall."""
    m, w = (a + b) / 2, b - a
    m = float(np.clip(m, a + 1.3, b - 1.3))
    if screen and w > 5.1:
        on = R.rnd.random() < 0.5
        R.stand(e, "whiteboard_wall_notes" if R.rnd.random() < 0.5 else "whiteboard_wall", m - 1.3)
        R.stand(e, "screen_projector_on" if on else "screen_projector", m + 1.35)
        if w > 7.8 and wide:
            R.stand(e, "whiteboard_wall", m - 3.8 if m - a > 5 else m + 3.9)
    elif screen and R.rnd.random() < 0.4:
        R.stand(e, "screen_projector_on" if R.rnd.random() < 0.6 else "screen_projector", m)
    else:
        R.stand(e, R.rnd.choice(("whiteboard_wall", "whiteboard_wall_notes")), m)
    if podium:
        s = m + min(w / 2 - 0.5, 2.6) * R.rnd.choice((-1, 1))
        R.put("podium", e.at(s, 1.15), e.yaw)
    return m


# ---------------------------------------------------------------- teaching

def seats(R, e, m, first, kind, chair, pitch_v, pitch_u, aisle=1.1, max_rows=30, tier=None, skip=0.04):
    """Rows of seats that look at the wall e. Rows run along the wall, m is the middle."""
    depth = sight(R, e.at(np.clip(m, 0.3, e.L - 0.3), 0.05), e.n)
    look = e.yaw + math.pi
    n = 0
    rows = min(int((depth - first - 0.75) / pitch_v) + 1, max_rows)
    U = [float((c - e.p) @ e.d) for c in shapely.get_coordinates(R.net)]
    lo, hi = min(U) + 0.55, max(U) - 0.55
    width = hi - lo
    cols = int(width / pitch_u)
    mid = width > 9.5                                   # wide rooms get an aisle in the middle
    for i in range(rows):
        v = first + i * pitch_v
        for j in range(cols):
            u = lo + (width - cols * pitch_u) / 2 + (j + 0.5) * pitch_u
            if mid and abs(u - (lo + hi) / 2) < aisle / 2:
                continue
            if R.rnd.random() < skip:
                continue
            p = e.at(u, v)
            yaw = look + R.rnd.uniform(-0.05, 0.05)
            if kind == "seat":
                n += R.put(chair, p + e.d * R.rnd.uniform(-0.03, 0.03), yaw)
            elif R.put("table_seminar", p, look, pad=0.0):
                n += 1
                for k in (-0.42, 0.42):
                    q = p + e.n * (0.45 + 0.24 + R.rnd.uniform(0, 0.15))
                    n += R.put(chair, q + e.d * k, look + R.rnd.uniform(-0.2, 0.2), pad=-0.03) or R.put(chair, q + e.d * k * 1.08, look, pad=-0.08)
    return n


def classroom(R):
    w = board_wall(R)
    if w is None:
        return seminar(R)
    e, a, b, depth = w
    m = front(R, e, a, b)
    style = R.rnd.random()
    c = R.B.palette.get("seat") or R.rnd.choice(("chair_tablet", "chair_tablet_grey", "chair_tablet_red", "chair_tablet_wood"))
    if style < 0.5 or depth < 5.5:
        seats(R, e, m, 2.75, "seat", c, 1.0, 0.76)
    elif style < 0.82:
        seats(R, e, m, 2.7, "table", R.rnd.choice(("chair_task", "chair_cafe_black", "chair_cafe")), 1.95, 1.95)
    else:                                               # group tables
        nu, nv = max(1, int((R.W - 0.8) / 2.7)), max(1, int((R.D - 0.8) / 2.6))
        for i in range(nu):
            for j in range(nv):
                p = R.uv(R.u0 + 0.4 + (R.W - 0.8) * (i + 0.5) / nu, R.v0 + 0.4 + (R.D - 0.8) * (j + 0.5) / nv)
                if (p - e.p) @ e.n > 2.6:
                    round_table(R, p, "table_round", "chair_cafe_black", 5)
    R.on_wall("notice_board" if R.rnd.random() < 0.5 else "whiteboard_wall", [x for x in R.walls(2) if x is not e])
    posters(R, R.rnd.randint(0, 2), [x for x in R.walls(1) if x is not e])
    R.on_wall("trash_bin", near=R.door_point())


def lecture(R):
    """Hall with seats that rise towards the back; the doors are beside the screen."""
    e = max((x for x in R.walls(4)), key=lambda x: (x.L if x.other is not None and x.other.type in CIRCULATION else 0) + (3 if x.door else 0))
    depth = sight(R, e.at(e.L / 2, 0.05), e.n)
    fr = e.free(0.85, 2.1, 0.2)
    if depth < 7 or not fr:
        return classroom(R)
    a, b = max(fr, key=lambda x: x[1] - x[0])
    if b - a < 2.7:
        return classroom(R)
    m = front(R, e, a, b, wide=True)
    U = [float((c - e.p) @ e.d) for c in shapely.get_coordinates(R.net)]
    lo, hi = min(U), max(U)
    first, pitch = 3.2, 1.0
    rows = int((depth - first - 0.3) / pitch)
    rise = min(0.17, max(0.0, (R.h - 2.15) / max(rows - 1, 1)))
    if any(np.dot(d[0] - e.p, e.n) > first and d[3].kind == "wall" for d in R.doors):
        rise = 0.0                                      # a door further back needs a level floor
    carpet = R.s.floor
    chair = R.B.palette.get("hall_seat") or R.rnd.choice(("chair_lecture", "chair_lecture_navy", "chair_lecture_grey"))
    aisles = [lo + 0.55, hi - 0.55] + ([(lo + hi) / 2] if hi - lo > 12 else [])
    for i in range(rows):
        v0 = first + i * pitch - 0.35
        y = rise * i
        if y > 0.02:
            q = Polygon([e.at(lo - 1, v0), e.at(hi + 1, v0), e.at(hi + 1, depth + 2 if i == rows - 1 else v0 + pitch), e.at(lo - 1, depth + 2 if i == rows - 1 else v0 + pitch)])
            for g in polygons(shapely.intersection(R.net, q)):
                if g.area < 0.2:
                    continue
                R.mesh.flat(carpet, g, R.y + y)
                x = shapely.intersection(LineString([e.at(lo - 1, v0), e.at(hi + 1, v0)]), R.net)
                for s in getattr(x, "geoms", [x]):
                    c = shapely.get_coordinates(s)
                    if len(c) > 1:
                        s0, s1 = sorted(float((k - e.p) @ e.d) for k in (c[0], c[-1]))
                        R.mesh.vrect("rubber_black", e.at(s1, v0), e.at(s0, v0), R.y + y - rise, R.y + y)
                c = [e.at(lo - 0.05, v0), e.at(hi + 0.05, v0)]
                p = (c[0] + c[1]) / 2 + e.n * ((depth + 0.3 - v0) if i == rows - 1 else pitch) / 2
                R.B.col.box(p[0], p[1], R.y - 0.1, R.y + y, hi - lo + 0.1, (depth + 0.3 - v0) if i == rows - 1 else pitch, e.yaw, TAG["carpet"])
        u = lo + 1.15
        while u < hi - 1.1:
            if all(abs(u - x) > 0.82 for x in aisles):
                R.put(chair, e.at(u, first + i * pitch + 0.1), e.yaw + math.pi, y=y, doors=y < 0.1)
            u += 0.6
    R.s.opts["tiers"] = (e, first, pitch, rise, rows)


def seminar(R):
    """One long table with chairs all round, screen on a short wall."""
    w = board_wall(R, min_w=1.5)
    if w is None:
        return study(R)
    e, a, b, depth = w
    if R.rnd.random() < 0.55:
        R.stand(e, "screen_tv", (a + b) / 2)
    else:
        front(R, e, a, b, screen=False, podium=False)
    span = [float((c - e.p) @ e.d) for c in shapely.get_coordinates(R.net)]
    wide = max(span) - min(span)
    mid = (max(span) + min(span)) / 2
    n = max(1, min(int((depth - 2.6) / 1.82), 5))
    double = wide > 5.4
    chair = R.rnd.choice(("chair_task", "chair_cafe_black", "chair_task_red" if R.s.type == "conference" else "chair_cafe"))
    v0 = max(1.5, (depth - n * 1.82) / 2 + 0.3)
    for i in range(n):
        for k in ((-0.46, 0.46) if double else (0,)):
            R.put("table_seminar", e.at(mid + k, v0 + 0.91 + i * 1.82), e.yaw + math.pi / 2)
    half = 0.92 if double else 0.45
    for i in range(n * 2):
        v = v0 + 0.455 + i * 0.91
        for sg in (-1, 1):
            R.put(chair, e.at(mid + sg * (half + 0.33), v), yaw_of(e.d * -sg) + R.rnd.uniform(-0.2, 0.2), pad=-0.03)
    for k in ((-0.45, 0.45) if double else (0,)):
        R.put(chair, e.at(mid + k, v0 + n * 1.82 + 0.33), e.yaw + math.pi + R.rnd.uniform(-0.2, 0.2), pad=-0.03)
    rest = [x for x in R.walls(1.2) if x is not e]
    R.on_wall("whiteboard_wall_notes", rest)
    R.on_wall("shelf_low", rest, n=R.rnd.randint(0, 2))
    R.on_wall("plant_pot", rest)
    posters(R, 1, rest)


conference = seminar


def complab(R):
    w = board_wall(R)
    if w is None:
        return classroom(R)
    e, a, b, depth = w
    m = front(R, e, a, b)
    U = [float((c - e.p) @ e.d) for c in shapely.get_coordinates(R.net)]
    lo, hi = min(U) + 0.9, max(U) - 0.9
    look = e.yaw + math.pi
    v = 2.9
    while v < depth - 1.3:
        n = int((hi - lo) / 1.42)
        for i in range(n):
            u = lo + (hi - lo - n * 1.42) / 2 + (i + 0.5) * 1.42
            if n > 5 and i == n // 2:
                continue
            if R.put("desk_computer", e.at(u, v), e.yaw):
                R.put(R.rnd.choice(("chair_task", "chair_task", "chair_task_orange")), e.at(u, v + 0.68), look + R.rnd.uniform(-0.4, 0.4), pad=-0.03)
        v += 2.1
    R.on_wall("printer", near=R.door_point())
    R.on_wall("trash_bin", near=R.door_point())
    posters(R, 1)


def lab(R):
    """Benches across the room, fume hoods and shelves along the walls."""
    small = R.s.opts.get("small") or R.area < 34
    outer = [e for e in R.walls(1.2) if e.kind == "outer"]
    inner = [e for e in R.walls(1.2) if e.kind == "wall"]
    if small:
        for e in sorted(inner, key=lambda e: -e.L)[:2]:
            for a, b in e.free(0, 1.9, 0.1):
                x = a + 0.5
                while x < b - 0.4:
                    nm = R.rnd.choice(("shelf_lab", "lab_equipment", "shelf_lab", "cabinet_file", "fridge"))
                    w = props.size(nm)[0]
                    R.stand(e, nm, x + w / 2 - 0.4)
                    x += w + R.rnd.choice((0.05, 0.05, 0.6))
        R.on_wall("workbench", outer or None, low=True)
        R.on_wall("sink_counter", inner, low=True)
        c = np.array(R.net.centroid.coords[0])
        if R.put("lab_bench", c, math.atan2(R.d[1], R.d[0]) + (math.pi / 2 if R.D > R.W else 0), pad=0.35):
            for s in (-0.8, 0.8):
                R.put("stool_lab", c + R.d * s * (1 if R.W >= R.D else 0) + R.n * s * (0 if R.W >= R.D else 1) + (R.n if R.W >= R.D else R.d) * 0.95, R.rnd.uniform(0, 6))
        return
    # fume hoods on the wall opposite the door
    for e in sorted(inner, key=lambda e: abs(float(e.n @ R.d)), reverse=True)[:1]:
        for a, b in e.free(0, 2.3, 0.4):
            R.line(e, "fume_hood", a, min(b, a + 6.5), 1.55)
    # benches: long side towards the windows, aisles of 1.5 m
    a = math.atan2(R.n[1], R.n[0])
    pu, pv = 3.05, 3.12
    nu = max(1, int((R.W - 1.9) / pu + 0.25))
    nv = max(1, int((R.D - 1.9) / pv))
    for i in range(nu):
        u = R.u0 + R.W / 2 + (i - (nu - 1) / 2) * pu + 0.25
        for j in range(nv):
            v = R.v0 + 1.35 + (R.D - 1.9 - nv * pv) / 2 + (j + 0.5) * pv
            p = R.uv(u, v)
            if R.put("lab_bench", p, a):
                for s in (-0.85, 0.0, 0.85):
                    for sg in (-1, 1):
                        if R.rnd.random() < 0.6:
                            q = p + R.n * (s + R.rnd.uniform(-0.15, 0.15)) + R.d * sg * (0.75 + R.rnd.uniform(0.18, 0.32))
                            R.put("stool_lab", q, R.rnd.uniform(0, 6.2))
    for e in outer:
        for x, y in e.free(0, 0.9, 0.2, low=True):
            if y - x > 1.7:
                n = 0
                for s in np.arange(x + 0.95, y - 0.85, 1.85):
                    if R.rnd.random() < 0.6:
                        R.stand(e, R.rnd.choice(("desk_office", "workbench", "desk_computer")), s) and R.put("chair_task", e.at(s, 1.12), e.yaw + math.pi, pad=-0.03)
                    n += 1
    R.on_wall("sink_counter", inner, low=True, near=R.door_point())
    R.on_wall("shelf_lab", inner, n=2)
    R.on_wall("lab_equipment", n=1 + int(R.area > 80))
    R.on_wall("fridge", inner)
    R.on_wall("whiteboard_wall_notes", inner)
    R.on_wall("extinguisher", inner, near=R.door_point())
    R.on_wall("trash_bin", inner, near=R.door_point())


def studio(R):
    """Art and design studio: work tables, plinths, racks."""
    w = board_wall(R)
    if w:
        front(R, *w[:3], podium=False)
    a = math.atan2(R.d[1], R.d[0])
    nu, nv = max(1, int((R.W - 1.2) / 3.3)), max(1, int((R.D - 1.2) / 2.6))
    for i in range(nu):
        for j in range(nv):
            p = R.uv(R.u0 + 0.6 + (R.W - 1.2) * (i + 0.5) / nu, R.v0 + 0.6 + (R.D - 1.2) * (j + 0.5) / nv)
            if R.put(R.rnd.choice(("workbench", "table_study", "table_seminar")), p, a, pad=0.05):
                for sg in (-1, 1):
                    for s in (-0.45, 0.45):
                        if R.rnd.random() < 0.7:
                            R.put("stool_lab", p + R.d * s + R.n * sg * 0.78, R.rnd.uniform(0, 6))
    R.on_wall("shelf_lab", n=2)
    R.on_wall("sculpture_plinth", n=2)
    R.on_wall("sink_counter", low=True)
    posters(R, 4)
    bins(R)


def makerspace(R):
    studio_like = [e for e in R.walls(1.2)]
    for k in range(max(2, int(R.area / 40))):
        R.on_wall("printer_3d", studio_like)
    R.on_wall("workbench", studio_like, n=max(2, int(R.area / 60)), low=True)
    R.on_wall("shelf_lab", n=max(2, int(R.area / 50)))
    R.on_wall("server_rack", n=1)
    a = math.atan2(R.d[1], R.d[0])
    nu, nv = max(1, int((R.W - 3) / 3.6)), max(1, int((R.D - 3) / 3.0))
    for i in range(nu):
        for j in range(nv):
            p = R.uv(R.u0 + 1.5 + (R.W - 3) * (i + 0.5) / nu, R.v0 + 1.5 + (R.D - 3) * (j + 0.5) / nv)
            if R.put(R.rnd.choice(("workbench", "table_study", "workbench")), p, a + (math.pi if j % 2 else 0), pad=0.1):
                for s in (-0.45, 0.45):
                    R.put("stool_lab", p + R.d * s + R.n * R.rnd.choice((-0.8, 0.8)), R.rnd.uniform(0, 6))
    R.on_wall("whiteboard_wall_notes", n=2)
    posters(R, 3)
    bins(R)


def music(R):
    if R.area > 14:
        R.on_wall("piano", far=R.door_point()) and None
    for i in range(int(R.area / 6)):
        p = R.uv(R.rnd.uniform(R.u0 + 0.6, R.u1 - 0.6), R.rnd.uniform(R.v0 + 0.6, R.v1 - 0.6))
        R.put("chair_cafe_black", p, R.rnd.uniform(0, 6.2))
    R.on_wall("shelf_low", n=1)
    posters(R, 2)


# ---------------------------------------------------------------- offices

def office(R):
    outer = [e for e in R.E if e.kind == "outer" and e.L > 1.0]
    door = R.door_point()
    rest = [e for e in R.walls(1.0) if e.kind == "wall"]
    e = max(outer, key=lambda e: e.L) if outer else (max(rest, key=lambda e: min(np.hypot(*(e.at(e.L / 2) - door)), 9)) if rest else None)
    if e is None:
        return
    style = R.rnd.randrange(3)
    s = e.L / 2 + R.rnd.uniform(-0.15, 0.15)
    ok = False
    chair = R.rnd.choice(("chair_task", "chair_task", "chair_task_red", "chair_task_orange"))
    if style == 0 and min(R.W, R.D) > 2.3:            # desk out in the room, person with the back to the window
        c = e.at(s, 1.55)
        if R.put("desk_office", c, e.yaw + math.pi):
            ok = True
            R.put(chair, c - e.n * 0.72, e.yaw + R.rnd.uniform(-0.4, 0.4), pad=-0.04)
            for k in (-0.4, 0.4):
                R.put("chair_cafe_black", c + e.n * 0.85 + e.d * k, e.yaw + math.pi + R.rnd.uniform(-0.3, 0.3), pad=-0.04)
    if not ok:
        for x in ([e] if style == 1 else []) + sorted(rest, key=lambda w: -w.L) + [e]:
            t = [(a, b) for a, b in x.free(0, 1.2, 0.05, low=True) if b - a > 1.62]
            if not t:
                continue
            a, b = max(t, key=lambda y: y[1] - y[0])
            q = float(np.clip((np.array(e.at(s, 1.0)) - x.p) @ x.d, a + 0.81, b - 0.81))
            if R.stand(x, "desk_office", q):
                R.put(chair, x.at(q, 1.15), x.yaw + math.pi + R.rnd.uniform(-0.6, 0.6), pad=-0.04)
                ok = True
                break
        R.on_wall("chair_cafe_black", n=R.rnd.randint(1, 2), near=door, low=True)
    R.on_wall("shelf_books", rest, n=1 + (R.area > 14))
    R.on_wall("cabinet_file", rest, n=R.rnd.randint(0, 2))
    if R.rnd.random() < 0.5:
        R.on_wall("plant_pot", low=True, far=door)
    posters(R, R.rnd.randint(0, 2), rest)
    if R.rnd.random() < 0.3:
        R.on_wall("whiteboard_wall", rest)


def openoffice(R):
    door = R.door_point()
    if R.area < 26:
        return reception(R)
    # reception desk near the entrance
    a = math.atan2(R.d[1], R.d[0])
    nu, nv = max(1, int((R.W - 1.0) / 2.9)), max(1, int((R.D - 1.0) / 3.3))
    for i in range(nu):
        for j in range(nv):
            p = R.uv(R.u0 + 0.5 + (R.W - 1.0) * (i + 0.5) / nu, R.v0 + 0.5 + (R.D - 1.0) * (j + 0.5) / nv)
            if np.hypot(*(p - door)) < 2.4:
                continue
            for sg in (-1, 1):
                q = p + R.n * sg * 0.41
                if R.put("desk_office", q, a + (0 if sg > 0 else math.pi) + math.pi):
                    R.put(R.rnd.choice(("chair_task", "chair_task", "chair_task_red")), q + R.n * sg * 0.72, a + (math.pi if sg < 0 else 0) + R.rnd.uniform(-0.5, 0.5), pad=-0.04)
    R.on_wall("sofa_" + R.rnd.choice(COLORS), near=door, low=True)
    R.on_wall("printer", near=door)
    R.on_wall("cabinet_file", n=2 + int(R.area / 25))
    R.on_wall("shelf_books", n=1 + int(R.area / 40))
    R.on_wall("plant_pot", n=2, low=True)
    R.on_wall("notice_board")
    posters(R, 2)
    bins(R)


def reception(R):
    door = R.door_point()
    c = np.array(R.net.centroid.coords[0])
    best = None
    for u in np.linspace(R.u0 + 1.2, R.u1 - 1.2, 6):
        p = R.uv(u, (R.v0 + R.v1) / 2)
        k = np.hypot(*(p - door))
        if k > 1.8 and (best is None or k < best[0]):
            best = (k, p)
    p = best[1] if best else c
    y = yaw_of(door - p)
    y = round((y - yaw_of(R.n)) / (math.pi / 2)) * math.pi / 2 + yaw_of(R.n)
    if R.put("desk_office", p, y + math.pi):
        R.put("chair_task", p - fwd(y) * 0.72, y, pad=-0.04)
    R.on_wall("sofa_" + R.rnd.choice(COLORS), near=door, low=True)
    R.on_wall("chair_cafe_black", n=2, near=door, low=True)
    R.on_wall("cabinet_file", n=2)
    R.on_wall("printer")
    R.on_wall("plant_pot", low=True)
    R.on_wall("notice_board")
    posters(R, 1)


def copy(R):
    R.on_wall("printer", n=2)
    R.on_wall("cabinet_file", n=2)
    R.on_wall("shelf_low", n=1)
    R.on_wall("recycling_bin", near=R.door_point())
    R.on_wall("notice_board")


# ---------------------------------------------------------------- service rooms

def restroom(R):
    """Stalls on one side, basins with mirrors on the other."""
    side = sorted(R.walls(1.5), key=lambda e: (e.windows > 0.3 * e.L, e.door, -e.L))
    door = R.door_point()
    st = None
    for e in side:
        fr = e.free(0, 1.9, 0.02)
        if not fr:
            continue
        a, b = max(fr, key=lambda x: x[1] - x[0])
        n = min(int((b - a) / 0.98), 6)
        if n >= 1 and sight(R, e.at((a + b) / 2, 0.05), e.n) > 2.4:
            far = (a - 0.0) if np.hypot(*(e.at(a) - door)) > np.hypot(*(e.at(b) - door)) else b - n * 0.98
            for i in range(n):
                q = far + 0.49 + i * 0.98
                if R.stand(e, "stall", q, 0.0):
                    R.occ.pop()
                    R.put("toilet", e.at(q, 0.42), e.yaw, check=False)
                    R.reserve(e.at(q, 0.76), 0.96, 1.5, e.yaw)
                    R.clear(e.at(q, 1.95), 0.9, 0.85, e.yaw)
            st = e
            break
    rest = [e for e in R.walls(1.4) if e is not st]
    for e in sorted(rest, key=lambda e: (st is not None and abs(float(e.n @ st.n) + 1) > 0.1, -e.L)):
        fr = [f for f in e.free(0, 1.9, 0.1) if f[1] - f[0] > 1.55]
        if fr:
            a, b = max(fr, key=lambda x: x[1] - x[0])
            n = min(int((b - a) / 1.52), 3)
            got = 0
            for i in range(n):
                q = (a + b) / 2 + (i - (n - 1) / 2) * 1.52
                if R.stand(e, "sink_counter", q):
                    R.stand(e, "mirror_wall", q, check=False)
                    got += 1
            if got:
                break
    R.on_wall("trash_bin", rest, near=door)


def storage(R):
    if R.area < 3.2 and R.s.opts.get("closet"):
        R.on_wall("shelf_lab")
        return
    for e in sorted(R.walls(1.05), key=lambda e: -e.L)[:3]:
        for a, b in e.free(0, 1.9, 0.05):
            if min(sight(R, e.at(a + (b - a) * t, 0.05), e.n) for t in (0.1, 0.5, 0.9)) > 1.45:             # room to pass in front of it
                R.line(e, "shelf_lab", a, b, 1.03, limit=R.rnd.randint(1, 5))
    cartons(R, 2 + int(R.area / 5))
    R.on_wall("trash_bin", near=R.door_point())
    if R.rnd.random() < 0.6:
        R.containers(1, 1)


def cartons(R, n):
    """Cardboard boxes along the walls, some stacked, where people can still pass in front of them."""
    E = [e for e in R.walls(0.9) if e.kind != "open"]
    for _ in range(n if E else 0):
        for _ in range(8):
            e = R.rnd.choice(E)
            w, d, h, a = R.rnd.uniform(.35, .6), R.rnd.uniform(.3, .45), R.rnd.uniform(.25, .42), e.yaw + R.rnd.uniform(-0.1, 0.1)
            s = R.rnd.uniform(0.35, max(e.L - 0.35, 0.4))
            p = e.at(s, d / 2 + 0.06)
            if min(sight(R, e.at(min(max(s + k, 0.05), e.L - 0.05), 0.05), e.n) for k in (-w / 2, 0, w / 2)) > d + 1.0 and R.free(obb(p[0], p[1], w / 2, d / 2, a, 0, h)):
                R.solid_box("cardboard", p, 0, h, w, d, a)
                if R.rnd.random() < 0.5:
                    R.solid_box("cardboard", p, h, h * 1.8, w * 0.8, d * 0.85, a + 0.2, mark=False)
                break


def mech(R):
    """Air handler, ducts, pipes."""
    c = np.array(R.net.centroid.coords[0])
    a = math.atan2(R.d[1], R.d[0]) + (math.pi / 2 if R.D > R.W else 0)
    L, W = max(R.W, R.D), min(R.W, R.D)
    top = R.h
    if W > 2.6 and R.area > 14:
        w, d = min(L * 0.45, 4.2), min(W * 0.36, 1.6)
        p = c
        if R.free(obb(p[0], p[1], w / 2 + 0.7, d / 2 + 0.6, a, 0, 1.8), doors=False):
            R.solid_box("metal_galvanized", p, 0.12, 1.75, w, d, a)
            R.solid_box("metal_grey", p, 0.0, 0.12, w * 0.96, d * 0.92, a, mark=False)
            f = right(a)
            for s in (-0.32, 0.32):
                q = p + f * w * s
                R.mesh.box("metal_galvanized", q[0], q[1], R.y + 1.75, R.y + top, 0.55, 0.45, a, "tb")
    e = max(R.walls(1.0), key=lambda e: e.L, default=None)
    if e is not None:
        for i, (h, r, m) in enumerate(((2.5, 0.06, "metal_red"), (2.72, 0.045, "metal_white"), (2.88, 0.045, "metal_galvanized"))):
            if h < top - 0.1:
                p, q = e.at(0.05, 0.14 + 0.1 * i), e.at(e.L - 0.05, 0.14 + 0.1 * i)
                R.mesh.tube(m, (p[0], R.y + h, p[1]), (q[0], R.y + h, q[1]), r, 6)
    R.on_wall("server_rack", n=1)
    R.on_wall("shelf_lab", n=1)
    R.on_wall("extinguisher", near=R.door_point())
    R.on_wall("workbench", n=1, low=True)
    cartons(R, 1)


def server(R):
    a = math.atan2(R.d[1], R.d[0])
    rows = max(1, int((R.D - 1.4) / 2.1))
    for j in range(rows):
        v = R.v0 + 0.7 + (R.D - 1.4) * (j + 0.5) / rows
        n = int((R.W - 2.0) / 0.62)
        for i in range(n):
            R.put("server_rack", R.uv(R.u0 + 1.0 + 0.31 + i * 0.62, v), a + (math.pi if j % 2 else 0))
    R.on_wall("desk_computer", low=True)


# ---------------------------------------------------------------- open areas and lounges

def lounge(R):
    door = R.door_point()
    vend = R.s.opts.get("vending", 1 if R.area > 24 else 0)
    if vend:
        for e, a, b in sorted(R.spots(2.1, 0, 1.85, 0.1), key=lambda x: x[0].windows)[:1]:
            n = 0
            for i in range(2 if R.area > 40 else 1):
                n += R.container(3, e, a + 0.55 + i * 1.0)
    kitchen = R.s.opts.get("kitchen")
    if kitchen:
        kitchenette(R)
    k = max(1, int(R.area / 22))
    outer = [e for e in R.walls(2.2) if e.kind == "outer"]
    got = 0
    for e in sorted(outer, key=lambda e: -e.L) + sorted([x for x in R.walls(2.2) if x.kind == "wall"], key=lambda e: -e.L):
        for a, b in e.free(0, 0.8, 0.2, low=True):
            s = a + 1.3
            while s < b - 1.0 and got < k:
                if sofa_group(R, e.at(s, 0.46), e.yaw):
                    got += 1
                    s += 3.6
                else:
                    s += 0.7
        if got >= k:
            break
    for _ in range(int(R.area / 26) + 1):
        for _ in range(8):
            p = R.uv(R.rnd.uniform(R.u0 + 1.1, R.u1 - 1.1), R.rnd.uniform(R.v0 + 1.1, R.v1 - 1.1))
            if round_table(R, p, R.rnd.choice(("table_round", "table_cafe", "table_cafe_wood")), R.rnd.choice(("chair_cafe", "chair_cafe_wood", "chair_cafe_white")), R.rnd.choice((3, 4))):
                break
    R.on_wall("screen_tv", [e for e in R.walls(1.6) if e.kind == "wall"])
    R.on_wall("plant_pot", n=2, low=True)
    R.on_wall("notice_board", [e for e in R.walls(1.6) if e.kind == "wall"])
    posters(R, 2)
    bins(R, door)


def look_of(R, of, n):
    """Choice that stays the same for a whole building or flat."""
    return zlib.crc32(f"{R.B.plan.id}/{of}".encode()) % n


def kitchenette(R, n=2, stove=True):
    """Kitchen line along a wall with room to stand in front of it, the fridge beside it. n = 1: the short one first. All kitchens of a house look alike."""
    c = "abc"[look_of(R, "kitchen", 3)]
    names = [x for x in ((f"kitchen_line_{c}", f"kitchen_small_{c}") if stove else (f"pantry_{c}",)) if props.exists(x)]
    walls, door = [e for e in R.walls(1.9) if e.kind == "wall"], R.door_point()
    fw = props.size("fridge")[0]
    for nm in names if n > 1 else names[::-1]:
        w = props.size(nm)[0]
        for more in (fw + 0.03, 0.0):
            cand = []
            for e, a, b in R.spots(w + more + 0.04, 0, 2.15, 0.03, walls):
                for s0, turn in ((a + 0.02, 0), (b - w - more - 0.02, 1)):               # in one of the corners; the fridge at the outer end
                    x = s0 + (more if turn == 0 else 0) + w / 2
                    if min(sight(R, e.at(x + k, 0.05), e.n) for k in (-w / 2 + 0.1, 0, w / 2 - 0.1)) < 1.62:
                        continue
                    cand.append((float(np.hypot(*(e.at(x) - door))) - 0.4 * (b - a) + 2.5 * (e.windows > 0), len(cand), e, x, s0 + (fw / 2 if turn == 0 else w + more - fw / 2)))
            for _, _, e, x, xf in sorted(cand, key=lambda t: t[:2]):
                if R.stand(e, nm, x):
                    if more:
                        R.stand(e, "fridge", xf)
                    else:
                        R.on_wall("fridge", walls, near=e.at(x))
                    R.reserve(e.at(x, 1.08), w, 0.84, e.yaw, 0.4)                        # low, so that it does not count as an obstacle
                    return True
    for e, a, b in sorted(R.spots(2.4, 0, 1.9, 0.08, walls), key=lambda x: -(x[2] - x[1])):
        if R.stand(e, "fridge", a + 0.42) and R.stand(e, "sink_counter", a + 1.6):
            return True
    return False


def curtains(R, kind=None):
    """Curtains on a rod at every group of windows. They end below the sill where furniture may stand under it."""
    nm = f"curtains_{kind or 'abcd'[look_of(R, R.s.num or R.fl.level, 4)]}"
    if not props.exists(nm):
        return
    for e in R.E:
        if e.kind != "outer":
            continue
        G = []
        for a, b, y0, y1 in sorted(h[:4] for h in e.holes if h[4] == "window"):
            if G and a - G[-1][1] < 0.4 and abs(y1 - G[-1][3]) < 0.3:
                G[-1] = [G[-1][0], max(b, G[-1][1]), min(y0, G[-1][2]), max(y1, G[-1][3])]
            else:
                G.append([a, b, y0, y1])
        for a, b, y0, y1 in G:
            a, b = max(a - 0.12, 0.05), min(b + 0.12, e.L - 0.05)
            lo, hi = 0.02 if y0 < 0.3 else y0 - 0.1, min(y1 + 0.1, R.h - 0.05)
            if b - a < 0.7 or hi - lo < 0.8:
                continue
            for k in (lo, max(lo, 0.95), max(lo, 1.35)):                                 # shorter where something stands below
                B = [obb(*e.at(t, 0.065), (b - a) * 0.105, 0.045, e.yaw, k, hi) for t in (a + (b - a) * 0.105, b - (b - a) * 0.105)]
                if hi - k > 0.6 and all(R.free(t, doors=False) for t in B):
                    p = e.at((a + b) / 2, 0.065)
                    R.B.prop(nm, p[0], p[1], e.yaw, R.y + k, R.key, sx=(b - a) / 1.04, sy=(hi - k) / 2.01)
                    for t in B:
                        R.take(t)
                    break


def rug(R, p, yaw, kind=None, sx=1.0, sz=1.0):
    """Lies flat; needs floor, but furniture may stand on it."""
    nm = f"rug_{kind or 'abc'[look_of(R, (R.s.num, R.fl.level), 3)]}"
    if props.exists(nm) and R.net.contains(orect(p[0], p[1], 2.3 * sx, 1.6 * sz, yaw)):
        R.B.prop(nm, p[0], p[1], yaw, R.y + 0.002, R.key, sx=sx, sz=sz)
        return True
    return False


def tv_corner(R):
    """Sofa and television facing each other, between them a rug and a low table, beside them an armchair and a lamp."""
    c, c2 = R.rnd.sample(COLORS, 2)
    con, low = R.rnd.choice(("console_tv_a", "console_tv_b")), R.rnd.choice(("table_low_a", "table_low_b"))
    if not props.exists(con):
        return False
    cand = []
    for e, a, b in R.spots(1.66, 0, 1.32, 0.04, [e for e in R.walls(1.7) if not e.windows]):
        for s in np.arange(a + 0.84, b - 0.82, 0.22):
            D = min(sight(R, e.at(s + k, 0.3), e.n) + 0.3 for k in (-0.95, 0, 0.95))
            if D < 2.55:
                continue
            x = D - 0.44 if D < 4.1 else 2.9                                             # against the wall opposite, or free in a deep room
            cand.append((abs(x - 2.8) + R.rnd.random() * 0.5, len(cand), e, s, x))
    for _, _, e, s, x in sorted(cand, key=lambda t: t[:2])[:40]:
        q, back = e.at(s, x), yaw_of(-e.n)
        if not R.free(R.box(f"sofa_{c}", q, back)) or not R.free(R.box(con, e.at(s, 0.23), e.yaw)) or not R.free(obb(*e.at(s, x / 2), 0.5, max(x / 2 - 0.7, 0.2), e.yaw, 0, 1.0)):
            continue
        R.stand(e, con, s)
        R.put(f"sofa_{c}", q, back)
        for k in (1.0, 0.8, 0.65):
            if rug(R, e.at(s, x / 2 + 0.1), e.yaw, None, k, min(k, (x - 0.9) / 1.6)):
                break
        if x > 2.35:
            R.put(low, e.at(s, x - 0.95 if x > 2.6 else x - 0.86), e.yaw)
        for sg in (1, -1):
            if R.put(f"armchair_{c2}", e.at(s + sg * 1.55, x - 0.95), yaw_of(-e.d * sg - e.n * 0.4)):
                break
        for sg in (-1, 1):
            if R.put("lamp_floor", e.at(s + sg * 1.2, x + 0.05), 0):
                break
        R.reserve(e.at(s, x / 2 + 0.05), 1.3, max(x - 1.3, 0.3), e.yaw, 0.4)
        return True
    return False


def study(R):
    a = math.atan2(R.d[1], R.d[0]) + (0 if R.W >= R.D else math.pi / 2)
    nu, nv = max(1, int((R.W - 0.6) / 2.9)), max(1, int((R.D - 0.6) / 2.6))
    for i in range(nu):
        for j in range(nv):
            p = R.uv(R.u0 + 0.3 + (R.W - 0.6) * (i + 0.5) / nu, R.v0 + 0.3 + (R.D - 0.6) * (j + 0.5) / nv)
            if R.put("table_study", p, a, pad=0.02):
                chairs_at(R, R.rnd.choice(("chair_cafe_wood", "chair_task")), p, a, 1.8, 1.0, "fb", 2)
    R.on_wall("whiteboard_wall_notes", n=1 + (R.area > 30))
    R.on_wall("screen_tv")
    R.on_wall("shelf_low", low=True)
    R.on_wall("plant_pot", low=True)
    posters(R, 1)


def stacks(R):
    """Aligned book ranges with aisles of 1.0 m, reading tables by the windows."""
    long_u = R.W >= R.D
    d, n = (R.n, R.d) if long_u else (R.d, R.n)          # ranges run along d, repeat along n
    c = shapely.get_coordinates(R.net)
    s, t = c @ d, c @ n
    s0, s1, t0, t1 = s.min(), s.max(), t.min(), t.max()
    yaw = yaw_of(n)
    pitch = 1.6
    m = int((t1 - t0 - 2.2) / pitch)
    k = int((s1 - s0 - 3.2) / 0.9)
    for i in range(m):
        tt = t0 + 1.1 + (t1 - t0 - 2.2 - m * pitch) / 2 + (i + 0.5) * pitch
        for j in range(k):
            if k > 11 and j == k // 2:                  # cross aisle
                continue
            R.put("shelf_books", d * (s0 + 1.6 + (s1 - s0 - 3.2 - k * 0.9) / 2 + (j + 0.5) * 0.9) + n * tt, yaw)
    for e in R.walls(3):
        if e.kind == "outer":
            for a, b in e.free(0, 0.8, 0.4, low=True):
                x = a + 1.2
                while x < b - 1.0:
                    if R.stand(e, "table_study", x, 0.15):
                        chairs_at(R, "chair_cafe_wood", e.at(x, 0.67), e.yaw, 1.8, 1.0, "f", 2)
                    x += 3.0


def gallery(R):
    n = int(R.area / 22)
    for _ in range(n):
        for _ in range(6):
            p = R.uv(R.rnd.uniform(R.u0 + 1.2, R.u1 - 1.2), R.rnd.uniform(R.v0 + 1.2, R.v1 - 1.2))
            if R.put("sculpture_plinth", p, R.rnd.uniform(0, 6), pad=0.6):
                break
    posters(R, 3 + int(R.area / 12))
    c = np.array(R.net.centroid.coords[0])
    R.put("sofa_black", c, math.atan2(R.d[1], R.d[0]), pad=0.4)


def shop(R):
    R.on_wall("shelf_low", n=2 + int(R.area / 20), low=True)
    R.on_wall("shelf_books", n=2 + int(R.area / 16))
    e = min(R.walls(1.5), key=lambda e: np.hypot(*(e.at(e.L / 2) - R.door_point())), default=None)
    p = R.door_point()
    c = np.array(R.net.centroid.coords[0])
    q = p + (c - p) * 0.45
    R.put("register", q, yaw_of(p - q))
    study_like = R.uv
    for _ in range(int(R.area / 18)):
        for _ in range(6):
            t = R.uv(R.rnd.uniform(R.u0 + 1, R.u1 - 1), R.rnd.uniform(R.v0 + 1, R.v1 - 1))
            if R.put("table_round", t, 0, pad=0.4):
                break
    posters(R, 3)


# ---------------------------------------------------------------- food

def dining(R, chairs=("chair_cafe", "chair_cafe_wood", "chair_cafe_black"), table=None):
    """Tables of different sizes in a loose grid."""
    pu, pv = 2.55, 2.35
    nu, nv = max(1, int((R.W - 0.6) / pu)), max(1, int((R.D - 0.6) / pv))
    ch = R.rnd.choice(chairs)
    a = math.atan2(R.d[1], R.d[0])
    for i in range(nu):
        zone = (i // 3) % 3
        for j in range(nv):
            p = R.uv(R.u0 + 0.3 + (R.W - 0.6) * (i + 0.5) / nu, R.v0 + 0.3 + (R.D - 0.6) * (j + 0.5) / nv)
            if R.rnd.random() < 0.06:
                continue
            if zone == 0:
                round_table(R, p, table or "table_round", ch, 5)
            elif zone == 1:
                if R.put("table_seminar", p, a, pad=0.05):
                    chairs_at(R, ch, p, a, 1.8, 0.9, "fb", 3 if R.rnd.random() < 0.5 else 2)
            else:
                round_table(R, p, "table_cafe_wood", ch, 4 if R.rnd.random() < 0.6 else 2)
    R.on_wall("plant_pot", n=2 + int(R.area / 80), low=True)
    R.on_wall("screen_tv", n=1 + int(R.area / 150))
    posters(R, 2)
    bins(R)


def servery(R):
    """Food counters along the walls and an island, cash desks at the way out."""
    door = R.door_point()
    for e in sorted(R.walls(3.0), key=lambda e: -e.L)[:3]:
        for a, b in e.free(0, 1.5, 0.3):
            n = min(int((b - a) / 1.84), 6)
            for i in range(n):
                R.stand(e, "counter_food", (a + b) / 2 + (i - (n - 1) / 2) * 1.84, 0.95)
    c = np.array(R.net.centroid.coords[0])
    a = math.atan2(R.d[1], R.d[0]) + (0 if R.W >= R.D else math.pi / 2)
    n = int((max(R.W, R.D) - 6) / 1.84)
    for i in range(max(0, min(n, 4))):
        for sg in (0, 1):
            R.put("counter_food", c + right(a) * (i - (min(n, 4) - 1) / 2) * 1.84 + fwd(a) * (0.44 if sg else -0.44), a + (0 if sg else math.pi))
    for k in range(2):
        R.put("register", door + (c - door) / max(np.hypot(*(c - door)), 1) * 2.2 + np.array([-(c - door)[1], (c - door)[0]]) / max(np.hypot(*(c - door)), 1) * (k * 2 - 1) * 1.1,
              yaw_of(door - c))
    R.on_wall("fridge", n=2)
    bins(R)


def cook_lines(R):
    """Rows of steel tables in a large kitchen: ranges under a hood, work tables with shelves, racks at the ends."""
    from interior_kit import turned
    B, m, y = R.B, R.mesh, R.y
    n = 0
    for v in np.arange(R.v0 + 3.0, R.v1 - 2.4, 3.1):
        hot = n % 2 == 0
        n += 1
        for u in np.arange(R.u0 + 3.6, R.u1 - 2.6, 5.4):
            p = R.uv(u, v)
            yaw = yaw_of(R.d) + math.pi / 2
            if not R.put_box(p, 4.0, 1.6 if hot else 0.9, yaw, 1.6 if not hot else 1.0):
                continue
            r, f = right(yaw), fwd(yaw)
            if hot:
                for s in (-1, 1):
                    q = p + f * s * 0.42
                    R.solid_box("metal_brushed", q, 0.08, 0.9, 3.9, 0.78, yaw, mark=False)
                    for i in range(4):
                        c = q + r * (i - 1.5) * 0.95
                        m.box("rubber_black", c[0], c[1], y + 0.9, y + 0.925, 0.8, 0.6, yaw, "b")
                        w = c + f * s * 0.393
                        m.box("metal_black", w[0], w[1], y + 0.3, y + 0.68, 0.7, 0.01, yaw, "")
                        if R.rnd.random() < 0.5:
                            turned(B, R.key, c + r * R.rnd.uniform(-0.15, 0.15), y + 0.925, [(0.15, 0), (0.16, 0.02), (0.16, 0.2), (0.15, 0.2), (0.145, 0.03), (0, 0.03)], "metal_brushed", 12)
                h0 = min(2.1, R.h - 0.7)
                m.box("metal_brushed", p[0], p[1], y + h0, y + min(h0 + 0.5, R.h - 0.01), 4.2, 1.9, yaw, "")
                m.box("metal_black", p[0], p[1], y + h0 - 0.006, y + h0, 4.0, 1.7, yaw, "t")
                B.light(p[0], y + h0 - 0.05, p[1], R.key, 3.0, 4.0, (1.0, 0.9, 0.76), (2.4, 0.2), yaw=yaw)
            else:
                m.box("metal_brushed", p[0], p[1], y + 0.86, y + 0.9, 3.9, 0.85, yaw)
                m.box("metal_brushed", p[0], p[1], y + 0.26, y + 0.29, 3.7, 0.72, yaw)
                m.box("metal_brushed", p[0], p[1], y + 1.42, y + 1.45, 3.9, 0.36, yaw)
                for a in (-1.85, 0.0, 1.85):
                    for b in (-0.36, 0.36):
                        c = p + r * a + f * b
                        m.box("metal_grey", c[0], c[1], y, y + 0.86, 0.045, 0.045, yaw, "tb")
                    c = p + r * a
                    m.box("metal_grey", c[0], c[1], y + 0.9, y + 1.42, 0.04, 0.04, yaw, "tb")
                B.col.box(p[0], p[1], y, y + 0.9, 3.9, 0.85, yaw, TAG["metal"])
                B.col.box(p[0], p[1], y + 0.9, y + 1.45, 3.9, 0.34, yaw, TAG["metal"])
                for i in range(7):
                    c = p + r * R.rnd.uniform(-1.7, 1.7) + f * R.rnd.uniform(-0.24, 0.24)
                    k = R.rnd.randrange(3)
                    if k:
                        m.box(("int_tile_cream", "plastic_red", "metal_brushed")[k], c[0], c[1], y + 0.9, y + 0.9 + 0.04 * k + 0.03, 0.42, 0.3, yaw + 0.1 * k, "b")
                    else:
                        turned(B, R.key, c, y + 0.9, [(0.08, 0), (0.17, 0.12), (0.165, 0.12), (0.07, 0.02), (0, 0.02)], "metal_brushed", 12)
                for i in range(5):
                    c = p + r * R.rnd.uniform(-1.7, 1.7)
                    m.box(("cardboard", "plastic_white", "int_wall_cream", "plastic_blue")[R.rnd.randrange(4)], c[0], c[1], y + 1.45, y + 1.45 + R.rnd.uniform(0.12, 0.3), 0.34, 0.26, yaw, "b")


def kitchen(R):
    if R.s.poly.area > 110:
        cook_lines(R)
    for e in sorted(R.walls(1.8), key=lambda e: -e.L)[:4]:
        for a, b in e.free(0, 1.9, 0.1):
            x = a
            while x < b - 0.8:
                nm = R.rnd.choice(("sink_counter", "counter_food", "shelf_lab_pans", "fridge", "workbench_prep_a"))
                if nm == "workbench_prep_a" and int(x * 7) % 2:
                    nm = "workbench_prep_b"
                w = props.size(nm)[0]
                if x + w < b:
                    R.stand(e, nm, x + w / 2)
                x += w + 0.06
    c = np.array(R.net.centroid.coords[0])
    a = math.atan2(R.d[1], R.d[0]) + (0 if R.W >= R.D else math.pi / 2)
    for i in (-1, 0, 1):
        R.put("workbench_prep_" + ("b" if i else "a"), c + right(a) * i * 1.85, a, pad=0.3 if i == 0 else 0.0)
    R.on_wall("trash_bin", n=2, near=R.door_point())


def cafe(R):
    walls = [e for e in R.walls(2.5) if e.kind == "wall"]
    e = max(walls, key=lambda e: e.L, default=None)
    if e is not None:
        for a, b in e.free(0, 1.5, 0.3)[:1]:
            n = min(int((b - a) / 1.84), 3)
            for i in range(n):
                R.stand(e, "counter_food", (a + b) / 2 + (i - (n - 1) / 2) * 1.84, 1.0)
            R.put("register", e.at((a + b) / 2 + n * 0.92 + 0.45, 1.4), e.yaw)
            R.stand(e, "fridge", a + 0.5)
    dining(R, ("chair_cafe_wood", "chair_cafe_white"))


# ---------------------------------------------------------------- sport

def gym(R):
    """Court with lines and hoops at both ends."""
    long_u = R.W >= R.D
    d, n = (R.d, R.n) if long_u else (R.n, R.d)
    L, W = max(R.W, R.D), min(R.W, R.D)
    c = R.uv((R.u0 + R.u1) / 2, (R.v0 + R.v1) / 2)
    court(R, c, d, n, min(L - 3.0, 28.6), min(W - 2.0, 15.2), run=(L - min(L - 3.0, 28.6)) / 2)
    e = [x for x in R.walls(6) if abs(float(x.n @ n)) > 0.9]
    for x in e[:1]:
        for a, b in x.free(0, 1.6, 1.0):
            R.line(x, "bleacher", a, b, 3.05, limit=4)
    R.on_wall("water_fountain", near=R.door_point())
    R.containers(2, 4, near=R.door_point())
    bins(R)


def court(R, c, d, n, L, W, hoops=True, color="road_marking_white", run=9.0):
    """Basketball lines L x W around c; d is the long direction, run = free floor behind the base lines. The foot of a hoop reaches 2 m back."""
    m, y = R.mesh, R.y + 0.004
    a = math.atan2(d[1], d[0])

    def strip(p, q, w=0.05):
        p, q = np.asarray(p, float), np.asarray(q, float)
        k = (q - p) / max(np.hypot(*(q - p)), 1e-9)
        s = np.array([-k[1], k[0]]) * w / 2
        g = Polygon([p - s - k * w / 2, q - s + k * w / 2, q + s + k * w / 2, p + s - k * w / 2])
        m.flat(color, g, y)

    def arc(o, r, a0, a1, k=14):
        t = np.linspace(a0, a1, k + 1)
        P = [o + d * math.cos(x) * r + n * math.sin(x) * r for x in t]
        for p, q in zip(P, P[1:]):
            strip(p, q)
    A = [c - d * L / 2 - n * W / 2, c + d * L / 2 - n * W / 2, c + d * L / 2 + n * W / 2, c - d * L / 2 + n * W / 2]
    for i in range(4):
        strip(A[i], A[(i + 1) % 4])
    strip(c - n * W / 2, c + n * W / 2)
    arc(c, 1.8, 0, 2 * math.pi, 20)
    for sg in (-1, 1):
        b = c + d * sg * L / 2
        for s in (-1, 1):
            strip(b + n * s * 1.83, b + n * s * 1.83 - d * sg * 5.8)
        strip(b - d * sg * 5.8 - n * 1.83, b - d * sg * 5.8 + n * 1.83)
        o = b - d * sg * 1.6
        r = min(6.6, W / 2 - 0.4)
        arc(o, r, (math.pi / 2 if sg > 0 else -math.pi / 2), (3 * math.pi / 2 if sg > 0 else math.pi / 2), 18)
        arc(b - d * sg * 5.8, 1.8, (math.pi / 2 if sg > 0 else -math.pi / 2), (3 * math.pi / 2 if sg > 0 else math.pi / 2), 10)
        if hoops and R.h > 4.1:                                              # under a low ceiling the board would stick in the floor above
            R.put("hoop_basketball", b + d * sg * min(0.75, run - 2.08), yaw_of(d * -sg), check=False)


def fitness(R):
    """Cardio machines facing the windows, weights at the back."""
    outer = sorted([e for e in R.walls(3) if e.kind == "outer"], key=lambda e: -e.L)
    inner = sorted([e for e in R.walls(2) if e.kind == "wall"], key=lambda e: -e.L)
    for e in outer[:2] or inner[:1]:
        for a, b in e.free(0, 1.5, 0.5, low=True):
            for row in range(1 + int(R.area > 160)):
                x = a + 0.6
                while x < b - 0.4:
                    nm = "treadmill" if (int(x / 5) + row) % 3 else "bike_exercise"
                    R.put(nm, e.at(x, 1.7 + row * 2.9), e.yaw + math.pi)
                    x += 1.12 if nm == "treadmill" else 0.95
    a = math.atan2(R.d[1], R.d[0])
    for e in inner[:2]:
        for x, y in e.free(0, 1.4, 0.3):
            R.line(e, "rack_weights", x, y, 1.95, limit=4)
            for s in np.arange(x + 1.2, y - 1.0, 2.4):
                R.put("bench_weights", e.at(s, 2.0), e.yaw)
    for e in inner[:1]:
        for x, y in e.free(1.0, 2.0, 0.3):
            R.line(e, "mirror_wall", x, y, 1.42, limit=8)
    R.on_wall("water_fountain")
    R.on_wall("screen_tv", n=2)
    bins(R)
    R.loot_extra = 1


def dance(R):
    e = max([x for x in R.walls(3)], key=lambda x: x.L - x.windows * 2, default=None)
    if e is not None:
        for a, b in e.free(1.0, 2.0, 0.3):
            R.line(e, "mirror_wall", a, b, 1.42)
        p, q = e.at(0.3, 0.32), e.at(e.L - 0.3, 0.32)
        if not e.door:
            R.mesh.tube("wood_oak", (p[0], R.y + 1.05, p[1]), (q[0], R.y + 1.05, q[1]), 0.025, 6)
    R.on_wall("bench_weights", n=1)
    R.on_wall("shelf_low", n=1, low=True)
    posters(R, 1)


def plank(R, c, a, longest, wide=0.36, walk=0.45):
    """Bench on feet along the direction a: as long as possible and as near to c as possible, with room to walk on all sides."""
    for L in np.arange(longest, 1.1, -0.2):
        for s in sorted(np.arange(0, (longest - L) / 2 + 0.01, 0.1), key=abs):
            for t in (s, -s):
                p = c + right(a) * t
                if R.free(obb(p[0], p[1], L / 2 + walk, wide / 2 + walk, a, 0, 0.6)):
                    R.solid_box("wood_oak", p, 0.4, 0.46, L, wide, a)
                    for k in (-0.4, 0, 0.4):
                        R.solid_box("metal_grey", p + right(a) * L * k, 0, 0.4, 0.08, 0.28, a, mark=False)
                    return True
    return False


def locker(R):
    """Rows of lockers with benches between them."""
    for e in sorted(R.walls(1.5), key=lambda e: -e.L)[:4]:
        for a, b in e.free(0, 1.85, 0.1):
            n = int((b - a) / 0.4)
            for i in range(min(n, 12)):
                R.container(2, e, a + 0.22 + i * 0.4) if i % 3 == 0 else R.stand(e, "locker_closed", a + 0.22 + i * 0.4)
    a = math.atan2(R.d[1], R.d[0]) + (0 if R.W >= R.D else math.pi / 2)
    L = max(R.W, R.D) - 2.6
    if L > 1.2 and min(R.W, R.D) > 2.6:
        plank(R, np.array(R.net.centroid.coords[0]), a, L)
    R.on_wall("sink_counter", low=True)
    R.on_wall("trash_bin", near=R.door_point())


# ---------------------------------------------------------------- living

def dorm(R):
    """Beds along the side walls, desks by the window, wardrobes near the door."""
    beds = R.s.opts.get("beds") or (2 if R.area > 14 else 1)
    door = R.door_point()
    outer = [e for e in R.E if e.kind == "outer" and e.L > 1.2]
    side = sorted([e for e in R.walls(2.0) if e.kind == "wall" and not (outer and abs(float(e.n @ outer[0].n)) > 0.7)], key=lambda e: -e.L) or R.walls(2.0)
    look = outer[0].n if outer else R.n
    colors = ("bed_dorm", "bed_dorm_navy", "bed_dorm_grey")
    n = 0
    for i in range(beds):
        e = side[i % len(side)]
        # beds lie along the wall, heads towards the window
        for s in ([x for x in np.arange(e.L - 1.15, 1.0, -0.3)] if (e.d @ look) < 0 else [x for x in np.arange(1.15, e.L - 1.0, 0.3)]):
            p = e.at(s, 0.55)
            yaw = yaw_of(-look) + math.pi
            if R.put(R.rnd.choice(colors), p, yaw):
                n += 1
                break
        else:
            R.on_wall(R.rnd.choice(colors), low=True)
    for i in range(max(n, 1)):
        if R.on_wall("desk_dorm", near=outer[0].at(outer[0].L / 2) if outer else None, low=True):
            b = R.occ[-1]
            p = np.array([b[0], b[1]])
            f = np.array([b[5], -b[4]])
            R.put(R.rnd.choice(("chair_cafe", "chair_task", "chair_cafe_wood")), p + f * 0.58, math.atan2(b[5], b[4]) + math.pi + R.rnd.uniform(-0.5, 0.5), pad=-0.04)
    R.on_wall("wardrobe", n=max(n, 1), near=door)
    if R.rnd.random() < 0.55:
        R.containers(1, 1)
    if R.rnd.random() < 0.4:
        R.on_wall("fridge", near=door)
    c = np.array(R.net.centroid.coords[0])
    if R.rnd.random() < 0.6:
        rug(R, c, yaw_of(look), None, 0.62, 0.8) or rug(R, c, yaw_of(look), None, 0.5, 0.6)
    curtains(R)
    posters(R, R.rnd.randint(1, 4))


def bedroom(R):
    door = R.door_point()
    bed = R.rnd.choice(("bed_dorm", "bed_dorm_navy", "bed_dorm_grey"))
    (R.rnd.random() < 0.5 and R.area > 11 and R.on_wall(bed, far=door, low=True)) or bed_along(R, bed) or R.on_wall(bed, far=door, low=True)
    if R.on_wall("desk_dorm", low=True):
        b = R.occ[-1]
        f = np.array([b[5], -b[4]])
        R.put("chair_cafe", np.array([b[0], b[1]]) + f * 0.55, math.atan2(b[5], b[4]) + math.pi + R.rnd.uniform(-0.4, 0.4), pad=-0.04)
    R.on_wall("wardrobe")
    if R.area > 11 and R.rnd.random() < 0.5:
        R.on_wall("shelf_low", low=True)
    if R.rnd.random() < 0.3:
        R.containers(1, 1)
    c = np.array(R.net.centroid.coords[0])
    if R.rnd.random() < 0.7:
        rug(R, c, yaw_of(R.n), None, 0.6, 0.7)
    curtains(R)
    posters(R, R.rnd.randint(1, 3))


def bed_along(R, name):
    """Bed lengthwise at a wall, in the corner that is farthest from the door."""
    w, l, _ = props.size(name)
    door, cand = R.door_point(), []
    for e, a, b in R.spots(l + 0.06, 0, 0.9, 0.02, low=True):
        for s in (a + l / 2 + 0.03, b - l / 2 - 0.03):
            cand.append((-float(np.hypot(*(e.at(s) - door))), len(cand), e, s))
    for _, _, e, s in sorted(cand, key=lambda t: t[:2]):
        yaw = yaw_of(e.d if s < e.L / 2 else -e.d)
        if R.put(name, e.at(s, w / 2 + 0.03), yaw):
            return True
    return False


def eat_at(R, chair, n=4):
    """A table with chairs wherever there is room for it, else a small one at a wall."""
    g = shrink(R.net, 0.7)
    if not g.is_empty:
        x0, z0, x1, z1 = g.bounds
        X, Z = np.meshgrid(np.arange(x0, x1 + 0.01, 0.3), np.arange(z0, z1 + 0.01, 0.3))
        P = np.stack([X.ravel(), Z.ravel()], 1)
        P = P[shapely.contains_xy(g, P[:, 0], P[:, 1])].tolist()
        R.rnd.shuffle(P)
        for tb in ("table_round", "table_cafe_wood") if R.area > 26 and R.rnd.random() < 0.6 else ("table_cafe_wood",):
            for p in P[:260]:
                if round_table(R, np.array(p), tb, chair, n):
                    return True
    if R.on_wall("table_cafe_wood", low=True):
        b = R.occ[-1]
        return bool(chairs_at(R, chair, np.array([b[0], b[1]]), math.atan2(b[5], b[4]), 0.8, 0.8, "lrf", 1, pull=0.0)) or True
    return False


def living(R):
    """Kitchen line, television corner, a table to eat at, a shelf; a studio has its bed and desk in the same room."""
    studio_flat = R.s.opts.get("studio")
    kitchenette(R, 1 if studio_flat or R.area < 24 else 2)
    outer = [e for e in R.walls(1.5) if e.kind == "outer"]
    near = outer[0].at(outer[0].L / 2) if outer else None
    if studio_flat:
        bed = R.rnd.choice(("bed_dorm_navy", "bed_dorm_grey"))
        bed_along(R, bed) or R.on_wall(bed, far=R.door_point(), low=True)
        R.on_wall("wardrobe", near=R.door_point())
        if R.on_wall("desk_dorm", near=near, low=True):
            b = R.occ[-1]
            f = np.array([b[5], -b[4]])
            R.put("chair_task", np.array([b[0], b[1]]) + f * 0.58, math.atan2(b[5], b[4]) + math.pi + R.rnd.uniform(-0.4, 0.4), pad=-0.04)
    if not tv_corner(R):
        c = R.rnd.choice(COLORS)
        if R.on_wall(f"sofa_{c}", near=near, low=True):
            b = R.occ[-1]
            f, a = np.array([b[5], -b[4]]), math.atan2(b[5], b[4])
            p = np.array([b[0], b[1]])
            rug(R, p + f * 1.0, a, None, 0.8, 0.8)
            R.put(R.rnd.choice(("table_low_a", "table_low_b")), p + f * 0.95, a)
        R.on_wall("screen_tv_off", [e for e in R.walls(1.6) if e.kind == "wall"])
    eat_at(R, R.rnd.choice(("chair_cafe_wood", "chair_cafe", "chair_cafe_white")), 4 if R.area > 32 else R.rnd.choice((2, 3)))
    R.on_wall("shelf_books" if R.rnd.random() < 0.6 else "shelf_low", low=False)
    if R.area > 34:
        R.on_wall("shelf_low", low=True)
    if R.rnd.random() < 0.6:
        R.on_wall("plant_pot", near=near, low=True)
    if R.rnd.random() < 0.35:
        R.containers(1, 1)
    curtains(R)
    posters(R, 2 + (R.area > 30))


def bath_row(R):
    """Bathroom between two rooms: shower, toilet and basins in a row at the wall that lies farthest from both doors."""
    e = max((x for x in R.walls(2.9) if not x.door), key=lambda x: float(np.hypot(*(x.at(x.L / 2) - R.door_point()))), default=None)
    if e is None:
        return False
    at = (lambda s: s) if R.rnd.random() < 0.5 else (lambda s: e.L - s)
    R.solid_box("plastic_white", e.at(at(0.47), 0.47), 0, 0.08, 0.9, 0.9, e.yaw)
    g, t = e.at(at(0.93), 0.46), e.at(at(0.47), 0.06)
    R.mesh.box("glass_frosted", g[0], g[1], R.y + 0.08, R.y + 1.95, 0.015, 0.9, e.yaw, "tbfk")
    R.B.col.box(g[0], g[1], R.y, R.y + 1.95, 0.03, 0.9, e.yaw, TAG["glass"])
    R.mesh.tube("chrome", (t[0], R.y + 1.0, t[1]), (t[0], R.y + 2.05, t[1]), 0.012, 4)
    R.stand(e, "toilet", at(1.2))
    if R.stand(e, "sink_counter", at(e.L - 0.77)):
        R.stand(e, "mirror_wall", at(e.L - 0.77), check=False)
    return True


def bath(R):
    e = max((x for x in R.walls(0.9) if not x.door), key=lambda x: x.L, default=None)
    if e is None or len(R.s.doors) > 1 and bath_row(R):
        return
    R.on_wall("toilet", far=R.door_point(), low=True, jitter=False)
    if not R.on_wall("sink_counter", low=True):
        R.on_wall("sink_counter", low=True, jitter=False)
    else:
        b = R.occ[-1]
        yaw = math.atan2(b[5], b[4])
        R.put("mirror_wall", np.array([b[0], b[1]]) - fwd(yaw) * 0.29, yaw, check=False)
    # shower tray with a glass screen
    for x in sorted(R.walls(0.95), key=lambda x: -np.hypot(*(x.at(x.L / 2) - R.door_point()))):
        for a, b in x.free(0, 1.9, 0.02):
            if b - a > 0.95:
                for q in (a + 0.47, b - 0.47):
                    if R.free(obb(*x.at(q, 0.47), 0.45, 0.45, x.yaw, 0, 1.9)):
                        p = x.at(q, 0.47)
                        R.solid_box("plastic_white", p, 0, 0.08, 0.9, 0.9, x.yaw)
                        g = x.at(q, 0.92)
                        R.mesh.box("glass_frosted", g[0], g[1], R.y + 0.08, R.y + 1.95, 0.9, 0.015, x.yaw, "tblr")
                        R.B.col.box(g[0], g[1], R.y, R.y + 1.95, 0.9, 0.03, x.yaw, TAG["glass"])
                        t = x.at(q, 0.06)
                        R.mesh.tube("chrome", (t[0], R.y + 1.0, t[1]), (t[0], R.y + 2.05, t[1]), 0.012, 4)
                        return


def laundry(R):
    for e in sorted(R.walls(1.5), key=lambda e: -e.L)[:2]:
        for a, b in e.free(0, 1.0, 0.15, low=True):
            R.line(e, "washer", a, b, 0.71, limit=8)
    c = np.array(R.net.centroid.coords[0])
    if min(R.W, R.D) > 3.4:
        R.put("table_seminar", c, math.atan2(R.d[1], R.d[0]) + (0 if R.W > R.D else math.pi / 2), pad=0.3)
    R.on_wall("chair_cafe", n=2, low=True)
    R.on_wall("notice_board")
    R.on_wall("trash_bin", near=R.door_point())
    R.containers(1, 1)


def mailroom(R):
    for e in sorted(R.walls(1.5), key=lambda e: -e.L)[:2]:
        for a, b in e.free(0, 1.9, 0.1):
            R.line(e, "shelf_lab", a, b, 1.03, limit=5)
    cartons(R, int(R.area / 3))
    R.on_wall("counter_food", low=True)
    R.containers(1, 2)
    R.containers(2, 3)


# ---------------------------------------------------------------- circulation

def corridor(R):
    """Notice boards and posters on the walls, bins, fountains and extinguishers at sensible distances."""
    since = dict(board=5.0, bins=9.0, ext=12.0, fountain=0.0)
    rest = [d[0] for d in R.doors if d[3].other is not None and d[3].other.type == "restroom"]
    for p in rest[:1]:
        R.on_wall("water_fountain", near=p, jitter=False)
    n = max(1, int(R.area / 55))
    R.on_wall("extinguisher", n=max(1, int(R.area / 90)))
    for i in range(max(1, int(R.area / 120))):
        w = R.walls(1.4)
        if w:
            e = R.rnd.choice(w)
            bins(R, e.at(e.L / 2))
    R.on_wall("notice_board", [e for e in R.walls(2.0) if e.kind == "wall"], n=n)
    posters(R, max(2, int(R.area / 22)), [e for e in R.walls(1.2) if e.kind == "wall"])
    width = 2 * R.net.area / max(R.net.length, 1)
    lk = R.s.opts.get("lockers", 0.5 if width > 1.95 and R.B.palette.get("lockers", True) else 0)
    if lk:
        # banks of lockers on one side where the corridor stays wide enough
        for e in sorted(R.walls(2.2), key=lambda e: -e.L)[:14]:
            if e.kind != "wall" or R.rnd.random() > lk:
                continue
            for a, b in e.free(0, 1.85, 0.3):
                if b - a < 1.8 or sight(R, e.at((a + b) / 2, 0.02), e.n) < 2.2:
                    continue
                m = min(int((b - a - 0.4) / 0.39), 9)
                for i in range(m):
                    s = (a + b) / 2 + (i - (m - 1) / 2) * 0.39
                    if i % 3 == 1:
                        R.container(2, e, s)
                    else:
                        R.stand(e, "locker_closed", s, 0.03)
                break


def husky(R, p, yaw, plinth=0.0, mat="int_marble_black"):
    """Our own statue of a sitting husky, on the floor or on a block of polished stone."""
    if not props.exists("statue_husky") or not R.put_box(p, *((1.5, 1.6) if plinth else (1.08, 1.3)), yaw, plinth + 1.7):
        return False
    m, y = R.mesh, R.y
    if plinth:
        m.box(mat, p[0], p[1], y, y + plinth, 1.3, 1.45, yaw, "b")
        m.box(mat, p[0], p[1], y, y + 0.08, 1.4, 1.55, yaw, "b")
        R.B.col.box(p[0], p[1], y, y + plinth, 1.3, 1.45, yaw, TAG["concrete"])
    R.B.prop("statue_husky", p[0], p[1], yaw, y + plinth, R.key)
    R.B.light(p[0] + fwd(yaw)[0] * 1.3, R.s.top - 0.12, p[1] + fwd(yaw)[1] * 1.3, R.key, 9.0, 5.0, WARM, (0.3, 0.3))
    return True


def lobby(R):
    door = R.door_point()
    for e in R.E:
        if e.kind == "open":
            R.clear(e.at(e.L / 2, 0.55), e.L, 1.1, e.yaw)
    for d in R.doors:
        if d[3].kind == "outer":
            R.clear(d[0] + d[1] * 1.4, d[2] + 0.5, 2.8, d[3].yaw)
    R.on_wall("kiosk_info", near=door)
    k = max(1, int(R.area / 34))
    got = 0
    for e in sorted(R.walls(2.2), key=lambda e: -e.L):
        for a, b in e.free(0, 0.8, 0.25, low=True):
            s = a + 1.2
            while s < b - 1.0 and got < k:
                if sofa_group(R, e.at(s, 0.46), e.yaw):
                    got += 1
                    s += 3.8
                else:
                    s += 0.8
    R.on_wall("plant_pot", n=2 + int(R.area / 60), low=True)
    R.on_wall("notice_board", [e for e in R.walls(2) if e.kind == "wall"])
    R.on_wall("screen_tv", [e for e in R.walls(1.6) if e.kind == "wall"])
    R.on_wall("banner", [e for e in R.walls(1.4) if e.kind == "wall"], n=1 + int(R.area / 70))
    R.on_wall("extinguisher", near=door)
    if R.area > 45:
        if not R.s.opts.get("statue"):
            c = np.array(R.net.centroid.coords[0])
            round_table(R, c, "table_round", "chair_cafe_black", 4)
        R.containers(3, 1)
    bins(R, door)


BY_TYPE = dict(classroom=classroom, lecture=lecture, seminar=seminar, conference=conference, complab=complab, lab=lab, studio=studio, makerspace=makerspace, music=music,
               office=office, openoffice=openoffice, reception=reception, copy=copy, restroom=restroom, storage=storage, mech=mech, server=server, lounge=lounge,
               study=study, stacks=stacks, gallery=gallery, shop=shop, dining=dining, servery=servery, kitchen=kitchen, cafe=cafe, gym=gym, fitness=fitness, dance=dance,
               locker=locker, dorm=dorm, bedroom=bedroom, living=living, bath=bath, laundry=laundry, mailroom=mailroom, corridor=corridor, vestibule=corridor, lobby=lobby,
               atrium=lobby, commons=lounge)

# kind of lamp, spacing, intensity, colour
WHITE, COOL, WARM = (1.0, 0.95, 0.88), (0.95, 0.98, 1.0), (1.0, 0.84, 0.64)
LIGHT = dict(office=("panel", 2.7, 4.6, WHITE), lab=("panel", 2.8, 5.4, COOL), lecture=("panel", 3.3, 4.2, WHITE), restroom=("panel", 2.6, 4.6, COOL), bath=("panel", 2.4, 3.6, WHITE),
             dorm=("globe", 3.4, 2.7, WARM), bedroom=("globe", 3.4, 2.6, WARM), living=("globe", 3.0, 2.7, WARM), lounge=("panel", 3.0, 4.2, WARM), lobby=("panel", 3.2, 5.0, WHITE),
             dining=("pendant", 3.0, 3.0, WARM), cafe=("pendant", 2.7, 2.8, WARM), gym=("strip", 4.2, 9.0, COOL), fitness=("strip", 3.2, 5.0, WHITE), storage=("panel", 3.6, 3.2, WHITE),
             mech=("strip", 3.6, 3.0, COOL), server=("strip", 3.0, 3.4, (0.8, 0.9, 1.0)), gallery=("panel", 3.0, 4.6, WHITE), stacks=("strip", 3.2, 4.6, WHITE))

LOOT = dict(corridor=0.55, vestibule=0.4, lobby=0.8, restroom=0.7, bath=0.6, office=1.0, storage=1.6, mech=1.4, server=1.6, lab=1.3, makerspace=1.6, lecture=0.6, gym=0.5, stair=0,
            lounge=1.2, dorm=1.1, bedroom=1.2, living=1.0, stacks=0.7, dining=0.7, kitchen=1.3, servery=0.9, conference=1.1, locker=0.6, laundry=1.2, mailroom=1.6)


def lamps(R):
    s = R.s
    if s.light is False:
        return
    if callable(s.light):
        return s.light(R)
    kind, step, k, col = LIGHT.get(s.type, ("panel", 2.9, 4.8, None))
    if isinstance(s.light, dict):
        kind, step, k, col = s.light.get("kind", kind), s.light.get("step", step), s.light.get("k", k), s.light.get("color", col)
    open_ceiling = s.ceil == "ceiling_exposed"
    if open_ceiling and kind == "panel":
        kind = "strip"
    if kind in ("pendant",) and R.h < 3.05:
        kind = "globe" if R.h > 2.6 else "panel"
    y = None
    if kind == "strip" and open_ceiling and R.h > 3.2:
        y = R.y + max(2.85, min(R.h - 0.35, 3.4)) if s.type != "gym" else s.top - 0.4
    if s.type in ("corridor", "vestibule"):
        return hall_lamps(R, kind, k, col, y)
    R.grid(kind, step, step + (0.2 if kind != "strip" else -0.5), k, y=y, color=col)


def hall_lamps(R, kind, k, col, y=None):
    """Lamps in a line along the corridor; whatever stays dark afterwards gets one more."""
    lay = getattr(R.fl, "layout", None)
    pts = []
    inner = shrink(R.net, 0.3)
    for a, b, h, *_ in (lay.segs if lay else ()):
        L = np.hypot(*(b - a))
        d = (b - a) / L
        n = max(1, round(L / 3.7))
        for i in range(n):
            p = a + d * L * (i + 0.5) / n
            if shapely.contains_xy(inner, *p) and all(np.hypot(*(p - q[0])) > 2.2 for q in pts):
                pts.append((p, d))
    rest = shrink(R.net, 0.45)
    cover = shapely.union_all([Point(p).buffer(3.1) for p, _ in pts]) if pts else Polygon()
    for _ in range(40):
        g = [p for p in polygons(shapely.difference(rest, cover)) if p.area > 0.8]
        if not g:
            break
        p = np.array(shapely.maximum_inscribed_circle(max(g, key=lambda p: p.area), tolerance=0.15).coords[0])
        pts.append((p, R.d))
        cover = shapely.union_all([cover, Point(p).buffer(3.1)])
    for p, d in pts:
        R.fixture(p, kind, yaw_of(d) + (math.pi / 2 if kind == "strip" else 0), k, col, y)


def ducts(R):
    """Air ducts and pipes under an open ceiling."""
    if R.s.ceil != "ceiling_exposed" or R.s.shaft or R.area < 30 or R.h < 3.0 or R.s.opts.get("no_ducts"):       # a hall of several storeys has its ceiling elsewhere
        return
    long_u = R.W >= R.D
    d, n = (R.d, R.n) if long_u else (R.n, R.d)
    c = R.uv((R.u0 + R.u1) / 2, (R.v0 + R.v1) / 2)
    L, W = max(R.W, R.D), min(R.W, R.D)
    top = R.s.top
    lit = [(np.array((i[1], i[3])) - c) @ n for i in R.B.inst if i and i[0] in ("light_globe", "light_pendant", "light_strip", "light_panel") and abs(i[2] - top) < 0.3
           and shapely.contains_xy(R.net, i[1], i[3])]

    def lane(off, w):
        """Free strip between the lamps, as near as possible to the wanted one."""
        for k in sorted(range(-18, 19), key=abs):
            o = W * off + 0.1 * k
            if abs(o) < W / 2 - w / 2 - 0.2 and all(abs(o - q) > w / 2 + 0.22 for q in lit):
                return o
    for off, w, h, m in ((0.24, 0.55, 0.36, "metal_galvanized"), (-0.3, 0.32, 0.26, "metal_galvanized")):
        o = lane(off, w)
        if o is None:
            continue
        p = c + n * o
        g = shapely.intersection(R.net, LineString([p - d * (L / 2 - 0.2), p + d * (L / 2 - 0.2)]))
        for s in getattr(g, "geoms", [g]):
            q = shapely.get_coordinates(s)
            if len(q) > 1 and np.hypot(*(q[-1] - q[0])) > 3:
                a, b = q[0], q[-1]
                R.mesh.beam(m, (a[0], top - h / 2 - 0.08, a[1]), (b[0], top - h / 2 - 0.08, b[1]), w, h, skip="")
    for off, r, m in ((0.05, 0.05, "metal_red"), (0.1, 0.035, "metal_white")):
        o = lane(off, 0.0)
        if o is None:
            continue
        p = c + n * o
        g = shapely.intersection(R.net, LineString([p - d * (L / 2 - 0.1), p + d * (L / 2 - 0.1)]))
        for s in getattr(g, "geoms", [g]):
            q = shapely.get_coordinates(s)
            if len(q) > 1 and np.hypot(*(q[-1] - q[0])) > 3:
                R.mesh.tube(m, (q[0][0], top - 0.16, q[0][1]), (q[-1][0], top - 0.16, q[-1][1]), r, 5)


def signs(R):
    """Exit signs over the doors to stairs and to the outside."""
    if R.s.type not in CIRCULATION and R.s.type not in ("gym", "dining", "lecture", "auditorium", "fitness", "makerspace", "lounge", "stacks"):
        return
    seen = []
    for p, n, w, e in R.doors:
        way = (e.kind == "outer") or (e.other is not None and e.other.type == "stair")
        if not way or any(np.hypot(*(p - q)) < 1.2 for q in seen):
            continue
        top = max((h[3] for h in e.holes if h[2] < 0.3 and h[4] in ("door", "open", "link", "window")), default=2.1)
        y = max(top + 0.09, 2.2)
        if y + 0.22 > R.h:
            continue
        seen.append(p)
        x, z, y = p[0] + n[0] * 0.03, p[1] + n[1] * 0.03, R.y + y - 2.34
        if not any(i and i[0] == "sign_exit_wall" and abs(i[1] - x) + abs(i[2] - y) + abs(i[3] - z) < 0.2 for i in R.B.inst):    # two areas can share a door
            R.B.prop("sign_exit_wall", x, z, e.yaw, y, R.key)


def storey(fl):
    """Furnishes a whole storey."""
    B, own = fl.b, {}
    for x in fl.sets:                                            # the space around its middle, or the one it covers most of when that is an opening
        p, use = x[0].representative_point(), [s for s in fl.spaces if not s.void and not s.solid]
        at = next((s for s in use if s.poly.covers(p)), None) or max(use, key=lambda s: s.poly.intersection(x[0]).area, default=None)
        own.setdefault(id(at), []).append(x)
    for s in fl.spaces:
        if s.solid or s.void or s.net is None or s.type in ("elevator", "stair"):
            continue
        R = Room(fl, s)
        s.room = R
        signs(R)
        sets = own.get(id(s), [])
        for g, fn, axis, kw in sets:
            r = R.sub(g, axis)
            if r is not None:
                fn(r, **kw)
        if sets and not callable(s.furnish):
            if s.opts.get("also"):
                BY_TYPE[s.type](R)
        elif callable(s.furnish):
            s.furnish(R)
        elif s.furnish:
            f = BY_TYPE.get(s.type)
            if f:
                f(R)
        if s.dim == 1.0 and s.type in ("storage", "mech", "classroom", "lecture", "lab", "office", "stacks") and R.rnd.random() < 0.09:
            s.dim = R.rnd.choice((0.0, 0.25, 0.4))
        R.settle()
        lamps(R)
        ducts(R)
        k = s.loot if s.loot is not None else LOOT.get(s.type, 1.0)
        n = R.area / 30 * k
        R.loot(int(n) + (R.rnd.random() < n % 1))
    B.inst = [i for i in B.inst if i]
    B.loot = [i for i in B.loot if i]
