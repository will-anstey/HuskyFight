"""Lays brick and tile textures unit by unit.

Faces are cut out of photo-scanned walls, normalised to their own mean, and laid again in the right bond at true size, so
that a texture has photographic detail, exact dimensions and a repeat far larger than the scan. Colours come from a
palette measured on campus photographs, not from the scan.
"""
import numpy as np

import sources
import texlib as T

COURSE = 0.067          # 57 mm brick and a 10 mm joint
JOINT = 0.010
TILE = 64 * COURSE      # 4.288 m: 64 courses, 20 stretchers, or 8 repeats of monk bond (536 mm)
SS = 2                  # supersampling while laying


# ---------------------------------------------------------------- cutting faces out of a scan

def _regions(mask):
    """Bounding boxes and areas of the connected regions of a boolean image (4-connected, no wrap)."""
    runs, parent, prev = [], [], []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for y in range(mask.shape[0]):
        d = np.flatnonzero(np.diff(np.concatenate(([0], mask[y].astype(np.int8), [0]))))
        cur = []
        k = 0
        for a, b in zip(d[0::2], d[1::2]):
            i = len(runs)
            runs.append((y, a, b))
            parent.append(i)
            while k < len(prev) and runs[prev[k]][2] <= a:
                k += 1
            j = k
            while j < len(prev) and runs[prev[j]][1] < b:
                ra, rb = find(prev[j]), find(i)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
                j += 1
            cur.append(i)
        prev = cur
    box = {}
    for i, (y, a, b) in enumerate(runs):
        r = find(i)
        q = box.setdefault(r, [a, y, b, y + 1, 0])
        q[0], q[1], q[2], q[3], q[4] = min(q[0], a), min(q[1], y), max(q[2], b), max(q[3], y + 1), q[4] + b - a
    return list(box.values())


def cut_faces(key, split, res="1K", margin=0.16):
    """split: channel value halfway between joint and brick, for red / (red + green + blue). Returns a list of faces, each
    with detail (colour divided by its mean), tilt, rough (difference to its mean), mask and tone."""
    color, normal, rough = (sources.load(key, k, res) for k in ("color", "normal", "rough"))
    red = color[..., 0] / (color.sum(-1) + 1e-4)
    soft = np.clip((red - split) / 0.10 + 0.5, 0, 1)
    solid = T.blur(soft, 1.0) > 0.5
    n = color.shape[0]
    boxes = [b for b in _regions(solid) if b[4] > 500 and b[0] > 3 and b[1] > 3 and b[2] < n - 3 and b[3] < n - 3]
    hh = np.median([b[3] - b[1] for b in boxes])
    boxes = [b for b in boxes if abs(b[3] - b[1] - hh) < 0.2 * hh and b[4] > 0.86 * (b[2] - b[0]) * (b[3] - b[1]) and (b[2] - b[0]) > 0.9 * hh]
    tilt, out = T.tilt_of_map(normal), []
    m = int(round(hh * margin))
    for x0, y0, x1, y1, _ in boxes:
        if x0 < m or y0 < m or x1 + m > n or y1 + m > n:
            continue
        s = np.s_[y0 - m:y1 + m, x0 - m:x1 + m]
        core = np.s_[y0 + 2:y1 - 2, x0 + 2:x1 - 2]
        c = color[core].reshape(-1, 3).mean(0)
        detail = color[s] / np.maximum(c, 1e-4)
        # Outside the brick the detail would be mortar. Replace it by the face, so that soft edges do not pick it up.
        w = np.clip(soft[s], 0, 1)[..., None]
        out.append(dict(detail=(detail * w + (1 - w)).astype(np.float32), tilt=tilt[s] - tilt[core].reshape(-1, 2).mean(0),
                        rough=rough[s] - rough[core].mean(), mask=soft[s], tone=c, size=(x1 - x0, y1 - y0), m=m))
    med = np.median([f["size"][0] for f in out if f["size"][0] > 2.2 * hh])
    keep = [f for f in out if 0.86 * med < f["size"][0] < 1.14 * med]
    if len(keep) < 12:
        raise SystemExit(f"{key}: only {len(keep)} usable faces")
    return keep


def _fit(f, w, h, mpx):
    """Resamples a face to w x h pixels plus a margin of mpx on every side."""
    sw, sh = f["size"]
    out = {}
    m = f["m"]
    for k in ("detail", "tilt", "rough", "mask"):
        a = f[k]
        r = T.resize(a, int(round(a.shape[1] * w / sw)), int(round(a.shape[0] * h / sh)))
        my, mx = int(round(m * h / sh)), int(round(m * w / sw))
        # centre on the brick, then cut or pad to the wanted margin
        r = np.pad(r, ((mpx, mpx), (mpx, mpx)) + ((0, 0),) * (r.ndim - 2), mode="edge")
        out[k] = r[my:my + h + 2 * mpx, mx:mx + w + 2 * mpx]
    return out


def _header(p, w, mpx):
    """Shortens a stretcher to a header: both ends are kept and the middle is blended."""
    W = p["mask"].shape[1]
    t = w + 2 * mpx
    x = np.arange(t)
    k = T.smooth(x, t * 0.4, t * 0.6)
    out = {}
    for n, a in p.items():
        kk = k.reshape((1, t) + (1,) * (a.ndim - 2))
        out[n] = (a[:, :t] * (1 - kk) + a[:, W - t:] * kk).astype(np.float32)
    return out


# ---------------------------------------------------------------- bonds: rows of (x, width) in metres for a tile

def running(tile=TILE, courses=64, per=20, lap=0.5, header_every=0):
    w = tile / per
    for c in range(courses):
        if header_every and c % header_every == header_every - 1:     # Flemish course: stretcher, header, stretcher, header
            u, x = tile / round(tile / (1.5 * w)), 0.25 * w
            for i in range(round(tile / u)):
                yield c, x + i * u, u * 2 / 3
                yield c, x + i * u + u * 2 / 3, u / 3
            continue
        for i in range(per):
            yield c, (i + (c % 2) * lap) * w, w


def monk(tile=TILE, courses=64, repeats=8):
    """Two stretchers and a header in every course; each header sits over the joint between two stretchers."""
    u = tile / repeats
    s, h = u * 0.4, u * 0.2
    for c in range(courses):
        o = (c % 2) * u / 2
        for i in range(repeats):
            for x, w in ((0, s), (s, s), (2 * s, h)):
                yield c, o + i * u + x, w


def stack(tile, courses, per):
    for c in range(courses):
        for i in range(per):
            yield c, i * tile / per, tile / per


# ---------------------------------------------------------------- laying

def _tones(r, slots, tile, course, palette, spread, calm):
    """A colour for every unit. Each takes the best of a few random draws: the one that keeps the average of its
    surroundings closest to that of the wall. Units still differ from their neighbours, but there are no blotches that
    would show the repeat from across the street."""
    wt = np.array([p[0] for p in palette], float)
    wt /= wt.sum()
    logl = (lambda c: float(np.log(max(np.dot(c, T.LUMA), 1e-4))))
    mean = sum(w * logl(p[1]) for w, p in zip(wt, palette))
    pos = np.array([((x + w / 2) % tile, (c + 0.5) * course) for c, x, w in slots])
    wide = np.array([w for _, _, w in slots])
    dev, done, out = np.zeros(len(slots)), np.zeros(len(slots)), [None] * len(slots)
    for i in r.permutation(len(slots)):
        d = np.abs(pos - pos[i])
        d = np.minimum(d, tile - d)
        k = np.exp(-(d ** 2).sum(1) / (2 * (4 * course) ** 2)) * wide * done
        best = None
        for _ in range(calm):
            _, base, sp = palette[r.choice(len(palette), p=wt)]
            tone = np.asarray(base) * np.exp(r.normal(0, sp) + r.normal(0, spread * 0.35, 3) * (1, 0.6, 1))
            e = logl(tone) - mean
            cost = abs((k @ dev + e * wide[i]) / (k.sum() + wide[i]))
            if best is None or cost < best[0]:
                best = cost, tone, e
        out[i], dev[i], done[i] = best[1], best[2], 1
    return out


def lay(name, n, tile, bond, course, joint, palette, faces=None, spread=0.05, detail=1.0, relief=1.0, rough=0.8, rough_var=0.05,
        rough_detail=1.0, recess=0.0025, wobble=0.0012, lean=0.006, mortar="#8C8579", mortar_rough=0.92, mortar_grain=0.12,
        edge=0.0015, off=0.0005, chroma=1.0, calm=3):
    """palette: [(weight, linear colour, spread of brightness)]. Returns albedo, tilt, rough, ao at n x n.
    lean: how far whole bricks tilt out of the wall, in radians. wobble: how far they sit out of line, in metres.
    chroma: how much of the scan's colour variation inside a brick is kept. calm: draws per brick, see _tones."""
    N, r = n * SS, T.rng(name)
    px = tile / N
    ch, bh = N * course / tile, int(round(N * (course - joint) / tile))
    mpx = max(2, int(round(joint * 0.45 / px)))
    col, tl = np.zeros((N, N, 3), np.float32), np.zeros((N, N, 2), np.float32)
    rg, msk, ht = (np.zeros((N, N), np.float32) for _ in range(3))
    cache, slots = {}, list(bond)
    tones = _tones(T.rng(name + "tones"), slots, tile, course, palette, spread, calm)
    if faces and chroma != 1:
        faces = [dict(f, detail=T.mix(T.luma(f["detail"])[..., None], f["detail"], chroma)) for f in faces]
    last = {}
    for (c, x, w), tone in zip(slots, tones):
        bw = int(round(N * (w - joint) / tile))
        key = r.integers(1 << 30)
        if faces:
            fi = int(key % len(faces))
            if last.get(c) == fi:
                fi = (fi + 1) % len(faces)
            last[c] = fi
            full = max(bw, int(round(bh * faces[fi]["size"][0] / faces[fi]["size"][1] * 0.98))) if bw < 2.4 * bh else bw
            if (fi, bw) not in cache:
                p = _fit(faces[fi], full, bh, mpx)
                cache[fi, bw] = _header(p, bw, mpx) if full > bw + 4 else (p if full == bw else _fit(faces[fi], bw, bh, mpx))
            p = cache[fi, bw]
        else:
            if (0, bw) not in cache:
                cache[0, bw] = _plain(bw, bh, mpx, edge / px)
            p = cache[0, bw]
        fx, fy = r.integers(2), r.integers(2)
        dt, ti, ro, ma = p["detail"], p["tilt"], p["rough"], p["mask"]
        if fx:
            dt, ti, ro, ma = dt[:, ::-1], ti[:, ::-1] * (-1, 1), ro[:, ::-1], ma[:, ::-1]
        if fy:
            dt, ti, ro, ma = dt[::-1], ti[::-1] * (1, -1), ro[::-1], ma[::-1]
        X = int(round(N * (x + joint / 2) / tile + r.normal(0, wobble / px * 0.5))) - mpx
        Y = int(round(c * ch + (ch - bh) / 2 + r.normal(0, wobble / px * 0.35))) - mpx
        ys, xs = np.arange(Y, Y + ma.shape[0]) % N, np.arange(X, X + ma.shape[1]) % N
        ix = np.ix_(ys, xs)
        a = ma[..., None]
        col[ix] = col[ix] * (1 - a) + np.maximum(dt, 0.02) ** detail * tone * a
        tl[ix] = tl[ix] * (1 - a) + (ti * relief + r.normal(0, lean, 2)) * a
        rg[ix] = rg[ix] * (1 - ma) + (rough + r.normal(0, rough_var) + ro * rough_detail) * ma
        ht[ix] = ht[ix] * (1 - ma) + r.normal(0, off) * ma
        msk[ix] = np.maximum(msk[ix], ma)
    down = (lambda a: a.reshape((n, SS, n, SS) + a.shape[2:]).mean((1, 3)))
    msk = down(msk)
    a = np.maximum(msk, 1e-3)
    col, tl, rg, ht = down(col), down(tl), down(rg), down(ht)
    grain, wide = T.noise(n, name + "grain", 60, None, 0.2), T.noise(n, name + "wide", 2, 40, 1.0)
    mcol = T.rgb(mortar) if isinstance(mortar, str) else np.asarray(mortar, np.float32)
    mcol = mcol * np.exp(grain * mortar_grain + wide * 0.10)[..., None]
    rest = 1 - msk
    albedo = col + mcol * rest[..., None]
    height = ht + (-recess + grain * recess * 0.10) * rest
    t = tl + T.tilt(T.blur(height, 0.6), tile / n)
    ao = T.occlusion(height, tile / n, 0.016, 1.6)
    return albedo.astype(np.float32), t, np.clip(rg + (mortar_rough + grain * 0.03) * rest, 0.04, 1), ao, msk


def _plain(w, h, m, e):
    """A flat face with an eased edge, for tiles and other smooth units. e: radius of the edge in pixels."""
    y, x = np.mgrid[0:h + 2 * m, 0:w + 2 * m].astype(np.float32) + 0.5
    dx, dy = np.minimum(x - m, w + m - x), np.minimum(y - m, h + m - y)
    d = np.where((dx < e) & (dy < e), e - np.hypot(np.maximum(e - dx, 0), np.maximum(e - dy, 0)), np.minimum(dx, dy))
    t = np.zeros(x.shape + (2,), np.float32)
    k = np.clip(1 - d / max(e * 1.6, 1), 0, 1) ** 2 * 0.55
    horizontal = dx < dy
    t[..., 0] = np.where(horizontal, np.where(x < w / 2 + m, -k, k), 0)
    t[..., 1] = np.where(horizontal, 0, np.where(y < h / 2 + m, k, -k))
    return dict(detail=np.ones(x.shape + (3,), np.float32), tilt=t, rough=np.zeros_like(x), mask=np.clip(d + 0.5, 0, 1))


# ---------------------------------------------------------------- paving and walls from whole photographed units

def cut_units(key, size, pitch, res="2K", window=0.3, level=-0.3, erode=0.004, keep=1.0):
    """Cuts every complete unit out of a scan together with half of the joints around it. size: metres that the scan covers.
    pitch: (length, width) of its units with joint, in metres. Units that stand upright in the scan are turned.
    A face is what stands above its surroundings: window sets their width in unit widths, level the limit in deviations of
    the height, erode how far faces are pulled apart where sand bridges a joint. keep: how much of the joint's width stays.
    Returns dicts with color, tilt, height (metres, 0 = face), rough, ao, mask, all with the long side along x."""
    L = {k: sources.load(key, k, res) for k in ("color", "normal", "rough", "height", "ao")}
    n = L["color"].shape[0]
    px = size / n
    tilt, raw = T.tilt_of_map(L.pop("normal")), L.pop("height")
    h = T.metres(raw, tilt, px)
    rel = T.blur(raw - T.blur(raw, window * pitch[1] / px), 1.0)
    rel = rel / rel.std()
    soft = np.clip((rel - level) / 0.5 + 0.7, 0, 1)
    solid = T.blur((rel > level).astype(np.float32), erode / px) > 0.72 + 35 * erode
    out, dims = [], []
    for x0, y0, x1, y1, area in _regions(solid):
        w, q = (x1 - x0) * px, (y1 - y0) * px
        up = q > w
        a, b = (q, w) if up else (w, q)
        if 0.80 * pitch[0] < a < 1.03 * pitch[0] and 0.74 * pitch[1] < b < 1.03 * pitch[1] and area > 0.80 * (x1 - x0) * (y1 - y0):
            dims.append((a, b))
            out.append((x0, y0, x1, y1, up))
    if len(out) < 10:
        raise SystemExit(f"{key}: only {len(out)} regions are usable units")
    gap = (np.array(pitch) - np.median(np.array(dims), 0)) * keep
    joint = L["color"][soft < 0.12].mean(0) if (soft < 0.12).any() else L["color"].reshape(-1, 3).mean(0)
    units, m = [], int(np.ceil(0.006 / px))
    for x0, y0, x1, y1, up in out:
        gx, gy = (gap[1], gap[0]) if up else (gap[0], gap[1])
        X0, X1, Y0, Y1 = int(round(x0 - gx / 2 / px)) - m, int(round(x1 + gx / 2 / px)) + m, int(round(y0 - gy / 2 / px)) - m, int(round(y1 + gy / 2 / px)) + m
        cut = (lambda v: T.window(v, Y0, X0, Y1 - Y0, X1 - X0))
        u = dict(color=cut(L["color"]), tilt=cut(tilt), height=cut(h), rough=cut(L["rough"]), ao=cut(L["ao"]), mask=cut(soft))
        if up:
            u = {k: np.rot90(v) for k, v in u.items()}
            u["tilt"] = np.stack([-u["tilt"][..., 1], u["tilt"][..., 0]], -1)
        face = u["mask"] > 0.9
        u["height"] = u["height"] - np.median(u["height"][face])
        u["tilt"] = u["tilt"] - u["tilt"][face].mean(0)
        H, W = u["mask"].shape
        across = T.blur(u["mask"].astype(np.float32), 0.002 / px)[int(H * 0.35):int(H * 0.65), int(W * 0.14):int(W * 0.86)].mean(0)
        if across.min() < 0.62:                                  # two halves with a joint between them
            continue
        u["mean"], u["joint"], u["margin"] = u["color"][face].mean(0), joint, m
        u["spot"] = float((T.blur(T.luma(u["color"]).astype(np.float32), 0.0015 / px) * face).max() / T.luma(u["mean"]))
        units.append(u)
    limit = np.quantile([u["spot"] for u in units], 0.94)        # paint dots and chips would be recognised at every repeat
    return [u for u in units if u["spot"] <= limit]


def herringbone(tile, width):
    """Units twice as long as wide at right angles: (x, y, turned) of each cell in metres. tile is a multiple of 4 widths."""
    k = int(round(tile / width))
    for j in range(k):
        for i in range(k):
            if (i - j) % 4 == 0:
                yield i * width, j * width, False
            elif (i - j) % 4 == 3:
                yield i * width, j * width, True


def rows(tile, length, width, lap=0.5):
    for c in range(int(round(tile / width))):
        for i in range(int(round(tile / length))):
            yield (i + (c % 2) * lap) * length, c * width, False


def coursed(bond, course):
    """A wall bond (rows of course, x, length) as places for pave."""
    return [(x, c * course, False, w) for c, x, w in bond]


def _short(v, w):
    """Cuts a unit to w pixels: both ends stay, the middle is blended."""
    W = v.shape[1]
    if W == w:
        return v
    k = T.smooth(np.arange(w), w * 0.4, w * 0.6).reshape((1, w) + (1,) * (v.ndim - 2))
    return (v[:, :w] * (1 - k) + v[:, W - w:] * k).astype(np.float32)


def pave(name, n, tile, places, cell, units, palette, joint, contrast=1.0, chroma=0.6, joint_contrast=0.9, uneven=0.0012, tip=0.010, relief=1.0, spread=0.05, rough=0.82, joint_rough=0.95, calm=3, sizes=None):
    """Lays whole units edge to edge. palette: [(weight, linear colour, spread)], joint: linear colour of the joints.
    places: (x, y, turned) or (x, y, turned, length) for a unit cut shorter than the cell, such as a header in a wall.
    uneven: how far units stand above each other, tip: how far they lean. Returns albedo, tilt, height, rough, ao, mask."""
    r, ppm = T.rng(name), n / tile
    places = [p if len(p) == 4 else (*p, cell[0]) for p in places]
    slots = [(y / cell[1], x, w) if not t else ((y + cell[0] / 2) / cell[1] - 0.5, x, cell[1]) for x, y, t, w in places]
    tones = _tones(T.rng(name + "tones"), slots, tile, cell[1], palette, spread, calm)
    acc = {k: np.zeros((n, n) + c, np.float32) for k, c in (("albedo", (3,)), ("tilt", (2,)), ("height", ()), ("rough", ()), ("ao", ()), ("mask", ()), ("lift", ()), ("w", ()))}
    e, recent, joint = 3, [], np.asarray(joint, np.float32)
    for (x, y, turned, long), tone in zip(places, tones):
        lw = (cell[1], cell[0]) if turned else (long, cell[1])
        x0, x1, y0, y1 = int(round(x * ppm)), int(round((x + lw[0]) * ppm)), int(round(y * ppm)), int(round((y + lw[1]) * ppm))
        i = int(r.integers(len(units)))
        while i in recent[-6:]:
            i = int(r.integers(len(units)))
        recent.append(i)
        u = units[i]
        flip, mirror = r.random() < 0.5, r.random() < 0.5
        W, H = x1 - x0 + 2 * e, y1 - y0 + 2 * e
        P = {}
        for k in ("color", "tilt", "height", "rough", "ao", "mask"):
            v = u[k]
            m = u["margin"]
            q = v[m:-m, m:-m]
            full = (x1 - x0) if turned or long > 0.8 * cell[0] else int(round(cell[0] * ppm))
            fy, fx = q.shape[0] / ((x1 - x0) if turned else (y1 - y0)), q.shape[1] / ((y1 - y0) if turned else full)
            my, mx = min(m, int(round(e * fy))), min(m, int(round(e * fx)))
            v = v[m - my:v.shape[0] - m + my, m - mx:v.shape[1] - m + mx]
            if turned:
                v = np.rot90(v)
                if k == "tilt":
                    v = np.stack([-v[..., 1], v[..., 0]], -1)
            if flip:
                v = v[::-1, ::-1] * (-1 if k == "tilt" else 1)
            if mirror:
                v = v[:, ::-1] * ((-1, 1) if k == "tilt" else 1)
            P[k] = _short(T.resize(np.ascontiguousarray(v), full + 2 * e, H), W)
        mk = np.clip(P["mask"], 0, 1)
        d = np.maximum(P["color"], 0.001) / u["mean"]
        l = T.luma(d)[..., None]
        face = np.clip(np.maximum(l, 0.02) ** contrast * (1 + (d / np.maximum(l, 0.02) - 1) * chroma), 0, 4) * tone
        jd = np.maximum(P["color"], 0.001) / u["joint"]
        jl = T.luma(jd)[..., None]
        jc = np.clip(np.maximum(jl, 0.02) ** joint_contrast * (1 + (jd / np.maximum(jl, 0.02) - 1) * 0.5), 0.1, 3.0) * joint
        tx, ty, z = r.normal(0, tip), r.normal(0, tip), r.normal(0, uneven)
        X, Y = (np.arange(W) - W / 2 + 0.5) / ppm, (np.arange(H) - H / 2 + 0.5) / ppm
        dx, dy = np.minimum(np.arange(W) + 0.5, W - np.arange(W) - 0.5), np.minimum(np.arange(H) + 0.5, H - np.arange(H) - 0.5)
        w = T.smooth(dx, 0, 2 * e)[None, :] * T.smooth(dy, 0, 2 * e)[:, None] + 1e-5
        ix = np.ix_(np.arange(y0 - e, y1 + e) % n, np.arange(x0 - e, x1 + e) % n)
        acc["w"][ix] += w
        for k, v in (("albedo", T.mix(jc, face, mk[..., None])), ("tilt", P["tilt"] * relief), ("height", P["height"] * relief), ("rough", T.mix(joint_rough, rough + (P["rough"] - P["rough"].mean()) * 0.8, mk)),
                     ("ao", P["ao"]), ("mask", mk), ("lift", z - tx * X[None, :] + ty * Y[:, None])):
            acc[k][ix] += v * (w[..., None] if v.ndim == 3 else w)
    w = acc.pop("w")
    out = {k: v / (w[..., None] if v.ndim == 3 else w) for k, v in acc.items()}
    lift = T.blur(out.pop("lift").astype(np.float32), 1.0)
    out["tilt"] = out["tilt"] + T.tilt(lift, 1 / ppm)
    out["height"] = out["height"] + lift
    return out
