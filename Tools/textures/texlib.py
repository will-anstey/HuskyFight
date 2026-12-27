"""Image maths for the texture generators.

Conventions: images are float32 [H,W] or [H,W,C], colour in linear light, everything wraps at the edges. Row 0 is the top
of the image (v = 0). Relief is height in metres. Surface tilt is an array [H,W,2] with the slope of the normal,
(nx/nz, ny/nz), +x to the right and +y up the image, so tilts from several sources simply add.
"""
import os
import sys
import zlib

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import astc  # noqa: E402
import hfa  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "Assets", "textures")
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
BLOCK = {"astc4x4": 4, "astc6x6": 6, "astc8x8": 8}


# ---------------------------------------------------------------- colour

def to_srgb(l):
    l = np.clip(l, 0, 1)
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * np.power(np.maximum(l, 1e-9), 1 / 2.4) - 0.055)


def to_linear(s):
    s = np.asarray(s, np.float32)
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4).astype(np.float32)


def rgb(h):
    """"#RRGGBB" in sRGB to linear light."""
    return to_linear(np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32))


def hexs(l):
    return "#" + "".join("%02X" % int(round(float(x) * 255)) for x in to_srgb(np.asarray(l)))


def luma(c):
    return c @ LUMA


def mix(a, b, t):
    if np.ndim(t) == 2 and (np.ndim(a) == 3 or np.ndim(b) == 3 or np.shape(a) == (3,) or np.shape(b) == (3,)):
        t = t[..., None]
    return a + (b - a) * t


def smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- random and noise

def rng(name):
    return np.random.default_rng(zlib.crc32(str(name).encode()))


def _freq(n, m=None):
    m = m or n
    return np.fft.rfftfreq(m)[None, :] * m, np.fft.fftfreq(n)[:, None] * n


def noise(n, seed, lo=1, hi=None, beta=1.0, stretch=(1, 1)):
    """Seamless noise with zero mean and unit deviation. lo and hi are cycles per tile, beta the spectral slope.
    stretch > 1 makes features longer along that axis (x, y)."""
    r = rng(seed)
    fx, fy = _freq(n)
    f = np.hypot(fx * stretch[0], fy * stretch[1])
    hi = hi or n / 2
    amp = np.where(f > 0, 1 / np.maximum(f, 1e-6) ** beta, 0) * (1 / (1 + (lo / np.maximum(f, 1e-6)) ** 8)) * (1 / (1 + (f / hi) ** 8))
    a = np.fft.irfft2(np.fft.rfft2(r.standard_normal((n, n))) * amp, s=(n, n))
    return ((a - a.mean()) / (a.std() + 1e-12)).astype(np.float32)


def grain(n, seed, px=0.6):
    """Seamless grain with independent grains about px pixels wide, zero mean and unit deviation: sand, dust, granules."""
    a = blur(rng(seed).standard_normal((n, n)).astype(np.float32), px)
    return (a - a.mean()) / a.std()


def blur(img, sigma, sigma_y=None):
    """Gaussian blur in pixels, wrapping."""
    if img.ndim == 3:
        return np.stack([blur(img[..., k], sigma, sigma_y) for k in range(img.shape[-1])], -1)
    h, w = img.shape
    sy = sigma if sigma_y is None else sigma_y
    fx, fy = np.fft.rfftfreq(w)[None, :], np.fft.fftfreq(h)[:, None]
    g = np.exp(-2 * np.pi ** 2 * (fx ** 2 * sigma ** 2 + fy ** 2 * sy ** 2))
    return np.fft.irfft2(np.fft.rfft2(img) * g, s=(h, w)).astype(np.float32)


def cells(n, count, seed, jitter=1.0, warp=0.0):
    """Seamless Voronoi cells. count is cells along one side. Returns distances to the nearest and second nearest point
    in cell widths, and an id per cell. warp bends the borders, in cell widths."""
    p = _points(count, seed, jitter)
    X, Y = _grid(n, count, seed, warp)
    ix, iy = np.floor(X).astype(np.int32), np.floor(Y).astype(np.int32)
    f1, f2, cid = np.full((n, n), 9, np.float32), np.full((n, n), 9, np.float32), np.zeros((n, n), np.int32)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            cx, cy = ix + dx, iy + dy
            mx, my = cx % count, cy % count
            q = p[my, mx]
            d = np.hypot(q[..., 0] + (cx - mx) - X, q[..., 1] + (cy - my) - Y)
            near = d < f1
            f2 = np.where(near, f1, np.minimum(f2, d))
            cid = np.where(near, my * count + mx, cid)
            f1 = np.where(near, d, f1)
    return f1, f2, cid


def _points(count, seed, jitter=1.0):
    g = np.stack(np.meshgrid(np.arange(count), np.arange(count), indexing="xy"), -1)
    return (g + 0.5 + (rng(seed).random((count, count, 2)) - 0.5) * jitter).astype(np.float32)


def _grid(n, count, seed, warp):
    g = (np.arange(n, dtype=np.float32) + 0.5) * count / n
    X, Y = np.meshgrid(g, g)
    if warp:
        X = X + noise(n, f"{seed}wx", count, count * 12, 1.0) * warp
        Y = Y + noise(n, f"{seed}wy", count, count * 12, 1.0) * warp
    return X, Y


def scatter(layers, n, seed, count=5, blend=0.35, turn=True, even_blend=True, warp=0.12):
    """Fills an n x n tile from small seamless layers without showing their own repeat: soft cells each take a shifted, and
    if turn is set also turned or mirrored, piece of the scan. layers: {name: array}, all of one size S at the scale of the
    result. A layer called "tilt" is turned like the slope field it is. even_blend keeps the contrast in the blends, for
    fine grain; switch it off and make blend small for stones and chips."""
    S = next(iter(layers.values())).shape[0]
    f1, _, _ = cells(n, count, seed, 0.9, warp)
    X, Y = _grid(n, count, seed, warp)
    pts, r = _points(count, seed, 0.9), rng(f"{seed}turns")
    mean = {k: v.reshape(-1, *v.shape[2:]).mean(0) for k, v in layers.items()}
    acc = {k: np.zeros((n, n) + v.shape[2:], np.float32) for k, v in layers.items()}
    W, W2 = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    reach = int(np.ceil(1.7 * n / count))
    for j in range(count):
        for i in range(count):
            px, py = pts[j, i]
            cx, cy = int(px * n / count), int(py * n / count)
            ys, xs = np.arange(cy - reach, cy + reach + 1), np.arange(cx - reach, cx + reach + 1)
            if len(ys) > n:
                ys, xs = np.arange(cy - n // 2, cy - n // 2 + n), np.arange(cx - n // 2, cx - n // 2 + n)
            ix = np.ix_(ys % n, xs % n)
            dx, dy = X[ix] - px, Y[ix] - py
            dx, dy = dx - np.round(dx / count) * count, dy - np.round(dy / count) * count
            w = np.clip(1 - (np.hypot(dx, dy) - f1[ix]) / blend, 0, 1)
            w = w * w * (3 - 2 * w)
            a, b = np.nonzero(w > 0)
            w = w[a, b]
            ty, tx = ys[a] % n, xs[b] % n
            oy, ox = ys[a] - cy, xs[b] - cx
            m = np.array(((1, 0), (0, 1)))
            if turn:
                q = r.integers(8)
                m = np.linalg.matrix_power(np.array(((0, -1), (1, 0))), int(q % 4)) @ np.array(((1 if q < 4 else -1, 0), (0, 1)))
            sx = (m[0, 0] * ox + m[0, 1] * oy + r.integers(S)) % S
            sy = (m[1, 0] * ox + m[1, 1] * oy + r.integers(S)) % S
            W[ty, tx] += w
            W2[ty, tx] += w * w
            for k, v in layers.items():
                s = v[sy, sx] - mean[k]
                if k == "tilt":          # gradient in image axes is (-tx, ty) and turns with the transpose
                    gx, gy = -s[:, 0], s[:, 1]
                    s = np.stack([-(m[0, 0] * gx + m[1, 0] * gy), m[0, 1] * gx + m[1, 1] * gy], -1)
                acc[k][ty, tx] += (s * w[:, None] if s.ndim == 2 else s * w)
    d = np.sqrt(W2) if even_blend else W
    return {k: (v / (d[..., None] if v.ndim == 3 else d) + (0 if k == "tilt" else mean[k])).astype(np.float32) for k, v in acc.items()}


# ---------------------------------------------------------------- geometry of images

def resize(img, w, h):
    f = Image.Resampling.BOX if w <= img.shape[1] and h <= img.shape[0] and img.shape[1] % w == 0 and img.shape[0] % h == 0 else Image.Resampling.LANCZOS
    if img.ndim == 3:
        return np.stack([resize(img[..., k], w, h) for k in range(img.shape[-1])], -1)
    return np.asarray(Image.fromarray(np.ascontiguousarray(img, np.float32), "F").resize((w, h), f), np.float32)


def resize_wrap(img, n, m=None):
    """Resamples a seamless image to n x n (or m high) without a seam."""
    h, w = img.shape[:2]
    m = m or n
    if (h, w) == (m, n):
        return img
    if img.ndim == 3:
        return np.stack([resize_wrap(img[..., k], n, m) for k in range(img.shape[-1])], -1)
    py, px = 4 * -(-h // m) + 4, 4 * -(-w // n) + 4
    big = np.pad(img, ((py, py), (px, px)), mode="wrap")
    im = Image.fromarray(np.ascontiguousarray(big, np.float32), "F")
    return np.asarray(im.resize((n, m), Image.Resampling.LANCZOS, box=(px, py, px + w, py + h)), np.float32)


def window(img, y, x, h, w):
    """Any window of a seamless image, integer offsets."""
    return img[np.arange(y, y + h)[:, None] % img.shape[0], np.arange(x, x + w)[None, :] % img.shape[1]]


def sample(img, u, v):
    """Bilinear lookup of a seamless image at pixel coordinates."""
    h, w = img.shape[:2]
    x0, y0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    fx, fy = (u - x0).astype(np.float32), (v - y0).astype(np.float32)
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    a, b = img[y0 % h, x0 % w], img[y0 % h, (x0 + 1) % w]
    c, d = img[(y0 + 1) % h, x0 % w], img[(y0 + 1) % h, (x0 + 1) % w]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


# ---------------------------------------------------------------- tone

def even(img, sigma, amount=1.0):
    """Removes large blotches: divides out the blurred luminance, so that a tile does not show itself from a distance."""
    l = luma(img) if img.ndim == 3 else img
    k = (l.mean() / np.maximum(blur(l, sigma), 1e-4)) ** amount
    return img * (k[..., None] if img.ndim == 3 else k)


def retone(img, target, contrast=1.0, chroma=1.0):
    """Gives a colour image a new linear mean. contrast works on the ratio to the mean, chroma on the hue variation."""
    m = np.maximum(img.reshape(-1, 3).mean(0), 1e-5)
    d = np.maximum(img / m, 1e-3)
    l = luma(d)[..., None]
    d = np.maximum(l, 1e-3) ** contrast * (1 + (d / np.maximum(l, 1e-3) - 1) * chroma)
    d = d / d.reshape(-1, 3).mean(0)
    return (d * np.asarray(target, np.float32)).astype(np.float32)


# ---------------------------------------------------------------- scans

def scan(key, size, n, tile, res="1K", seed=None, count=None, blend=0.35, turn=True, even_blend=True, flatten=0.0, side=False, warp=0.12, want=("color", "tilt", "rough", "ao")):
    """A photo-scanned set that covers `size` metres, laid over a tile of `tile` metres and n pixels. When the scan is
    smaller than the tile it is scattered; when both match it is only resampled. flatten divides out blotches wider than
    that many metres. side turns the scan by 90 degrees, for grain that should run the other way."""
    import sources
    L = {}
    for k in want:
        a = sources.load(key, {"tilt": "normal"}.get(k, k), res)
        if a is None:
            continue
        a = tilt_of_map(a) if k == "tilt" else a
        if a.shape[1] == 2 * a.shape[0]:
            a = np.concatenate([a, a], 0)
        if side:
            a = np.rot90(a)
            if k == "tilt":
                a = np.stack([-a[..., 1], a[..., 0]], -1)
        L[k] = a
    if "height" in L and "tilt" in L:
        L["height"] = metres(L["height"], L["tilt"], size / L["height"].shape[1])
    if flatten:
        L["color"] = even(L["color"], flatten / size * L["color"].shape[0])
    S = int(round(n * size / tile))
    if abs(S - n) <= n * 0.02 and count is None:
        L = {k: resize_wrap(np.ascontiguousarray(a), n) for k, a in L.items()}
    else:
        L = {k: resize_wrap(np.ascontiguousarray(a), S) for k, a in L.items()}
        L = scatter(L, n, seed or key, count or max(3, int(round(tile / size * 2.2))), blend, turn, even_blend, warp)
    L["color"] = np.maximum(L["color"], 0.002)
    if "tilt" in L:
        L["tilt"] = L["tilt"] - L["tilt"].reshape(-1, 2).mean(0)
    for k in ("rough", "ao"):
        if k in L:
            L[k] = np.clip(L[k], 0, 1)
    return L


def metres(height, tilt_, px):
    """Turns the grey values of a height map into metres: the scale at which its slopes match those of the normal map."""
    g = tilt(blur(height, 1.0), px)
    t = np.stack([blur(tilt_[..., k], 1.0) for k in (0, 1)], -1)
    t = t - t.reshape(-1, 2).mean(0)
    ok = (np.abs(t).max(-1) < 1.2)[..., None]
    k = float((g * t * ok).sum() / ((g * g * ok).sum() + 1e-12))
    return (height - height.mean()) * k


def around(a, mean, gain=1.0):
    """Shifts a map to a new mean and scales its contrast."""
    return np.clip(mean + (a - a.mean()) * gain, 0.02, 1)


# ---------------------------------------------------------------- relief

def tilt(height, px):
    """Slope of the normal for a height field in metres with px metres per pixel."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * px)
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / (2 * px)
    return np.stack([-dx, dy], -1).astype(np.float32)


def tilt_of_map(n):
    """Slope from a stored OpenGL normal map in 0...1."""
    v = n * 2 - 1
    return (v[..., :2] / np.maximum(v[..., 2:3], 0.2)).astype(np.float32)


def occlusion(height, px, radius, strength=1.0):
    """Cheap ambient occlusion: how far a point lies below its surroundings at a few scales."""
    o = np.zeros_like(height)
    for r in (radius, radius / 2, radius / 4):
        o += np.maximum(blur(height, r / px) - height, 0) / r
    return np.clip(1 - o * strength, 0.15, 1)


# ---------------------------------------------------------------- output

def _half(a):
    """One mip step: a four-tap half-band filter that wraps, a little crisper than a box."""
    for ax in (0, 1):
        n = a.shape[ax]
        if n == 1:
            continue
        b = np.moveaxis(a, ax, 0)
        m = n // 2 * 2
        b = b[:m]
        if m == 2:
            b = b.mean(0, keepdims=True)
        else:
            b = (np.roll(b, 1, 0)[0::2] * -0.09 + b[0::2] * 0.59 + b[1::2] * 0.59 + np.roll(b, -1, 0)[1::2] * -0.09)
        a = np.moveaxis(b, 0, ax)
    return a


def _box(a):
    for ax in (0, 1):
        if a.shape[ax] > 1:
            b = np.moveaxis(a, ax, 0)
            a = np.moveaxis((b[0:-1:2] + b[1::2]) * 0.5, 0, ax)
    return a


def chain(a, step=_half):
    out = [a]
    while max(out[-1].shape[:2]) > 1:
        out.append(step(out[-1]))
    return out


def _u8(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def _rgba(a):
    h, w = a.shape[:2]
    o = np.full((h, w, 4), 255, np.uint8)
    o[..., :a.shape[2]] = a
    return o


def write_texture(name, levels, fmt, srgb, weights=(1, 1, 1, 1), alpha=False, quality=1):
    """levels: u8 RGBA images, largest first. Returns the decoded top level and its size in bytes."""
    arrays, size, b = {}, 0, BLOCK.get(fmt)
    for i, im in enumerate(levels):
        d = astc.encode(im, b, weights, alpha, quality) if b else im.reshape(-1).copy()
        arrays[f"mip{i}"] = d
        size += d.nbytes
    h, w = levels[0].shape[:2]
    os.makedirs(OUT, exist_ok=True)
    hfa.write(os.path.join(OUT, name + ".hfa"), "texture", {"width": w, "height": h, "format": fmt, "srgb": bool(srgb), "mips": len(levels)}, arrays)
    top = astc.decode(arrays["mip0"], w, h, b) if b else levels[0]
    return top, size


def bleed(img, alpha):
    """Spreads the colour of the covered texels over the empty ones, softer the farther away, so that filtering at a cut-out
    edge never picks up a foreign colour."""
    flat = img.ndim == 2
    img = img[..., None] if flat else img
    lv = chain(np.dstack([img * alpha[..., None], alpha]), _box)
    f = lv[-1][..., :-1] / np.maximum(lv[-1][..., -1:], 1e-6)
    for c in lv[-2::-1]:
        h, w = c.shape[:2]
        f = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(f[..., k], np.float32), "F").resize((w, h), Image.Resampling.BILINEAR), np.float32) for k in range(f.shape[-1])], -1)
        f = c[..., :-1] + f * (1 - c[..., -1:])
    return f[..., 0] if flat else f


def crown(a, cover, cutoff=0.5):
    """Alpha of the last mips of a leaf card. A plain average falls below the cutoff there, so trees beyond 250 m would lose every
    leaf. Instead some texels stay clearly solid, more of them the smaller the card gets on screen."""
    v = np.sort(a.ravel())[::-1]
    n = int(np.ceil(max(cover, {16: 0.42, 4: 0.7, 1: 1.0}.get(a.size, 0)) * a.size))
    return np.clip(a * min(8.0, 1.2 * cutoff / max(v[n - 1], 1e-3)), 0, 1)


def write_albedo(name, color, fmt="astc6x6", alpha=None, quality=1, cutoff=0.5, leaves=False):
    """color in linear light. With alpha, the mips keep the covered area and do not pick up colour from empty texels.
    Returns the mean linear albedo of the compressed texture, counting only covered texels."""
    if alpha is None:
        lv = [_rgba(_u8(to_srgb(c))) for c in chain(np.clip(color, 0, 1))]
        top, _ = write_texture(name, lv, fmt, True, (0.9, 1, 0.7, 0), False, quality)
        return to_linear(top[..., :3] / 255).reshape(-1, 3).mean(0)
    cover = (alpha > cutoff).mean()
    pm, spread, lv = chain(np.dstack([color * alpha[..., None], alpha]), _box), chain(bleed(color, alpha), _box), []
    for i, (c, e) in enumerate(zip(pm, spread)):
        a = c[..., 3]
        lo, hi = 0.0, 8.0
        if i and a.size > 16:
            for _ in range(20):
                s = (lo + hi) / 2
                if (a * s > cutoff).mean() > cover:
                    hi = s
                else:
                    lo = s
            k = np.clip(a * (lo + hi) / 2, 0, 1)
        else:
            k = crown(a, cover, cutoff) if i and leaves else a
        lv.append(np.dstack([_u8(to_srgb(c[..., :3] + e * (1 - a[..., None]))), _u8(k)]))
    top, _ = write_texture(name, lv, fmt, True, (0.9, 1, 0.7, 1.2), True, quality)
    on = top[..., 3] > cutoff * 255
    return to_linear(top[..., :3] / 255)[on].mean(0)


def write_normal(name, t, fmt="astc4x4", quality=1, height=None):
    """t is a tilt field. X goes to red, Y to green; blue is constant because the shader rebuilds Z. height, 0 at the lowest
    and 1 at the highest point, goes to alpha."""
    n = np.dstack([t, np.ones(t.shape[:2], np.float32)])
    lv, hs = [], chain(height, _box) if height is not None else []
    for c in chain(n / np.linalg.norm(n, axis=-1, keepdims=True), _box):
        c = c / np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1e-6)
        lv.append(_rgba(np.dstack([_u8(c[..., :2] * 0.5 + 0.5), np.full(c.shape[:2], 255, np.uint8)])))
    for im, h in zip(lv, hs):
        im[..., 3] = _u8(h)
    write_texture(name, lv, fmt, False, (1, 1, 0.001, 0.45 if hs else 0), bool(hs), quality)


def write_orm(name, occ, rough, metal, t=None, fmt="astc6x6", quality=1):
    """Occlusion, roughness, metalness. Detail that the normal map loses in its mips comes back as roughness, which keeps
    highlights stable and equally wide at every distance."""
    n = rough.shape[0]
    occ, metal = (np.broadcast_to(np.asarray(a, np.float32), rough.shape) for a in (occ, metal))
    lv, base = [], chain(np.dstack([occ, rough, metal]), _box)
    var = [0] * len(base)
    if t is not None:
        k = 1 + (t ** 2).sum(-1, keepdims=True)
        u = t / np.sqrt(k)
        first, second = chain(u, _box), chain((u ** 2).sum(-1, keepdims=True), _box)
        var = [np.minimum(np.maximum(b[..., 0] - (a ** 2).sum(-1), 0), 0.35) for a, b in zip(first, second)]
    for c, v in zip(base, var):
        r = np.clip(c[..., 1], 0.02, 1)
        r = np.clip((r ** 4 + v) ** 0.25, 0.02, 1)
        lv.append(_rgba(_u8(np.dstack([c[..., 0], r, c[..., 2]]))))
    assert n == lv[0].shape[0]
    write_texture(name, lv, fmt, False, (0.5, 1, 0.8, 0), False, quality)
