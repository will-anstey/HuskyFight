"""Flights of steps: the smooth slope that bodies walk on, and the list by which the game sets every foot on a tread.

A flight has n risers of height h, and treads that are td deep. The lowest riser stands at the foot, the floor above begins at the highest one.
The list ends up in the chunk files as the array `flight` [N,9]: the middle of the lowest riser x, y, z, the direction of climbing x, z,
half the width, h, td, n."""
import numpy as np


def slope(h, td, n, sunk=0.0):
    """Points (distance from the lowest riser, height) of the walking surface from the bottom to the floor above. It runs through the middles of
    the treads. Up there it has half a riser more to go, so the last one to three treads are a little steeper, but never above 45 degrees when
    that can be had. sunk: how far it goes on below the foot, for ground that is not quite level."""
    top = ((n - 1) * td, n * h)
    if n == 1:
        low, k = (-td, 0.0), h / td
        out = [low, top]
    else:
        m = next((q for q in (1, 2) if (q + 0.5) * h <= q * td), 3)
        low, k = (-td / 2, 0.0), h / td
        out = [low] + ([(top[0] - m * td, top[1] - (m + 0.5) * h)] if m <= n - 1 else []) + [top]
    if sunk > 0:
        out[0] = (low[0] - sunk / k, -sunk)
    return out


def surface(foot, d, half, h, td, n, extra=0.0, sunk=0.0):
    """The walking surface as quads. foot: (x, y, z) of the middle of the lowest riser, d: direction of climbing (x, z), half: half the width of the
    treads, extra: how much wider than that the surface is on both sides."""
    f, d = np.asarray(foot, float), np.asarray(d, float) / np.hypot(*d)
    r, w = np.array([-d[1], d[0]]), half + extra
    at = lambda s, y, a: (float(f[0] + d[0] * s + r[0] * a), float(f[1] + y), float(f[2] + d[1] * s + r[1] * a))
    p = slope(h, td, n, sunk)
    return [(at(*a, -w), at(*a, w), at(*b, w), at(*b, -w)) for a, b in zip(p, p[1:])]


def record(foot, d, half, h, td, n):
    d = np.asarray(d, float) / np.hypot(*d)
    return (*[float(v) for v in foot], float(d[0]), float(d[1]), float(half), float(h), float(td), float(n))


def array(rows):
    return np.array(rows, np.float32).reshape(-1, 9)
