"""Footsteps, impacts, landings and clothing for every SurfaceTag."""
from dsp import *
from registry import add
from weapons import clack, cloth, jit, shatter, splats

SURFACES = ["concrete", "brick", "metal", "wood", "glass", "grass", "dirt", "carpet", "tile", "snow", "fabric", "foliage",
            "water", "asphalt", "plastic", "flesh", "ice"]   # in the order of HFCore.SurfaceTag


def tap(n, r, lo, hi, t60, ms=0.5):
    """The sole itself meeting something hard."""
    return norm(contact(band(white(n, r), lo, hi) * decay(n, t60), ms))


def texture(n, r, e, lo, hi, rate, q=(1.0, 4), heavy=1.2, hiss=0.3):
    """Whatever the foot grinds, bends or crushes while weight rolls over it. e is how hard it presses."""
    g = grains(n, rate * e, r, lo, hi, q, heavy) * np.sqrt(np.maximum(e, 0))
    return norm(norm(g) + hiss * norm(band(white(n, r), lo, hi) * e))


def crunch(n, r, e, cold=1.0):
    """Snow giving way: grains collapse in quick stick-slip bursts, faster under more load."""
    ph = np.cumsum(70 + 130 * np.clip(e, 0, 1) + 25 * wander(n, r, 30, -1, 1)) / SR
    slip = (1 - (ph % 1)) ** 2.2
    burst = np.floor(ph).astype(int)
    slip = slip * r.uniform(0.25, 1, burst.max() + 2)[burst]
    fine = grains(n, 9000 * e, r, 900, 7000, (0.9, 3), 1.0) * np.sqrt(np.maximum(e, 0))
    low = band(white(n, r), 260, 1500) * e
    x = norm(fine) * (0.35 + 0.65 * slip) + 0.8 * norm(low) * (0.45 + 0.55 * slip)
    return norm(x + 0.25 * cold * norm(grains(n, 260 * e, r, 2500, 9000, (3, 9), 1.8) * e))


def creak(n, r, at, length, f=95):
    """Dry wood or an old hinge: uneven stick-slip through the resonances of whatever holds it."""
    t = T(n)
    rate = f * np.interp(t, [at, at + length * 0.6, at + length], [0.7, 1.5, 1.0]) * wander(n, r, 9, 0.6, 1.4) * ((t >= at) & (t < at + length))
    p = ticks(n, rate, r, 0.38) + 0.02 * white(n, r) * ((t >= at) & (t < at + length))
    y = sum(bp(p, fc * jit(r, 0.12), q) * a for fc, q, a in ((330, 7, 0.8), (610, 9, 1), (1080, 9, 0.8), (1750, 8, 0.6), (2900, 6, 0.4)))
    return norm(y * bump(n, at + length / 2, length / 2, 1.0) * wander(n, r, 14, 0.25, 1))


def footstep(surface, gait):
    def make(v, r):
        run, crouch = gait == "run", gait == "crouch"
        n = N(0.42 if surface in ("snow", "foliage", "water") else 0.34)
        k = jit(r, 0.07)
        if run:      # one strike and a push
            e = bump(n, 0.018, 0.045) + 0.65 * bump(n, 0.075, 0.05) + 0.4 * bump(n, 0.15 * k, 0.045)
            hits = ((0, 1.0),)
        elif crouch:  # the foot is lowered and rolled
            e = 0.6 * bump(n, 0.07, 0.07) + 0.75 * bump(n, 0.19 * k, 0.1)
            hits = ((0.03, 0.4),)
        else:        # heel, roll, toe
            e = 0.9 * bump(n, 0.02, 0.04) + 0.4 * bump(n, 0.1, 0.06) + 0.6 * bump(n, 0.2 * k, 0.055)
            hits = ((0, 0.85), (0.085 + 0.02 * r.random(), 0.3))
        soft = 3.2 if crouch else 1.0 if run else 1.5       # how gently the weight arrives

        def strike(f, t60, gain=1.0):
            x = np.zeros(n)
            for at, g in hits:
                put(x, thud(N(0.2), r, f * k * (1.15 if at > 0.05 else 1), t60, soft), at, g * gain)
            return x

        def sole(lo, hi, t60, gain, ms=0.4):
            x = np.zeros(n)
            for at, g in hits:
                put(x, tap(N(0.08), r, lo * k, hi, t60, ms * soft), at, g * gain)
            return x

        def ring(kind, f, gain, ms, t=1.0):
            x = np.zeros(n)
            for at, g in hits:
                put(x, clack(N(0.3), r, kind, f * k, ms * soft, 28, t, 0.6), at, g * gain)
            return x

        if surface in ("concrete", "brick", "asphalt"):
            grit = dict(concrete=(1500, 0.3), brick=(1700, 0.36), asphalt=(3200, 0.52))[surface]
            x = strike(155, 0.045, 0.62) + sole(750, 4500 if surface == "asphalt" else 5600, 0.022, 0.85) + ring("stone", 520 if surface == "brick" else 640, 0.3, 0.6)
            x += grit[1] * texture(n, r, e, 1500, 7500, grit[0])
        elif surface == "tile":
            x = strike(175, 0.04, 0.5) + sole(1300, 7000, 0.016, 0.85, 0.25) + ring("stone", 950, 0.45, 0.35) + 0.1 * texture(n, r, e, 2500, 8000, 900)
            if run and v == 3:   # rubber on a polished floor
                f = np.interp(T(n), [0, 0.09, 0.13, 0.18], [1500 * k, 1750 * k, 2100 * k, 1900 * k])
                x += 0.10 * norm(sum(sweep(n, f * m) / m for m in (1, 2, 3)) * bump(n, 0.13, 0.045)) * (0.7 + 0.3 * wander(n, r, 80))
        elif surface == "glass":
            x = strike(165, 0.045, 0.55) + sole(1200, 6500, 0.015, 0.75, 0.3) + ring("glass", 640, 0.32, 0.7, 0.1) + 0.06 * texture(n, r, e, 3000, 9000, 700)
        elif surface == "ice":         # hard and glassy, and the sole slips a little before it holds
            slip = norm(paint(white(n, r), lambda f, t: around(f, 3400, 0.7), 512) * np.roll(e, N(0.012)) * wander(n, r, 60, 0.3, 1))
            x = strike(150, 0.045, 0.55) + sole(1200, 7000, 0.014, 0.65, 0.3) + ring("ice", 760, 0.5, 0.35, 0.9) + 0.2 * texture(n, r, e, 3000, 10500, 1500, (2, 8), 1.6) + (0.2 if run else 0.12) * slip
            if v == 2:
                x += 0.06 * ice_chirp(n, r, 0.02, 6000, 420, 0.2, 0.05)
        elif surface == "metal":
            x = strike(125, 0.055, 0.6) + ring("metal", 330, 0.8, 0.45, 0.24) + sole(900, 5000, 0.015, 0.45) + 0.1 * texture(n, r, e, 1800, 7000, 700)
        elif surface == "wood":
            x = strike(115, 0.065, 0.75) + ring("wood", 150, 0.8, 1.0, 0.8) + sole(700, 4200, 0.018, 0.6) + 0.08 * texture(n, r, e, 1200, 5000, 900)
            if v == 2:
                x += (0.12 if not crouch else 0.3) * creak(n, r, 0.07, 0.2)
        elif surface == "plastic":
            x = strike(145, 0.05, 0.6) + ring("plastic", 260, 0.85, 0.7, 1.6) + sole(800, 4500, 0.016, 0.5) + 0.08 * texture(n, r, e, 1500, 6000, 700)
        elif surface == "carpet":
            x = strike(118, 0.06, 1.0) + 0.3 * norm(noise(n, r, (100, -20), (350, 0), (1500, -6), (4500, -24)) * e) + 0.06 * texture(n, r, e, 1200, 5000, 900)
        elif surface in ("fabric", "flesh"):
            x = strike(100 if surface == "flesh" else 120, 0.07, 1.0) + 0.38 * cloth(n, r, 0, 0.26, 300, 3800) + 0.12 * norm(noise(n, r, (100, -20), (300, 0), (1200, -8), (4000, -26)) * e)
        elif surface == "grass":
            blades = paint(white(n, r), lambda f, t: around(f, 2600, 1.1) + 0.5 * around(f, 900, 0.8), 512) * e * wander(n, r, 55, 0.35, 1)
            x = strike(92, 0.07, 0.75) + 0.62 * norm(blades) + 0.3 * texture(n, r, e, 1800, 8000, 1300, (1.5, 5), 1.7)
        elif surface == "dirt":
            x = strike(98, 0.075, 1.0) + 0.55 * texture(n, r, e, 420, 3800, 2600, (0.8, 2.5), 1.4) + 0.1 * texture(n, r, e, 2500, 7000, 500)
        elif surface == "snow":
            press = np.clip(e * 1.05, 0, 1) if not crouch else e
            wide = 0.75 * bump(n, 0.1, 0.12) + press      # snow keeps settling under the whole step
            x = 0.95 * crunch(n, r, wide / wide.max()) + strike(88, 0.09, 0.62)
        elif surface == "foliage":
            leaf = grains(n, 3400 * e, r, 1600, 10500, (1.2, 5), 1.9) * np.sqrt(e)
            x = 0.9 * norm(leaf) + 0.35 * norm(band(white(n, r), 2200, 9500) * e * wander(n, r, 70, 0.1, 1, 1.5)) + strike(95, 0.06, 0.5)
        elif surface == "water":
            e2 = env(n, (0, 0.2), (0.015, 1), (0.1, 0.5), (0.3, 0.08), (0.42, 0))
            sp = paint(white(n, r), lambda f, t: around(f, 1100 + 2400 * np.exp(-t / 0.05), 1.1), 512) * e2 * wander(n, r, 50, 0.3, 1)
            x = strike(110, 0.06, 0.6) + 0.8 * norm(sp) + 0.45 * splats(n, r, 90 * e2, 420, 2300) + 0.12 * bubbles(n, 60 * e2, r, 700, 2600, (0.008, 0.02), 12)
        else:
            raise ValueError(surface)
        x += 0.05 * cloth(n, r, 0.0, 0.3, 500, 6000)
        return near(x, r, 0.14, 0.1)
    return make


STEP_LEVEL = dict(walk=-29.0, run=-24.5, crouch=-40.0)
for s in SURFACES:
    for g in ("walk", "run", "crouch"):
        add(f"step.{s}.{g}", footstep(s, g), 4, "footstep", STEP_LEVEL[g], -20.0, fout=0.03, jitter=0.05, priority=dict(walk=48, run=52, crouch=42)[g])


def impact(surface):
    """A frozen pellet, a lump of slush or a puck arriving: the answer of the surface, splinters of ice, a puff of snow."""
    def make(v, r):
        n = N(0.5)
        k = jit(r, 0.12)
        ice = shatter(n, r, 12, 0.07, 2600, 10500, 0.18)
        pf = norm(paint(white(n, r), lambda f, t: around(f, 2400 * np.exp(-t / 0.12) + 500, 1.0), 512) * decay(n, 0.12, attack=0.002))
        low = thud(n, r, 170 * k, 0.05, 0.8)
        dust = lambda lo, hi, rate, tau: norm(grains(n, rate * np.exp(-T(n) / tau), r, lo, hi, (1, 4), 1.4) * np.exp(-T(n) / tau))
        hit = lambda kind, f, ms, t, c=30: clack(n, r, kind, f * k, ms, c, t, 0.7)
        crk = lambda lo, t: norm(hp(white(n, r), lo) * decay(n, t))
        x = dict(
            concrete=lambda: 0.75 * hit("stone", 760, 0.2, 1.1) + 0.5 * crk(1500, 0.014) + 0.5 * low + 0.25 * dust(1500, 8000, 1800, 0.07),
            brick=lambda: 0.75 * hit("stone", 560, 0.25, 1.3) + 0.4 * crk(1200, 0.014) + 0.55 * low + 0.35 * dust(1000, 6000, 2400, 0.1),
            metal=lambda: 0.95 * hit("metal", 420, 0.16, 0.9) + 0.4 * crk(2000, 0.008) + 0.4 * low,
            wood=lambda: 0.95 * hit("wood", 300, 0.3, 1.1) + 0.35 * crk(1200, 0.01) + 0.6 * low + 0.12 * dust(1500, 6000, 900, 0.05),
            glass=lambda: 0.85 * hit("glass", 980, 0.12, 0.55) + 0.4 * crk(2500, 0.01) + 0.3 * low + 0.35 * shatter(n, r, 20, 0.16, 3000, 11000, 0.35),
            ice=lambda: 0.85 * hit("ice", 880, 0.12, 1.5) + 0.3 * hit("glass", 1650, 0.1, 0.16) + 0.5 * crk(2300, 0.009) + 0.4 * low + 0.3 * shatter(n, r, 16, 0.12, 3200, 11500, 0.2) + 0.2 * dust(3000, 11000, 1700, 0.08),
            grass=lambda: 0.95 * thud(n, r, 130 * k, 0.07) + 0.4 * norm(band(white(n, r), 1200, 7000) * decay(n, 0.09, attack=0.004)) + 0.3 * dust(1500, 7500, 1800, 0.09),
            dirt=lambda: 1.0 * thud(n, r, 120 * k, 0.08) + 0.55 * dust(500, 4200, 3000, 0.09),
            carpet=lambda: 1.0 * thud(n, r, 150 * k, 0.06, 2.2) + 0.25 * norm(band(white(n, r), 300, 2500) * decay(n, 0.05, attack=0.002)),
            tile=lambda: 0.85 * hit("stone", 1250, 0.14, 1.5) + 0.35 * hit("glass", 1700, 0.14, 0.12) + 0.5 * crk(2200, 0.01) + 0.4 * low,
            snow=lambda: 0.75 * thud(n, r, 115 * k, 0.09, 2) + 0.8 * crunch(n, r, env(n, (0, 0.6), (0.01, 1), (0.09, 0.3), (0.2, 0))) + 0.3 * pf,
            fabric=lambda: 0.95 * thud(n, r, 140 * k, 0.07, 1.6) + 0.4 * cloth(n, r, 0, 0.14, 300, 4500) + 0.25 * norm(band(white(n, r), 700, 3500) * decay(n, 0.03, attack=0.001)),
            foliage=lambda: 0.4 * low + 0.9 * dust(1800, 10500, 4200, 0.12) + 0.45 * norm(band(white(n, r), 2000, 9000) * decay(n, 0.16, attack=0.006) * wander(n, r, 50, 0.2, 1)),
            water=lambda: 0.5 * thud(n, r, 170 * k, 0.05, 1.5) + 0.7 * norm(paint(white(n, r), lambda f, t: around(f, 900 + 3000 * np.exp(-t / 0.04), 1.0), 512) * decay(n, 0.2, attack=0.003))
            + 0.55 * norm(splats(n, r, 110 * decay(n, 0.6), 420, 2400) * decay(n, 0.55, attack=0.004)) + 0.15 * bubbles(n, 60 * decay(n, 0.5), r, 700, 2400, (0.01, 0.03), 12) * decay(n, 0.7),
            asphalt=lambda: 0.65 * hit("stone", 480, 0.3, 1.0) + 0.4 * crk(1100, 0.013) + 0.6 * low + 0.4 * dust(1200, 6500, 3200, 0.09),
            plastic=lambda: 0.95 * hit("plastic", 330, 0.3, 2.0) + 0.35 * crk(1500, 0.01) + 0.5 * low,
            flesh=lambda: 1.0 * thud(n, r, 150 * k, 0.075, 1.1) + 0.5 * norm(band(white(n, r), 500, 3500) * decay(n, 0.045, attack=0.0008)) + 0.3 * cloth(n, r, 0, 0.18, 300, 4500),
        )[surface]()
        soft = surface in ("grass", "dirt", "carpet", "snow", "fabric", "foliage", "water", "flesh")
        x = x + (0.12 if soft else 0.3) * ice + (0.2 if soft else 0.24) * pf
        return near(drive(x, 1.4), r, 0.2, 0.14)
    return make


for s in SURFACES:
    add(f"impact.{s}", impact(s), 4, "impact", -23.0, -18.0, fout=0.05, jitter=0.06, priority=36)


def landing(hard):
    def make(v, r):
        n = N(0.55 if hard else 0.42)
        k = jit(r, 0.07)
        gap = r.uniform(0.018, 0.034)
        x = thud(n, r, (84 if hard else 105) * k, 0.13 if hard else 0.08, 1.6) + 0.7 * np.roll(thud(n, r, 100 * k, 0.1, 1.8), N(gap))
        x += 0.3 * norm(band(white(n, r), 300, 2600) * decay(n, 0.06, attack=0.0015)) + 0.5 * cloth(n, r, 0.0, 0.3, 280, 4600)
        if hard:
            x += 0.4 * np.roll(thud(n, r, 72, 0.16, 3), N(0.075)) + 0.22 * np.roll(clack(n, r, "plastic", 520, 0.6, 24, 1.0), N(0.05 + 0.02 * r.random())) \
                + 0.25 * cloth(n, r, 0.14, 0.32, 280, 4000)
        return near(drive(x, 1.5), r, 0.16)
    return make


add("land.soft", landing(False), 4, "footstep", -27.0, -18.0, fout=0.04, priority=50)
add("land.hard", landing(True), 4, "footstep", -20.0, -16.0, fout=0.05, priority=60)


def jump(v, r):
    n = N(0.42)
    e = bump(n, 0.05, 0.06)
    return near(0.7 * cloth(n, r, 0.0, 0.34, 350, 5200) + 0.55 * thud(n, r, 135 * jit(r), 0.05, 3) + 0.2 * texture(n, r, e, 900, 5000, 1500) + 0.25 * whoosh(n, r, 0.14, 700, 0.24, 0.8, 250), r)


add("jump", jump, 4, "footstep", -32.0, -20.0, fout=0.05, jitter=0.06, priority=40)


def rustle(v, r):
    """Sleeves of a winter coat while somebody runs."""
    n = N(0.36)
    x = cloth(n, r, 0.0, r.uniform(0.2, 0.34), 500, 7000, r.integers(2, 4))
    return x + 0.1 * norm(grains(n, 1500 * bump(n, 0.15, 0.15), r, 1500, 8000, (1.5, 5), 0.8) * bump(n, 0.15, 0.15))


add("cloth", rustle, 6, "footstep", -42.0, -22.0, fin=0.004, fout=0.05, jitter=0.08, priority=15)
