"""Skates on everything that a campus has to offer. A stroke starts softly when the blade is set down, glides, bites harder and harder and ends
with a flick. It lasts longer than the next one takes to come, so that a skater is heard as one flowing sound. A hockey stop throws both blades
across at once."""
from dsp import *
from foley import crunch
from registry import add
from weapons import clack, cloth, jit

def drag(n, r, e, kind, f0, ring=0.05, lo=400, hi=9000):
    """Something scraped along: noise through the many crowded resonances of a body. With a few clear ones it would whistle."""
    return norm(convolve(band(white(n, r), lo, hi) * e, body(kind, N(0.12), f0, r, 0.1, 34, 0.12, ring, 0, 0.8))[:n])


def glide(ground, stop):
    def make(v, r):
        n, k = N(1.0 if stop else 0.9), jit(r, 0.07)
        t = T(n)
        if stop:
            e = env(n, (0, 0), (0.018, 1), (0.15, 0.92), (0.45 * k, 0.4), (0.8 * k, 0), p=1.2)
            grip = np.clip(1 - t / 0.42, 0, 1)                                 # the blades judder before they hold
            e = e * (1 - 0.5 * grip * (0.5 + 0.5 * np.sin(TAU * np.cumsum(np.interp(t, [0, 0.4], [64, 27]) * wander(n, r, 9, 0.85, 1.15)) / SR)))
            tone = lambda lo, hi: lambda s: hi * (lo / hi) ** np.clip(s / 0.6, 0, 1)
            hits = ((0.0, 1.0), (0.022, 0.8))
        else:
            e = env(n, (0, 0.05), (0.05, 0.32), (0.2, 0.42), (0.36 * k, 0.85), (0.44 * k, 1), (0.53 * k, 0.4), (0.7, 0.14), (0.88, 0), p=1.2)
            tone = lambda lo, hi: lambda s: lo * (hi / lo) ** np.clip((s - 0.1) / (0.36 * k), 0, 1)
            hits = ((0.02, 0.24),)

        def sweep_(lo, hi, w=0.8, win=512):
            c = tone(lo, hi)
            return norm(paint(white(n, r), lambda f, s: around(f, c(s), w), win) * e)

        def grit(lo, hi, rate, q=(1.5, 6), heavy=1.3):
            return norm(grains(n, rate * e, r, lo, hi, q, heavy) * np.sqrt(e))

        def knock(kind, f, ms=0.5, ring=0.5):
            x = np.zeros(n)
            for at, g in hits:
                put(x, clack(N(0.3), r, kind, f * k, ms, 24, ring, 0.6), at, g)
            return x

        def weight(f, t60=0.07):
            x = np.zeros(n)
            for at, g in hits:
                put(x, thud(N(0.3), r, f * k, t60, 2.2), at, g)
            return x

        steel = lambda ring=0.03: drag(n, r, e, "metal", 820 * k, ring)
        if ground == "ice":         # clean and bright, with a spray of crystals
            x = 0.85 * sweep_(2100, 4300) + 0.25 * steel(0.04) + 0.4 * grit(2800, 10500, 2600, (2, 8)) + 0.22 * knock("ice", 1500, 0.3, 0.8) + 0.3 * weight(150)
            spray = np.roll(e, N(0.05)) * (1.0 if stop else 0.6)
            x += (0.42 if stop else 0.2) * norm(grains(n, 3000 * spray, r, 4500, 12500, (1.5, 5), 1.6) * np.sqrt(spray))
        elif ground == "brick":     # from paver to paver: a rattle
            stones, at = np.zeros(n), 0.012
            while at < 0.75:
                hit = clack(N(0.09), r, "stone", 600 * jit(r, 0.22), 0.35, 26, 1.0, 0.8) + 0.35 * body("metal", N(0.09), 900 * jit(r, 0.15), r, 0.2, 26, 0.1, 0.04)
                put(stones, hit, at, e[int(at * SR)] * r.uniform(0.35, 1))
                at += (np.interp(at, [0, 0.5], [0.024, 0.05]) if stop else np.interp(at, [0, 0.4], [0.042, 0.027])) * r.uniform(0.55, 1.5)
            x = 0.95 * norm(stones) + 0.35 * steel() + 0.5 * grit(1300, 7500, 2400) + 0.35 * weight(150)
        elif ground == "stone":     # one long harsh note
            x = 0.55 * steel(0.05) + 0.6 * grit(1500, 8500, 3600, (1, 4)) + 0.45 * sweep_(1500, 2900, 0.9) + 0.25 * knock("stone", 700) + 0.35 * weight(155)
        elif ground == "wood":      # the floor is a drum
            x = 0.8 * drag(n, r, e, "wood", 175 * k, 0.7, 120, 5000) + 0.4 * sweep_(1300, 2300) + 0.55 * knock("wood", 210, 1.0, 0.9) + 0.45 * weight(112) + 0.18 * grit(1200, 5000, 1100)
        elif ground == "grass":     # cuts through blades and roots
            x = 0.7 * sweep_(1400, 2600, 1.0) * wander(n, r, 50, 0.45, 1) + 0.6 * grit(420, 3200, 2200, (0.8, 2.5), 1.5) + 0.3 * grit(2200, 8500, 1100, (1.5, 5), 1.8) + 0.65 * weight(92, 0.09)
        elif ground == "snow":
            x = 0.9 * crunch(n, r, e / e.max()) + 0.5 * sweep_(1500, 2700, 0.9) + 0.45 * weight(90, 0.09)
        elif ground == "carpet":    # muffled, a zip more than a scrape
            x = 0.9 * norm(lp(sweep_(620, 1250, 0.8), 2600)) * wander(n, r, 70, 0.6, 1) + 0.5 * cloth(n, r, 0.0, 0.7 if stop else 0.42, 300, 3600) + 0.7 * weight(108, 0.08)
        else:                       # metal and plastic: a plate that sings along
            x = 0.75 * drag(n, r, e, "metal", 380 * k, 0.12, 300) + 0.35 * steel() + 0.3 * grit(1800, 8000, 1700) + 0.45 * knock("metal", 360, 0.6, 0.18) + 0.35 * weight(130)
        return near(drive(x, 1.4), r, 0.16, 0.12)
    return make


for g in ("ice", "brick", "stone", "wood", "grass", "snow", "carpet", "metal"):
    add(f"skate.{g}.stroke", glide(g, False), 5, "footstep", -25.5, -19.0, fin=0.004, fout=0.05, priority=52, jitter=0.03)
    add(f"skate.{g}.stop", glide(g, True), 3, "footstep", -20.5, -17.0, fin=0.001, fout=0.08, priority=58, jitter=0.04)
