"""Fenway Center: a small Gothic church of tan brick on a cross-shaped plan, with steep slate roofs and a large window over the door."""
import pitched
import plan as P

EAVE, RIDGE = 7.5, 15.7


def build(b):
    p = b.p
    b.facades()
    b.bands()
    b.roofs()
    b.entrances()
    b.doors()
    wall = b.st["wall"]
    L = P.Local(69.9, -320.0, 132)                                      # s along the front, t towards the altar
    pitched.gable(b, L, (0.0, 10.0), (0.0, 43.5), EAVE, RIDGE, wall=wall)
    pitched.gable(b, L, (-7.0, 16.0), (22.0, 33.6), EAVE, 14.6, along="s", wall=wall)
    pitched.gable(b, L, (-8.6, 0.2), (2.0, 22.4), EAVE, 9.4, wall=None, ends=(True, False), over=-0.0)
    front = p.entrances[0]["edge"]
    x = b.fr.len[front] / 2
    pitched.lancet(b, front, x, 4.75, 4.6, 8.1, 3.9, lights=4)
    i = b.fr.add(b.fr.point(front, 0, 0), b.fr.point(front, b.fr.len[front], 0))
    b.letters("FENWAY CENTER", front, x, 4.05, 0.26, "bld_sign_dark", 0.02, 0.10)
    for n, e in enumerate(p.edge_info[:len(b.cell)]):                   # the ends of the transept
        if e.band == 0 and 11 < e.length < 11.6 and abs((e.azimuth - 42 + 90) % 180 - 90) < 6:
            pitched.lancet(b, n, e.length / 2, 3.2, 2.8, 8.4, 2.6, lights=3)
