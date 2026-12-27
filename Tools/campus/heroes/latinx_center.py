"""Latinx Student Cultural Center: small brick house whose street sides are covered by one large painting (our own picture; the real
one is a work of its artists)."""


def build(b):
    b.generic()
    p = b.p
    walls = sorted((i for i, e in enumerate(p.edge_info) if e.band == 0 and not 60 < e.azimuth < 120), key=lambda i: i)      # all but the yard side
    total = sum(p.edge_info[i].length for i in walls)
    s = 0.0
    for i in walls:                                                          # neighbours in this order, to the right for somebody outside
        ln = p.edge_info[i].length
        b.mural(i, 0.0, ln, p.ground + 0.42, p.decks[0].y + p.decks[0].parapet - 0.16, seed=29, part=(s, total))
        s += ln
