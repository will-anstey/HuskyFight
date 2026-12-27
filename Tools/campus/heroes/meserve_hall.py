"""Meserve Hall: brick mill whose blind end wall towards Centennial Common carries a large painting (our own)."""


def build(b):
    b.generic()
    i = b.p.entrances[1]["edge"]
    b.mural(i, 1.3, 11.2, b.floor[2].y + 0.5, b.p.height - 0.9, seed=11)
