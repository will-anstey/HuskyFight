"""Dockser Hall: pale glazed brick with narrow strips, and a glazed corner under a dark flat roof where Forsyth Street bends."""


def build(b):
    b.generic()
    p = b.p
    for i, e in enumerate(p.edge_info):
        if e.length < 9.7 and (55 < e.azimuth < 66 or 145 < e.azimuth < 156):
            b.canopy(i, -0.1, e.length + 0.1, b.floor[2].y - 0.42, 1.7, "metal_panel_dark", t=0.34, lights=True)
