"""Rooms that are known to be in buildings which otherwise follow the common scheme: dining halls, lobbies, courtrooms, event floors ...

Each group of buildings has a module with a table KNOWN = {building id: fields}. The fields are those of `interior_generic.entry` and replace what
stands there; `must` is the most useful one: {storey or (from, to) or None: [Spec(type, area, narrowest, widest, name=, at=(x, z), furnish=, ...)]}.
`at` is in the building's plan axes. The layout puts such a room beside the nearest corridor, at that place along it, and fills the rest as usual.
A known room is never swapped for one that suits the use of the building better (`interior_uses.fit`).

A building that needs more than that, an atrium for example, has the one field `draw`: a function that takes the plan and returns the finished Builder,
like the modules in `interior_generic.HEROES`.
"""
import importlib
import importlib.util

GROUPS = ("interior_known_quad", "interior_known_west", "interior_known_halls")


def fields(id):
    for g in GROUPS:
        if importlib.util.find_spec(g):
            k = importlib.import_module(g).KNOWN.get(id)
            if k:
                return dict(k)
    return {}


def wanted(specs):
    """Copies of the wanted rooms of a storey, marked as known."""
    out = []
    for m in specs or []:
        m = m.copy()
        m.kw = dict(m.kw, opts=dict(m.kw.get("opts") or {}, known=True))
        out.append(m)
    return out
