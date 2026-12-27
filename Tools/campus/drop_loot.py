"""Takes away the loot spots on the floor that the campus check calls hidden or out of reach.

    .build/release/hf-tool check-world --all > check.txt
    Tools/.venv/bin/python Tools/campus/drop_loot.py check.txt

The builder of the interiors already moves such spots (interior_unblock.py) but looks with its own, coarser eyes. A few in thirteen
thousand are left, behind a sofa or in a corner that a door closes. Collision does not change, so the navigation stays valid."""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import hfa  # noqa: E402

CHUNKS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "Assets", "world", "chunks")
LINE = re.compile(r"^\s+(\S+) \((-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\) floor: ")


def main(path):
    todo, on = {}, False
    for l in open(path):
        if not l.startswith(" "):
            on = l.startswith("loot:")
        m = LINE.match(l) if on else None
        if m:
            todo.setdefault(m[1], []).append([float(v) for v in m.groups()[1:]])
    for name, spots in sorted(todo.items()):
        f = os.path.join(CHUNKS, name + ".hfa")
        kind, meta, a = hfa.read(f)
        loot, kinds = np.array(a["loot"]), np.array(a["loot_kind"])
        keep = np.ones(len(loot), bool)
        for p in spots:
            d = np.abs(loot[:, :3] - np.array(p)).max(1) + (kinds != 0) * 9
            if d.min() < 0.12:
                keep[d.argmin()] = False
        arrays = {k: np.array(v) for k, v in a.items()}
        arrays["loot"], arrays["loot_kind"] = loot[keep], kinds[keep]
        hfa.write(f, kind, meta, arrays)
        print(f"{name}: {int((~keep).sum())} of {len(spots)} spots taken away, {int(keep.sum())} left")


if __name__ == "__main__":
    main(sys.argv[1])
