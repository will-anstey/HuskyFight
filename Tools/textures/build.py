#!/usr/bin/env python3
"""Builds the shared material library. See README.md.

usage: python3 -I Tools/textures/build.py [--all] [--json] [names or fnmatch patterns of texture sets ...]
  --all    every texture set
  --json   only rewrite materials.json, the atlas maps and the credits from what is already built
  --best   slower, slightly better compression
"""
import fnmatch
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import registry as R  # noqa: E402
import sources  # noqa: E402
import texlib as T  # noqa: E402

for module in ("facade", "ground", "interior", "common", "plants", "prints", "posters", "signs"):
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), module + ".py")):
        __import__(module)


def contract_order():
    doc = open(os.path.join(T.ROOT, "docs", "ARCHITECTURE.md")).read().split("## 7. Materials")[1].split("### Light and emission units")[0]
    return [n for line in doc.splitlines() for m in [re.match(r"- \w+: (.+)", line)] if m for n in m.group(1).split()]


def write_table(out):
    """The list of materials at the end of README.md."""
    path, begin, end = os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md"), "<!-- table:begin (written by build.py) -->", "<!-- table:end -->"
    stats, rows = R._load(R.STATS), {}
    for n, d in out.items():
        s = (d.get("albedo") or d.get("normal") or d.get("emissiveMap") or "").rsplit("_", 1)[0]
        q = stats.get(s, {})
        px = q.get("size", "-")
        px = " x ".join(map(str, px)) if isinstance(px, (list, tuple)) else px
        made = ", ".join(k.split(":")[1] for k in q.get("sources", [])) or ("drawn" if s else "values only")
        rows.setdefault((s or "-", px, f"{d['tileSize']:.4f}".rstrip("0").rstrip(".") if d.get("tileSize") else "UV 0 to 1" if s else "-", made), []).append(n)
    table = ["| Materials | Texture set | Pixels | Tile in metres | Source |", "|---|---|---|---|---|"] + [f"| {', '.join(n)} | {' | '.join(map(str, k))} |" for k, n in rows.items()]
    text = open(path).read()
    with open(path, "w") as f:
        f.write(text[:text.index(begin) + len(begin)] + "\n" + "\n".join(table) + "\n" + text[text.index(end):])


def main(argv):
    opts, pats = {a for a in argv if a.startswith("--")}, [a for a in argv if not a.startswith("--")]
    if not argv or opts - {"--all", "--json", "--best"}:
        raise SystemExit(__doc__)
    todo = [n for n in R.MAPS if "--all" in opts or any(fnmatch.fnmatch(n, p) for p in pats)]
    if pats and not todo:
        raise SystemExit("no texture set matches")
    for n in todo:
        R.build_maps(n, 2 if "--best" in opts else 1)
    order = contract_order()
    out = R.write_materials(order)
    sources.write_credits(R.used_sources())
    write_table(out)
    missing = [n for n in order if n not in out]
    total = sum(os.path.getsize(os.path.join(T.OUT, f)) for f in os.listdir(T.OUT)) / 1e6
    print(f"{len(out)} materials, {total:.1f} MB of textures" + (f", still missing: {' '.join(missing)}" if missing else ", all shared names defined"))


main(sys.argv[1:])
