# The Husky's paws, close up

Read this when the Husky's hands or chest fill the picture. State of the game in December 2026, look whether it has been repaired since. These faults cannot be seen in the game at normal distance:

- **Fingers cut off.** In `Tools/blender/characters/skins/husky.py` the box in which the paw is modelled ends too early: the front halves of the middle, ring and little finger are missing.
- **Pads.** They are painted by the distance from the bones, but the skin is farther away: nothing arrives on the fingertips and only a faint spot on the palm, which looks like a wound.
- **Badge on the jersey.** A thick snowflake in a ring looks from a distance like the crest of a well-known film empire.
- **Clips.** In `Tools/blender/characters/anim/personal.py`: `menu_husky`, keys 2.9 to 3.7, the raised paw turns half around within three pictures. `menu_cssh`, keys 1.0 to 1.7, fingers go through the cover of the book. For the film: use another part of the clip, or choose the angle.

The user was offered to have this repaired in the game itself and has not decided. Do not change the game's Husky without asking.

## A better Husky for the film only

The script below patches a *copy* of the character scripts and builds only the Husky with Blender (about a minute, no GPU needed for the build, but nobody else may draw). The result (`husky.hfa` and three textures) replaces the game's files in the film tool's own copy
of the assets. It was `trailer/things/husky/build.sh`; its paths count from there. It checks that every place it patches exists exactly once, and stops otherwise.

```zsh
set -euo pipefail
here=${0:A:h}
root=${here:h:h:h} out=${here:h:h}/build/characters
work=$out/.work
rm -rf $out; mkdir -p $out/textures $work/Tools/blender
cp -cpR $root/Tools/hfa.py $root/Tools/textures $work/Tools/
cp -cpR $root/Tools/blender/characters $work/Tools/blender/
skin=$work/Tools/blender/characters/skins/husky.py
old='    lo, hi = np.minimum(wr, j["middle_end_r"]) - 0.075, np.maximum(wr, j["thumb_end_r"]) + 0.06'
new='    ends = np.array([wr] + [j[a + "_end_r"] for a in ("index", "middle", "ring", "pinky", "thumb")]); lo, hi = ends.min(0) - 0.06, ends.max(0) + 0.06'
/usr/local/bin/python3 -B - $skin "$old" "$new" <<'PY'
import sys
path, old, new = sys.argv[1:]
text = open(path).read()
if text.count(old) != 1:
    sys.exit("skins/husky.py has changed. If the paws are whole by now, this script and its folder are not needed any more.")
text = text.replace(old, new)
few = "    low = ops.decimate(g, 780)\n"                       # longer fingers need a few more triangles
if text.count(few) != 1:
    sys.exit("skins/husky.py has changed: look for the triangles of the paw.")
text = text.replace(few, few.replace("780", "1150"))
first, last = "    d = np.hypot(u, v) - 0.056\n", "    px.lay(px.on(snowflake(u, v, 0.043, 0.14)) * f, \"#F6F6F3\", 0.45, lift=0.0004)\n"
if text.count(first) != 1 or text.count(last) != 1:
    sys.exit("skins/husky.py has changed: look for the badge in paint_jersey.")
badge = """    a, l = np.arctan2(v, u) + np.pi / 6, np.hypot(u, v)
    a = np.abs((a + np.pi / 6) % (np.pi / 3) - np.pi / 6)
    arms = [[(0, 0), (1, 0)], [(0.42, 0), (0.66, 0.24)], [(0.68, 0), (0.86, 0.18)]]
    twill(strokes(l * np.cos(a) / 0.066, l * np.sin(a) / 0.066, arms, 0.060, False) * 0.066, 0.0030, f)
"""
text = text[:text.index(first)] + badge + text[text.index(last) + len(last):]
first, last = "        pad = np.zeros(len(q))\n", "        pad = pad * smoothstep(0.35, 0.65, px.at[\"pad\"])\n"
side = "    g.at[\"pad\"] = smoothstep(0.55, 0.80, "
if text.count(first) != 1 or text.count(last) != 1 or text.count(side) != 1:
    sys.exit("skins/husky.py has changed: look for the pads of the paw.")
pads = """        # Measured in the plane of the palm: on the palm a rounded triangle with its wide side towards the wrist, and one pad on every fingertip.
        mid = (c.j["index1_r"] + c.j["pinky1_r"]) / 2
        up = (wr - mid) / np.linalg.norm(wr - mid)
        across = c.j["index1_r"] - c.j["pinky1_r"]
        across = across - up * (across @ up)
        across /= np.linalg.norm(across)
        flat = np.cross(across, up)
        v = px.p - mid - up * 0.018
        disc = lambda x, y, rad: np.hypot(v @ across - x, v @ up - y) - rad
        d = (np.hypot(v @ across / 0.0165, (v @ up + 0.0040) / 0.0150) - 1) * 0.0150
        d = smin(smin(d, disc(-0.0122, 0.0070, 0.0105), 0.011), disc(0.0122, 0.0070, 0.0105), 0.011)
        near, tip = np.full(len(q), 1e9), np.full(len(q), 1e9)
        for a in ("index", "middle", "ring", "pinky", "thumb"):
            t = c.j[a + "_end_r"] - c.j[a + "3_r"]
            t /= np.linalg.norm(t)
            b = np.cross(t, flat)
            w = px.p - c.j[a + "_end_r"] + t * 0.0065
            far = np.linalg.norm(w, axis=1)
            tip = np.where(far < near, (np.hypot((w @ t) / 0.0125, (w @ b) / 0.0088) - 1) * 0.0100, tip)
            near = np.minimum(near, far)
        d = np.minimum(d, tip)
        pad = smoothstep(0.0008, -0.0008, d) * smoothstep(0.30, 0.60, px.at["pad"])
"""
text = text[:text.index(first)] + pads + text[text.index(last) + len(last):]
open(path, "w").write(text.replace(side, side.replace("0.55, 0.80", "0.20, 0.50")))
PY
cp -cp $root/Assets/characters/{skeleton.hfa,anims.hfa,materials.json} $out/
HF_CHAR_ASSETS=$out HF_CHAR_TMP=$work/tmp $work/Tools/blender/characters/build.sh husky
[[ -f $out/husky.hfa && $(ls $out/textures/char_husky_*.hfa | wc -l) -eq 3 ]] || { echo "The Husky was not written."; exit 1; }
rm -rf $work $out/skeleton.hfa $out/anims.hfa $out/roster.json
echo "wrote $out"
```
