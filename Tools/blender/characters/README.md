# Characters: how to make a skin

One file `skins/<id>.py` plus one entry in `roster.py` give a finished skin. A build takes about 45 s and writes `<id>.hfa`, three textures,
`materials.json` and `roster.json` into `Assets/characters`; nothing else has to be registered.

    cd Tools/blender/characters
    ./build.sh cos                                   # model (Blender 5.3), pack, bake, write, install
    python3 kit/bake.py cos                          # paint, weights and mesh file again from the cache, without Blender (40 s)
    python3 sheet.py a.png cos 1000x1400 "q//0.05,0,0.95,1,0.55" "back//0.05,0,0.95,1,0.55" "faceq//0,0,1,1,0.5" "side/run_f:0.2/0,0,1,1,0.4"
    python3 ../../validate.py ../../../Assets/characters
    build/hf-view --skin cos --clip idle --time 0.5 --size 700x1000 --orbit 25,-4 --fov 28 --frames 40 --out x.png     # from the root, last check

`python3` is `/usr/local/bin/python3` (numpy, pillow). `sheet.py` explains its arguments; look at one sheet per round, cropped. For trials that must not
reach the game set `HF_CHAR_ASSETS=/tmp/x` (copy `skeleton.hfa` and `anims.hfa` there). Several agents may build at the same time if each keeps to its own skins.

The cache lies in `HF_CHAR_TMP`, else in the job folder of the session, else in `/tmp/huskyfight-characters`. When it is empty, `build.sh` makes the two base bodies first
(80 s with one skin). `kit/bake.py <id>` needs one `./build.sh <id>` before it, `anim/build_anims.py` (skeleton and all clips) needs the bodies.

## The files
- `skins/demo.py`: the shortest complete person (all hair styles, hoodie, jeans, sneakers). Copy it. `skins/aoun.py`: suit, shirt, tie, glasses. `skins/hockey.py`, `skins/husky.py`: gear, fur.
- `roster.py`: name, `body=dict(gender 0..1, stature, lift=0.016 for soles, belly, waist, shoulders, chest, arms, legs, neck ...)` in metres, `look=dict(age, smile, face_w,
  face_l, nose_l, nose_w, bridge, jaw_w, cheek, eye, lid_heavy, brow, lip_up, mouth_w ...)`, about -3 to 3. The bodies and faces of all students are set already.
- `kit/human.py` body parts, `kit/hair.py` hair, `kit/wear.py` clothes, `kit/paint.py` painters, `kit/sdf.py` shapes, `kit/part.py` what a part is. Please do not edit the kit
  while others use it: put what you need into your own skin file and tell the character agent about bugs.

## A skin file
`build(H)` returns `(list of Part, extra)`. Axes: metres, z up, the figure faces +y, its right hand is at +x, arms hang at about 40 degrees. `H.j["hand_r"]` joints, `H.p("chin")`
landmarks, `H.marks` eyes and ears, `H.dist(points, rounds)` distance to the skin.
- Person: `H.head(2300, tone=, brows=, brow=, chest=0.03 for open collars, hair=, hairline=, stubble=, freckles=, age=)`, `H.eyes(iris=)`, `H.lashes()`, `H.teeth()`, `H.hand(620, tone=, wrist=)`.
- Hair: `cap` (short, or pulled `towards(point)`), `coils`, `bob` (also long), `lump` (bun), `tail`, `braid`, `locs`, `beard(full=False)` for a goatee. Colours `color`, `light`, `grey`, `streak`.
- Clothes: `top` (shirt, hoodie, coat, vest: `hem`, `arm`, `neck`, `opening`, `table` for the drape) returns the part and `outer`, its surface. On that surface lie `plate`
  (pockets, patches), `strap`, `lapels`, `collar`, `hood`, `cords`, `buttons`. Also `trousers`, `shoes(kind)`, `shirt_front`, `tie`, `cuffs`, `glasses`.
- Own things: `g = solid(function, lo, hi, step)`, `low = ops.decimate(g, triangles)`, `charts(low)` or `tidy(low, labels)`, weights with `H.weigh(low)` (cloth), `rigid(low, "head")`
  (hats, gear) or `blend(low, [(z, joint), ...])`, then `Part(name, low, g, paint=, **options)`. `mirror=True` adds the left side from the same texels. `drop=1` leaves a part out of LOD 1 and 2.
- Colours: `paint="name"` calls `paint_name(px, c, **options)` of the skin file, else of `kit/paint.py`: `cloth top trousers shoe leather plain tie locks skin`. For details call
  `P.top(px, c, ...)` in your own painter and go on with `px.lay(px.on(distance), colour, rough, metal, lift=)`, `px.groove(distance, width, depth)`, `px.stitches(...)`,
  `P.text(...)`; `px.p` is the place in metres, `px.q` the same folded to the right side, `px.n` the direction. On the front, readable text runs along `-px.p[:, 0]`.
- `extra`: `{}`, or `{"anim": {"tail": {...}, "ears": {...}}}` to let parts on the joints `tail1..4`, `ear_l/r`, `back` swing (see husky.py).

## Props, idle and menu pose
- `kit/props.py` gives every skin the thing it holds in the menu (`SKINS`), in the frame of the right hand (joint `weapon_r`). `make.py` adds it by itself; the game shows it only in
  the menu. `FROM_BACK`: the thing also hangs on the back and disappears there while it is in the hands.
- `anim/personal.py` has `idle_<id>` and `menu_<id>`. The Animator finds them by name and falls back to `idle` and `menu_idle`. After a change: `python3 anim/build_anims.py --only
  personal` (75 s), without the option for everything. Clips keep the hips in heights of the hips; HFAnim and `look.py` scale them by the length of the legs.
- Something flat between forearm and body: turn the palm past the body (`tuck`), otherwise the forearm goes through it.

## Numbers
- LOD 0: 12,000 to 18,000 triangles; LOD 1 and 2 are made automatically (5,000 and 1,500). Guide: head 2,300, hand 620, top 2,400, coat 2,800, trousers 1,500, shoe 560, hair 900 to 1,500.
- One texture set of 2048 px (albedo ASTC 6x6, normal 4x4, ORM 8x8), 9.5 MB. Materials `char_<id>_skin`, `_cloth`, `_hard`, `_hair` come from the `group` of the parts.
- Statures 1.68 to 1.88 m. Colours: the palettes in `docs/research/characters.json`. No logos or brands, only own marks, no red cross.
- What counts at 20 m: silhouette, one strong colour, a thing on head or back. The player mostly sees the back.

## Pitfalls
- A wall thinner than two steps of the grid gets holes. Clothes are one open sheet (the game draws both sides); cut borders with `cuts`, never by deleting faces.
- Layers need 8 mm between them or the lower one shows when the figure moves. Check `run_f:0.2`, `sprint:0.2`, `crouch_idle:0.5`, `emote_wave:1.0`. Hide skin under clothes instead of drawing it: end hands at `wrist=1.9` and the neck at the collar.
- Suits and blazers: `W.suit(H, rows, hem, gap, ...)` with `P.suit` as painter gives square shoulders, a waist, seams and vents behind (see aoun and dmsb). Edges at the neck take
  `slope=(0.10, 0.90, 0.012)`: high at the sides, dipping in front. With one straight slope the collar stands off the neck, which leans forward (`lean` of `shirt_front`, of the neck ring too).
- Look at every skin from behind first, that is what players see: `python3 sheet.py a.png aoun 620x760 "game/idle:1" "game/aim_rifle:0.5" "game/run_f:0.2"`.
- Lapels, collars and flaps get their weights from the garment below: `W.ride(layer, jacket)`. With their own they sink into it as soon as an arm moves.
- A vertex may hang on as many joints as you like: the exporter fits the best four over frames of all clips (`export.four`), so layers stay together. Never cut weights yourself.
- Vests and tank tops: `W.trunk(vest, H)`, or their sides hang on the upper arms and fly up like wings. Look at every skin with raised arms too: `glide:1.0`, `victory:0.9`.
  A shirt below a loose vest: let it move with the vest and hollow it where it belongs to the trunk, not where it is near (sleeves touch the vest), see `skins/cps.py`.
- `make.py` repairs two things by itself: triangles on their backs (`ops.iron`) and charts that lie over themselves (`ops.unfold`, the log names the part). Faces that nobody can see
  under a layer go with `W.hollow(garment, layer)`.
- Jackets and coats creep up to the ears when both hands are at the chest: the solver lifts the shoulders with the hands. Keep elbows below 1.2 m and hands apart from each other.
- `lift` in roster.py is at least as thick as the sole (`thick` of `shoes`), or the figure stands in the ground.
- `folded` points have x >= 0. Use `fold=False` for one-sided things (straps, bags) and give their charts both sides.
- Options of a part travel through a JSON file: numbers, text, lists. No functions.
- `WARNING chart faults`: give the part more labels in `tidy`. `WARNING cracks`: change the number of triangles a little.
- There is no glass on skins: lenses, visors and goggles are opaque or left out. Loose tufts of a skin share one sheet, so one set of colours.
- Text and seams smaller than 3 mm vanish: a texel is about 1.1 mm (`density` 1). Faces have 2.0.
- Never start two Blender builds of the same skin, and one preview at a time.
