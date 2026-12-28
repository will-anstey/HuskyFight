# Places on the campus that look good

Camera positions found by a location scout on 28 December 2026, every one looked at in a picture unless it says *not seen yet* or *calculated*. Written as in shot files:
`at [x, y, z]`, `look [yaw, pitch]`, `fov`. People outside `[x, z]`, inside `[x, y, z]`. Snow on the ground 1, day 358, the clouds given. The names (`s09_husky`) are those of the shots in
`example-45s.md`. The film finally used other cameras for some of them, those stand in the table there.

The campus may have changed since: check a place with `ask ground`, `free` and `sight` before you build a shot on it.

Contents: sun and moon, outside (opening, trains, storm, night, duel, ending), roll call inside, flight through the buildings.

## Sun and moon, worth more than any lamp

| hour | sun from (yaw) | height | what it does |
|---|---|---|---|
| 7.4 | 124 | 1 | pink sky, no direct light on the ground yet |
| 8.6 | 137 | 11 | **shines through the gap between Dodge and Ell Hall right into Krentzman Quad**, beams in the haze |
| 9.4 to 9.9 | 147 to 154 | 17 to 19 | stands exactly above Ell Hall, seen from Huntington Avenue: back light on the axis of the quad |
| 15.0 | 225 | 10 | quad already in shade, only the side of Huntington Avenue is lit |
| 15.5 | 230 | 6 | sun low above Huntington Avenue |
| **16.0** | **236** | **2** | **the sun sets at the end of Huntington Avenue, 5 degrees left of where the rails meet: the Green Line runs at yaw 242** |
| 16.1 to 16.3 | 237 | below | whole sky orange and pink above the rails |
| 16.2 to 16.8 | moon from 56 to 62, 4 to 10 high | | full moon rises over Back Bay, in the north-east |
| 21.5 | moon from 108, 58 high | | too high to be in the picture |

Look towards the sun (yaw as in the table) and people get a rim of light. Look away from it and everything goes flat.
Haze is strong within 15 degrees of the sun and gives real beams between houses. From the air it eats the skyline: keep the sun at the side.

## Outside

### s01_campus, the airship slides in front of the skyline
- `keys: [{ t: 0, at: [-60, 100, 440], look: [16, -3] }, { t: 2.8125, at: [-57.7, 100, 431.9], look: [16, -3] }]`, fov 40, hour 8.8, clouds 0.25.
  `ship: { from: [-119.5, 106, 313.7], to: [372.9, 106, 400.5], speed: 24, t: 0 }`. **The best picture of the opening.**
- The ship says HUSKYFIGHT in red on its side. Its nose enters at the left at 0.0, the word is complete at 2.2, all of it is in the picture at 2.8, in front of a blue sky. Prudential and Hancock
  tower in the middle, EXP as a dark anchor at the lower right, Egan's round drum, Arc Bridge and the open cut of the railway below. Light from behind right, long blue shadows.
- Calm area for the caption: lower left, or the sky at the upper right.
- Closer ship: camera `[-40, 150, 430]`, `look [14, -9]`, ship from [-99.3, 149, 320.4] to [385.9, 149, 441.4], speed 24. Do not look towards the sun from the air: haze eats the campus.

### s03_deck, s05_jump, on the airship
- **The zero point of the airship is the floor of its deck, 0.0 high, not the middle of the hull.** People stand at `[right, 0, forward]`, right -1.6 to 1.6, forward -5.2 to 5.2. Hull starts 3 m above, nose 27 m in front, tail 34 m behind.
- Course for the best background: the one of s01, `from: [-60, 135, 330]` towards yaw 100. The skyline is then on the left of the ship, the sun behind the right side and on all faces at the right rail.
- **Along the rail**: `on: "airship"`, `at [3.4, 1.1, 5.4]`, `look [0.4, 1.5, -2]`, fov 50, hour 9. All 13 at the right rail (right 1.35 and 1.1 in turns, forward -4.9 to 4.9, 0.82 m apart, yaw 90), warm faces, red and white canvas, propeller behind.
- **Through the middle**: `at [0.1, 1.7, -5.3]`, `look [0.6, 1.3, 4]`, fov 60. Lights on a string, ship's wheel and bell at the front, long shadows on golden planks. Move forward along the backs or let them turn round.
- In the way: engines on both sides, about right 3.3 to 5.5, forward -4 to 0. No camera there. The rail is open at forward 0 to 1.7, arrows on the floor show it: jump there.
- **Jump**: `at [8.2, -3.2, 2.2]`, `look [1.6, 1.6, 0.6]`, fov 60, hour 9.6. From below: hull as a white roof, deck like a boat, the Husky with spread arms at [3.2, 0.3, 1] in front of it, the others at the rail. Then the camera lets them fall past.

### s06_dive, what lies below
- **Over the landmarks**: `at [40, 210, 260]`, `look [10, -60]`, fov 60, hour 10, clouds 0.25. EXP, ISEC, Arc Bridge and the railway cut all in the middle, snow and long shadows. The best ground on campus, everything else is white roofs.
- **With depth**: `at [-120, 200, 330]`, `look [40, -42]`, fov 60. The railway leads from the lower edge to the horizon.
- Weak: straight down over the quad or Snell (flat white boxes). Dark clothes read best against the snow; the Husky's red shirt is perfect.

### s07_gliders, two canyons
- **A, between EXP and ISEC** (first choice): `at [150, 26, 230]`, `look [318, -8]`, fov 60, hour 10. White slats left, the wooden drum of ISEC right, plaza below, Arc Bridge ahead.
  Free line for gliders and camera: [165, 34, 247] - [142, 23, 221] - [128, 12, 204] - [122, 5, 190], 19 m of room to EXP, 28 m to ISEC. It ends at the landing of s08.
- **B, along the railway to the Arc Bridge**: `at [112, 22, 66]`, `look [220, -8]`, fov 60. ISEC left, EXP behind, Snell Engineering right, an orange train below. Line: [90, 17, 92] - [70, 13, 114] - [52, 11, 136], 20 m of room at both sides. Stay above 9 m at the bridge.
  `train: { line: "orange", at: [61, 118] }`.
- Weak: over the brick blocks at Huntington Avenue.

### s08_landing, plaza in front of ISEC
Sun on the snow from 9.8 to 10.5 for x 110 to 135, z 177 to 186.
- **Along the glass**: `at [110.5, 0.5, 172.5]`, `look [98, 14]`, fov 55, hour 10.1. Glass front left with the café behind, sun from the right, wide snow. Touches down at about [116, 173.6], comes from the right, from [124, 186].
- **With both landmarks**: `at [132, 0.5, 187]`, `look [300, 14]`, fov 55. EXP, a snowy fir tree, ISEC and the campus map. Light from the front, less drama.
- In the way: bare tree at about [122.5, 179.2], map post at [127, 180], picnic tables at [130, 186].

### s08_loot, first find in the café behind that glass
- **`at [126.6, 0.7, 168.2]`, `look [172, 8]`, fov 55, hour 10.1.** Catalyst Coffee, ground floor of ISEC, floor at y 0.15. Sun through the whole glass front, long bars of light run over the terrazzo to the lens, wooden ceiling. A wall is 0.2 m behind the lens: move only forward.
  `containers: [{ kind: "crate", at: [126.4, 0.15, 171.6], yaw: 0, opens: 0.3 }]`: the supply drop brings its own golden beam. The Husky behind it at [127.2, 0.15, 172.2], faces the lens (yaw 350), the sun makes a rim round the ears.
- From the side: `at [134, 0.7, 171.2]`, `look [258, 6]`, fov 55, crate at [130.6, 0.15, 171.4]. Colourful wall at the right.
- The way in: glass double door at [110.5, 0.15, 167.1], or right through a pane (`glass` at [127.2, 1.3, 175.4]). So landing, door and find are one place and one light.

### s09_husky, Krentzman Quad
At 15.4 to 16.1 the quad itself lies in the shadow of Richards Hall; the sun reaches only the strip along Huntington Avenue. Use the low sun of the morning, it is just as golden and nobody can tell.
- **A, over the wall** (first choice): `at [4.0, 0.3, -150.6]`, `look [152, 10]`, fov 45, hour 9.9, clouds 0.25.
  The brick wall NORTHEASTERN UNIVERSITY fills the width, Ell Hall with the same words, flag and sun stand above it. The wall is 7.2 m long from [4.1, -142.6] to [10.5, -146.0], top at y 1.23.
  Husky comes from behind, from about [9.5, -140], jumps over the middle of the wall [7.3, -144.3] and lands at [5.4, -148.2], right in front of the lens. Head stands in the sky, sun behind it.
  Free: 7 m between camera and wall. Move: push in 1 m or drop back with the landing. The front of the wall is in shade, which makes the jumper read.
- **B, through the gap**: `at [3, 0.6, -172]`, `look [147, 7]`, fov 35, hour 9.0. (fence of the tunnel at the left edge: turn to 150 or crop). Closer: `at [6.6, 0.3, -161.6]`, `look [140, 8]`, fov 42, hour 8.6.
  Sun beams between Dodge and Ell. The Husky runs down the strip of light from [12, -155] to [8, -160]. Lit there from 8.5 to 8.7 and again from 9.1.
  In the way: lamp post at [10.8, -158.6], stone bench at [11, -155], chairs at [7, -153.5] and [8, -151].
- **C, true golden hour**: `at [-8, 0.7, -160]`, `look [228, 5]`, fov 45, hour 15.3. Sun, rails and wires, Richards Hall in blue. Strongest light of all, but it is the avenue, not the quad. Sun on the ground at [-10, -160] from 15.2 to 15.6.

### s13_aoun, in front of Ell Hall
- `at [12, 0.9, -128]`, `look [150, 10]`, fov 40, hour 16.75, clouds 0.5, snowfall 0.5.
- Dead centre: NORTHEASTERN UNIVERSITY above, three doors lit from lamps, the bronze husky in the middle door, violet sky, warm windows. As dignified as it gets. He stands on the axis, 4 to 6 m from the lens: about [14.4, -124] to [15.4, -122], faces the camera (yaw 330), hands still; the others rush past left and right.
- In the way: cream chair at [17.4, -124.4] (in the picture at the left edge), more chairs round [10, -126].

### s21_train, the train as a curtain
Light: 16.2 to 16.3, clouds 0.3. The sun is just gone, clouds glow red, snow turns violet, windows and headlights are on. After 16.4 only violet is left.
**Actors by the rules (`at`) who stand on a track are really run over: only their loot stays. Put them beside the track or move them by keys.**
- **A, the tram uncovers Krentzman Quad**: camera from `[-13.6, 0.7, -168.2]` to `[-13, 0.7, -167.6]`, `look [146, 7]`, fov 50, hour 16.2. `train: { line: "green", at: [-12.5, -165.2], t: -4.12 }`.
  A wall of green fills the frame, at 0.0 to 0.25 its end sweeps out to the right and uncovers the fight, the wall NORTHEASTERN UNIVERSITY and Ell Hall under red clouds. For the sweep on another beat change `t` by the same amount.
  Fighters: [-10.6, -161.4] is on the second track (only by keys), [-6, -160.2] is beyond it and safe. Bring them close, they are the point.
- **B, train beside us, Arc Bridge and EXP ahead**: in the cut, camera from `[-37.5, -2.6, 220]` to `[-35.9, -2.5, 218.2]`, `look [42, 7]`, fov 45, hour 16.25. `train: { line: "orange", at: [-33.4, 207.7], t: 0.1 }`. **The strongest one.**
  Headlights flood the wall, the front shoots past on the left at 0.3 and the cars keep running to the end. Lit windows of EXP and ISEC at the right, bridge in the middle. Fighters in front of us at [-34.6, 215.3] and [-29.5, 212.5], ground at y -3.3.
- **C, the other way, into the glow**: camera `[7.2, -2.7, 171.5]` to `[5.5, -2.6, 173.3]`, `look [228, 6]`, fov 50, hour 16.2. `train: { line: "orange", at: [10, 173.9], t: 0.1 }`. With the loop of the ramp above it: `at [40.5, -2.6, 136.9]`, `look [224, 6]`, fov 45, hour 16.35, `train: { line: "orange", at: [34.4, 147.5], t: 0 }`.
- The cut: ground -3.3. Track to Forest Hills (away to the south-west) through [46, 128], [20, 153], [-6, 178], [-31, 204]; track to Oak Grove through [49, 131], [25, 158], [1, 184], [-24, 211]. Between them a clean snowy strip, 3 m wide at the Arc Bridge and 6 m at Ruggles: room for people and camera.
  A grey wall 4 to 8 m high stands on the north-west side. Do not look straight at it (yaw 250 to 330), it is empty.
- Orange: 6 cars, 15 m/s, 8.4 s to pass. For the end of a train at time x write `t: x - 8.36`.
- Every Orange train says FOREST HILLS and every tram HEATH STREET, also those that go the other way. Only somebody from Boston will notice; B and the end of A are right.

### s22_track, MIND THE TRAINS
- **`at [-9, 0.5, -162.1]` to `[-10.2, 0.5, -161.5]`, `look [242, 6]`, fov 30, hour 16.15, clouds 0.3. One of the best pictures of the campus.**
  Somebody dances between the rails at [-16.5, -158.4] (keys, `emote: "dance"`, yaw 62), orange sky, wires, signals, and behind them the tram comes nearer: `train: { line: "green", at: [-45, -144.6], t: 0 }`. It is 32 m behind them at 0 and 17 m at the end of the bar.
- Without the tram and wider: `at [-16, 0.5, -163]`, `look [236, 5]`, fov 35, hour 16.1.
- Rails run at yaw 242. Track with trains towards this camera (to Medford/Tufts): [-3, -165], [-16.5, -158.4], [-36, -149]. The other one: [21, -183], [-11, -166], [-43, -149], [-74, -132]. Two cars, 11 m/s, 4.3 s to pass.

### s23_storm, OUTRUN THE NOR'EASTER
**The storm is a wall 180 m high, and it only looks like one in clear air.** With clouds 0.9 and snowfall 0.8 at 16.7 it is just violet haze, tried in five places. Use hour 16.05 to 16.2, clouds 0.45, snowfall 0.1, a big circle (radius 600) and 130 to 400 m between lens and wall: then the last sun sets it on fire, orange at 16.05, red at 16.2. That also joins the light of the trains. It is brightest when the camera looks away from the sun (yaw 0 to 130).
The wall moves with the radius: `radius: [[0, 600], [1.4, 575]]`.
- **A, the pack on the Arc Bridge** (first choice): `at [27, 6.4, 133.6]`, `look [128, 9]`, fov 55, hour 16.1. `storm: { center: [-288.2, -112.7], radius: 600 }` (wall 200 m away).
  Rust-red steel fins with a line of light, ISEC left, EXP in the middle, burning sky. They run towards the lens over the snowy deck, from [42, 4.85, 145.5] to [27, 4.85, 133.6]; height of the deck 4.84 to 4.92, 6.5 m between the rails, axis at yaw 128 through [34, 139.5], [44.5, 148] and [53, 155]. Give all three numbers.
- **B, Boston is gone**: `at [-60, 95, 440]`, `look [16, -2]`, fov 40, hour 16.05. `storm: { center: [-109.6, 613], radius: 600 }`. **The same camera as the opening, only that the skyline has been swallowed.** Works in half a second, no people needed. Best as the first half bar, then A.
- C, Huntington Avenue: `at [-58, 0.7, -140.5]`, `look [62, 13]`, fov 55, hour 16.1. `storm: { center: [-384.7, 33.2], radius: 600 }`. The only one from the ground that shows the upper edge of the wall. They run between the rails, red light on brick.
- Centennial Common: open lawn and lamps, but houses hide the wall. Only for thick snowfall: `at [-128, 1.8, 236]`, `look [314, 3.4]`, fov 45, hour 16.75, clouds 0.9, snowfall 0.8.

### s24_glass, the café front of ISEC
- **From inside**: `at [128.5, 0.5, 169.9]`, `look [175, 13]`, fov 58, hour 16.1, clouds 0.45, snowfall 0.1. `storm: { center: [91, -258.5], radius: 600 }`. Red storm behind six panes, warm room, the hero comes through feet first.
  `glass: [{ t: 0, at: [128.78, 1.31, 175.5], radius: 1.6, towards: [-0.4, 0.6, -6] }]`. Flight by keys, `mode: "airborne"`: [129, 0.2, 178.7] at t -0.35 to [128.6, 0.3, 172.9] at 0.45. Between tables and column the way is free. Shards hang in the air for about 0.4 s: slow motion from 0.1 on.
- **From outside**: `at [112, 0.7, 178]`, `look [38, 9]`, fov 50. Warm light behind the shards, violet snow. Pane [118, 1.3, 172.2], towards [2.5, 0.6, -5.4].
- Weak: Marino (chairs in front, awnings), Curry (glass office), inner glass of ISEC.

### s25_night, Arc Bridge
- **`at [27, 6.2, 133.6]`, `look [128, 6]`, fov 50, hour 21.5, clouds 0.4, snowfall 0.35.**. Glowing fins, EXP and ISEC with all windows lit, one straight line for tracers both ways. Fighters at [31, 4.88, 137.6] and [44, 4.82, 147.4]; more people as far as [56, 4.7, 157].
- The other way: `at [59, 6, 159.2]`, `look [312, 6]`. Good for the answer shot, the houses behind are plain.
- **Ruggles**, main hall: `at [-47.9, 5.55, 296.6]`, `look [341, 2.5]`, fov 50. Vaulted roof with coloured slats, brick floor at y 3.75, columns as cover. Wide and dry, nice for a crowd.

### s26, one beat each
- **Icicle, from a roof**: Snell Engineering, right above the bridge of s25. *Calculated, sight lines checked, not seen yet.* Camera behind the shoulder `at [35.5, 20.9, 113.7]`, `look [168, -18]`, fov 45, hour 21.5. The sniper stands at the parapet at [35, 18.25, 116.8] and looks down to [42, 6, 146]: 32 m, nothing in between. He is at the right edge (x 0.8), the glowing bridge runs through the middle, the lit front of EXP fills the top. So the shot answers s25.
- For the others the wall of fins on the Arc Bridge is the best background at night: rust red, lit from below, close, no clutter. The wall stands on the south-west side: camera `at [36.5, 5.5, 140.4]` at the low rail, `look [218, 6]`, fov 45, actor at [34.4, 4.92, 143.1], 3.5 m away, the fins 3 m behind (*calculated, not seen yet*).

### s27, s28, the duel
Low lens (0.45 m), fov 40, hour 21.5, clouds 0.5, snowfall 0.45.
- **Husky, Krentzman Quad**: `at [6.4, 0.45, -153.6]`, `look [150, 14]`. Ell Hall sinks into the storm, lamps glow in the haze, NORTHEASTERN on the wall at the right. In that picture a cream chair stands in front of the legs. Better by calculation, *not seen yet*: `at [5.6, 0.45, -150.2]`, same look, Husky at [7, -147.8], 3 m between the lens and him, nothing in the way, the brick wall 3 m behind him.
- **Hockey player, looking back**: seen from `at [3, 0.45, -163.4]`, `look [330, 14]`, standing at [1.5, -166]. A lit tram passes right behind the shoulder: `train: { line: "green", at: [1.5, -172.6] }`, the far track, heading left. Big, close, very Boston.
  But [1.5, -166] is only 1.3 m from the middle of the near track, a tram there would hit him. Use `at [4.1, 0.45, -162.4]` and [2.6, -165] (2.7 m from it; same picture, calculated).
  Then both stand 18 m apart with free sight; he looks at yaw 166, the Husky at 346, so the puck of s28 can fly from one picture into the other.
- Other place, ISEC plaza: `at [121.9, 0.45, 187]`, `look [38, 15]`, Husky at [123.9, 184.9]. Glass, lamps, more colour, less storm.
- All three pictures were taken with the last circle of the storm round the duel: `storm: { center: [4.5, -158], radius: 27 }` in the quad, `center: [118, 187]` at ISEC. That is where the thick haze comes from.
  **Small storm circles at night are allowed, and ISEC towards EXP is a normal view** (tested).

### s29_howl, s31_group: first light (7.4), the brick wall of the quad
One place for the whole ending: the wall NORTHEASTERN UNIVERSITY in front of Ell Hall (same words on both, flag above), see s09_husky, A. It is 7.2 m long, 1.4 m high (top at y 1.23) and 0.65 m deep on top: a podium.
*Both cameras are calculated and checked for free sight; the wall was seen at 9.9, the light of 7.4 only in the other direction ( pink and red clouds, violet snow, lamps on).*
- **Howl**: the Husky stands on the middle of the wall at [7.3, 1.23, -144.3], faces 332. `at [5.2, 0.1, -148.2]`, `look [152, 20]`, fov 50, hour 7.4, clouds 0.3. Head at y 0.25 of the picture against the sky, the letters under his feet at 0.75. Confetti from the wall upwards.
- **Group like a class photo**: `at [3.1, 0.9, -152.2]`, `look [152, 11]`, fov 40. Seven stand on the wall, from [4.8, 1.23, -143] to [9.8, 1.23, -145.6], 0.95 m apart, the Husky in the middle; six in front of it, from [4.5, -0.18, -144] to [9.1, -0.16, -146.5]. All face 332. Heads at y 0.46 and 0.66, x 0.24 to 0.76. The upper 40 % is sky and the roof of Ell Hall: room for the words. The front row hides the letters of the wall, those on Ell Hall stay readable.
- Plain alternative: two rows in front of the doors of Ell Hall, `at [12, 1, -133]`, `look [150, 9]`, fov 40, seven at 10.6 m (from [19.6, -125.2] to [15, -122.5]), six at 9.5 m (from [18.8, -126] to [14.7, -123.6]), all facing 330. Chair at [11.7, -128.1].

## Roll call, inside

### s10_hockey, Matthews Arena
- **`at [337.5, -2.0, -243.5]`, `look [313, 15]`, fov 50** (ice at y -2.26, so the lens is 26 cm above it; the picture was taken at -2.08). Video board HUSKIES 3 VISITORS 2 with NOR'EASTER WARNING on top, NORTHEASTERN UNIVERSITY on the balcony, red seats, the star of centre ice.
  He stops at [335.4, -2.26, -247.4] (4.3 m away): head ends just below the board. Skates in from the right, from [344, -2.26, -254], stops across the view, ice flies at the lens.
- More slant: `at [344, -2.05, -250]`, `look [282, 12]`, fov 40. The balcony rises to the right like the lean of the logo.
- Light is even and a little flat: give him a rim light from behind above, cold white. Ice free from boards to boards, 60 x 27 m, long axis at yaw 42. Goals at [317, -229] and [354, -270].

### s11_cos, ISEC atrium
- **`at [135.4, 0.5, 154.2]`, `look [266, 20]`, fov 48.**. The stair runs straight at the lens, the white spiral turns above it. Runs down the first flight, stands on a step at [128, 1.54, 154.8] or on the floor at [131.6, 0.15, 154.5]. Head on the axis at x 0.49 of the picture: made for half a split screen.
- Wider and wilder, camera under the stair: `at [132.6, 0.6, 158.4]`, `look [300, 25]`, fov 60.
- In the way: planter at [134.6, 151.8] (keep right of it), green sofa at [133.5, 157.3].
- Looking down the whole spiral: `at [132.5, 24.4, 156.5]`, `look [275, -50]`, fov 65. Superb for a fall or for the flight.

### s11_coe, EXP: take the robotics high bay, not the makerspace
Makerspace 209 is a field of table legs and red stools at eye height, weak. The high bay on level 1 has a yellow bridge crane that says 12 TON, robot arms, a rover and robot dogs. LOAD BEARING under a 12 ton crane needs no explanation.
- **`at [95, 0.5, 214.5]`, `look [232, 16]`, fov 50.**. Two yellow rails run together, the hook hangs in the middle, rover at the left. Stands at [92.6, 0.15, 216.4], 3 to 4 m away, hook above the head.
- `at [98.5, 0.45, 221.5]`, `look [265, 18]`, fov 50: more depth, robot dog and arms. `at [79, 0.5, 232.5]`, `look [50, 14]`, fov 40: 12 TON readable in the centre, but a cart stands where the person would have to be. Only as an empty picture or for a camera that flies through.

### s12_khoury, West Village H: server room or atrium, not a computer lab
The labs all show the same slide on every screen and look like an office.
- **Server Room 422**: `at [-331.5, 13.3, 68.5]`, `look [20, 4]`, fov 50. Racks with lights and coloured cables run to a white wall, perfect vanishing point. Stands or runs at [-330.6, 12.4, 65.9]. Aisle is 1.3 m wide and 6 m long, only forwards and backwards. Turn the light down (exposure 0.8) and give green or violet rim light from behind.
- **Atrium**: `at [-313, 1.2, 57]`, `look [320, 12]`, fov 55, hour 16.6. Only seen at 16.6; at 15.5 to 16 the windows are brighter. Net of glowing balls like a graph, violet windows, oak stair at the right. Stands on the stair's foot about [-315.5, 0.3, 53].

### s12_bouve, Marino
- **Courts**: `at [-166, 5.4, -160]`, `look [20, 14]`, fov 55 (seen at 16.6). Red key and hoop in front of blue windows, maple floor. Stands at [-165, 4.9, -163.5]; free floor all round, 10 m and more, so somebody can slide or jump.
- **Atrium**: `at [-153.5, 5.6, -129]`, `look [215, 14]`, fov 60. White curved balcony with treadmills, violet glass front. Nice, but people can only stand behind the rail.

### s14_cssh, Snell Library, stacks in the lower level
- **`at [50, -2.9, 91.6]`, `look [152, 8]`, fov 60.**. Coloured spines left and right, more shelves at the end. Stands at [51.5, -3.4, 93.8], the exact middle of the aisle (0.6 m to the shelves), lens better at [50.1, -2.9, 91.6]. Aisle 1.2 m wide, 3 m long, opens into the main aisle (yaw 61). Dark corners: put a warm lamp behind them.
- Do not use the ground floor for a portrait: low ceiling, posts, tables.

### s14_camd, Ryder Hall, Drawing Studio 160
- **`at [-171.5, 1.6, 287]`, `look [45, 6]`, fov 55, hour 15.5.**. Ring of easels round a wooden stand, low sun paints the window on the back wall. FINAL CRIT: stands on the stand [-166.5, 1.26, 282.9], easels all round like a jury.
- The gallery next to the lobby is a white corridor with benches, weak.

### s15_dmsb, elevator in ISEC, not Dodge
- **`at [125.5, 1.3, 153.5]`, `look [195, 8]`, fov 45.**. Charcoal wall with ELEVATORS 1 a metre high, wood ceiling, two doors. Elevator B: `lifts: [{ at: [121.2, 0.15, 161.4], opens: 0.3 }]`, doors face yaw 20. Steps out to [122.1, 0.15, 159]. The empty wall at the left is made for the name.
- The game draws cabin and doors only while it runs, hf-view shows the bare shaft. Look at the first take with that in mind.
- Dodge Hall's elevator opens into a corridor 2.5 m wide with a wall in front: no room for a camera.

### s15_cps, Stetson East
- **`at [-137.5, 1.6, -262.5]`, `look [318, 8]`, fov 50.**. The round counter under its blue disc looks like a landed saucer, black stripes in the floor lead to it. Stands at [-140.5, 1.0, -265.8] on the tiles, 4 m from the lens, or slides over the counter (centre [-143.2, -270], radius 3.2 m, top at about y 2.0).

### s16_law, Dockser, Moot Courtroom 160
- **`at [-157.6, 1.5, 41]`, `look [331, 6]`, fov 50.**. Between the benches of the public, gold scales in the middle of the wall. Symmetrical, quiet, funny with a hockey stick. Stands at [-158.7, 0.9, 38.1] in the opening of the bar (0.6 m free all round; at [-159.4, 37.8] stands a table).
- **Halo** (*calculated, sight checked, not seen yet*): somebody at [-159.5, 0.9, 36.6] beside the lectern, `at [-157.26, 2.18, 39.92]`, `look [326, -1]`, fov 35. Lens, head and the gold scales lie on one line: the disc is 1.7 times as wide as the head and stands right behind it. Move only along this line (closer to or away from the head) or the halo slips.
- Lectern at [-160.3, 35.4], tables left and right of it. Flat office light: warm the back wall.

### s16_mills, a room with a view: West Village H, 16th floor
- **Bedroom 1602A**: `at [-294.8, 51.2, 17.2]`, `look [62, -2]`, fov 45, hour 16.6, clouds 0.1. Glass from floor to ceiling, Back Bay lit up in violet dusk, globe lamps mirrored in the pane, desk with a laptop at the right. The best room on campus.
  With somebody in it go back to `at [-297.3, 51, 18.4]` (free, 4.4 m away): stands at the window at [-293.2, 49.85, 16.9], half turned to us, half as high as the picture.
- International Village, Room 2211: `at [-38.5, 67.2, 421]`, `look [250, 0]`, fov 55, hour 15.5. Bed, desk, small window full of golden sky.
- The dorm rooms on floor 4 look at brick walls and have small windows. Weak.

## For the flight through the buildings
- Snell, main stair, hour 15.5: `at [30.4, 2.6, 65.6]`, `look [245, 10]`, fov 55. The low sun fills the whole stairwell with gold, the warmest light inside any building so far.
- ISEC seen from above, see s11_cos. EXP: hung stair with golden slats, `at [69, 4.6, 222]`, `look [345, 30]`, fov 60.
- Marino atrium from the desk: `at [-147, 1.0, -122]`, `look [275, 25]`, fov 60.
- Blackman Auditorium, hour 15.5: `at [54, 2, -54.5]`, `look [152, 8]`, fov 50 to the stage, and `at [57.5, 3.1, -46.8]`, `look [332, 8]`, fov 60 from the stage over all the seats. Warm wood, a strong symmetrical room.
