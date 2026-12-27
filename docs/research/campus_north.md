# Campus north: Huntington Avenue, Krentzman Quad and the north and east side

State of the campus: late December 2026. Building facts are in `buildings_north.json`; this file covers everything between the buildings.

**Frame.** All positions are game world metres as (x east, z south), origin 42.3390 N, 71.0885 W. The campus grid is turned: "up the hill toward Huntington" is roughly north-west (azimuth 330), and Huntington Avenue itself runs south-west to north-east. Basement levels are level 0, the entrance storey is level 1.
**Certainty.** (S) = from a published source or the official campus map, (A) = measured by me on the April 2025 state aerial photo or map outlines, (P) = read off photographs, (E) = my estimate. Colours are always approximate.
**Artworks.** Only position, size and kind of object are given, on purpose: an original piece of our own goes there.

## 1. What changed: build it like this

| Place | State today | Build |
|---|---|---|
| Matthews Arena, St Botolph St | **Nothing stands there.** Taken down from 25 Feb 2026 (planned end: April). Digging was then stopped by asbestos in the soil (reported Aug 2026); latest report of 12 Oct 2026 still describes the delay (S) | Empty lot of 11,042 m2, bare brown fill and gravel 0.6 to 1.6 m below the pavement, fence with screen fabric all round, silt socks, air monitors, closed pavement. No building, no crane (E). Centre (346, -237) |
| White Hall, Forsyth St at Huntington | Demolished Oct to Dec 2024 (S); site work with an excavator, trailers and hoarding in Aug to Dec 2026 (P) | Fenced gravel triangle, hoarding 2.4 m high (E), white trailers with black roofs, one excavator. About (-217, -113) |
| Snell Library | Renovation finished, all floors open (S) | Finished building, no scaffolding |
| Marino Center | Open; one shop on the Huntington front is empty since autumn 2026 (S) | One dark, papered shopfront at (-142, -124) |
| Churchill Hall | New dining tenants since Oct 2025 (S) | See JSON |
| Everything else in this area | Open (S) | Replacements for Mugar, Cullinane, Cabot, Forsyth, Lake/Holmes/Meserve/Nightingale and the garage are only plans |

## 2. Ground levels (from the 2 m ground grid, metres above sea level)

Krentzman Quad 4.1 to 4.3. Curry and Bullfinch Mall 1.3 to 2.1. Robinson Quad 2.2. Snell Library plaza 2.9, library door 3.6. Hayden, Churchill and Cabot side 3.0 to 3.5. Huntington Avenue pavement 3.4. Law school plaza 5.1. Matthews lot 1.7 at the time of the survey.
So the main quad stands about **2 m above** Curry, and a broad stair between Hayden/Richards and Curry makes up the difference: 11 to 12 risers from (11, -72) down to (14, -64), black rails left, right and centre (A, P). Its risers carry a printed graphic wrap (kind and place only). At the Curry awning the ground dips lowest.

**Heights in the JSON** (`height_m`) are the main roof above the ground at the main door. The city's own figures count from the lowest ground next to each building and are up to 3 m larger. Seen from the oval lawn the three halls stand 17.2 m (Richards), 18.7 m (Ell) and 17.4 m (Dodge) high, so Ell is a little taller than its neighbours.

### Traps
- **Curry has five public levels**, not four: Ground, First, Second, Third, Fourth. Ground is at the awning entrance, the big atrium starts on First. In the JSON these are levels 1 to 5.
- **Egan is taller than its front suggests:** three storeys at the door (about 17 m, E), then a set-back upper block with floor 4 and plant whose parapet is about 25 m above the plaza. It is set back on the NW side only.
- **Cabot and Barletta:** the map outline named Barletta Natatorium contains the pool (SW part) and the basketball hall (SE part). The outline named Cabot is the track hall and the lobby.
- **Cargill** shows only as a small pavilion on the map but runs under the whole plaza to a door on Forsyth Street.
- **Speare and both Stetsons** have four full storeys; the fifth row of windows belongs to a half-sunken lower level.
- **Speare's arcade**, after photographs on [the housing site](https://housing.northeastern.edu/speare-hall) and [schooldesigns.com](https://schooldesigns.com/Projects/northeastern-university-speare-commons-student-services-center): slender round arches of pale glazed brick with thin limestone rims, standing free in front of a wall of bronze glass. Towards the ball field seven arches reach over two storeys. Towards Speare Place eight lower ones over one storey, with steps up to the doors in two of them [E: their number, height and the steps].
- **Richards and Hayden** have a basement and floors 1 to 4 on the official map, and four rows of windows in photos. The 2013 master plan lists five storeys above ground, probably because it counts the raised lower level (my reading).
- **Gainsborough Garage** has its marked entrance on Gainsborough Street, the NE side.

## 3. Quads and open spaces

### Krentzman Quadrangle (the postcard view)
- Between Richards (SW side), Ell (SE side) and Dodge (NE side), open to Huntington on the NW.
- **Oval lawn** in the middle, 23 x 19 m, centre (17, -122), granite curb, red brick all round (A).
- **Sign wall** at (5, -144) facing the street: low curved red-brick wall with a granite cap lettered KRENTZMAN QUADRANGLE and bronze NORTHEASTERN UNIVERSITY letters; clipped evergreens at both ends; small lawn in front with a line of granite slabs set in the grass (P). Leave out the seal.
- Two granite-curbed beds with boulders, low shrubs and small free-form lawns, near (13, -102) and (37, -116). More lawn strips along Richards and Dodge.
- Pale stone terraces and granite stairs in front of all three halls: Ell 9 to 11 risers, Richards 8 to 10.
- Benches (black metal or wood slat) at (17, -137), (14, -136), (11, -135), (7, -132), (5, -130), (3, -128), (34, -139), (30, -119), (10, -109), (-7, -118) (S, OpenStreetMap).
- Black posts with acorn-shaped globes. A US flag flies on Ell's roof, not in the quad.
- December: bare trees, wreaths with red bows between the hall doors, dull green lawns.

### Bullfinch Mall
- Paved lane between Hayden/Richards and Curry/Ell, from the stair at (11, -72) down to the library plaza. Brick with granite edging, Curry's glass wall on one side, Hayden's strip windows on the other. Bike hoops along Hayden: (-7, -12) 30 spaces, (-13, -18) 8, (-19, -33) 6 (S).

### Snell Library Quad
- Circular plaza 21 m across, centre (25, 9): concentric rings with star-shaped wedges in tan and grey pavers, central disc of about 4.5 m radius (A). Kidney-shaped beds with granite curbs around it. Pink granite steps up to the library door at (29, 36).

### Robinson Quad
- Between Mugar, Robinson, Hurtig and Curry. Two rectangular lawns on either side of a round paved spot of 11 m at (132, -55), honey locust trees, benches, planting beds (A). Food trucks park here (S).

### Garden with the koi pond (behind Curry)
- Two linked pools along Curry's NE wall: north pool about 7 x 11 m around (107, -22), south pool about 5 x 14 m around (112, -6); brick footpath between them at (109, -16) (A). Boulders and flat stone slabs on the E edge, small waterfall, about a dozen koi, weeping trees, Adirondack chairs, fire pits (S, P). In December: thin ice at the edges is plausible (E).
- Lawn SE of the pools between (91, 8) and (121, 20), crossed by a curved grey path with brick edges from (86, 30) to (131, 10).

### Cabot forecourt and the garden between Hayden, Cabot and Churchill
- Trapezoid lawn in front of the Cabot doors: (-84, -101), (-64, -113), (-56, -93), (-74, -82), with young aspens, a honey locust and a redbud planted in 2026 (S).
- Garden toward Churchill: flagstones, boulders, rhododendrons, a curved wooden bench about 28 m long from (-27, -0) to (-55, 7).
- Churchill to Snell Engineering: serpentine grey-paver path 6 to 8 m wide from (-9, 38) to (-44, 56), six benches (A).

### Egan plaza
- Between Snell Engineering and Egan: red brick, a pale petal-shaped inlay about 9 m long at (-12, 94) beside the engineering door, steps with planted terraces down to Forsyth at (-77, 137), round fountain about 7 m across at (-79, 175), memorial wall at (-86, 154) (A, S).

### Speare Place and the Freshman Quad
- Star pattern of red brick and pale stone in front of Speare's arcade; curved low brick walls with granite caps. Small artificial-turf ball field, 20 x 16 m, at (-89, -170) with a tan path round it. Freshman Quad lawn at (-109, -233) with a winding brick path and a curved seat wall. Round drop-off at (-157, -293) with a footbridge to Hemenway Street. White timber pergolas at (-202, -217) (A, P).

### Law school plaza and Richardson Plaza
- Raised plaza (5.1 m) over Cargill with two sunken courtyards: (-202, 11) 28 x 14 m with birches, (-174, -5) 13 x 13 m. White steel cube frame (-167, 3), three flagpoles (-166, -10) (A).
- Richardson Plaza (-235, 30): pale concrete, turquoise and black cafe chairs, round stools, wooden loungers, one round red column (P).

## 4. Huntington Avenue

Section from the campus side: red-brick pavement 4 to 6 m with granite curb and street trees in square steel grates; red-painted bus lane with white markings; one or two traffic lanes; the Green Line in the middle; the same mirrored on the far side (P, widths E).
- **Green Line E branch:** two ballasted tracks in the median, black picket fence between them, overhead wire on poles, trolleys green and white. Low grey-paver platforms with a yellow tactile strip: inbound (-95, -113), outbound (-102, -121), at the Forsyth/Opera Place crossing. Curved shelters on red steel posts, black slatted benches (P). The tracks dive into a tunnel at the portal at (96, -221) (S, OpenStreetMap); beyond it the median is planted (A).
- **Lamps:** tall black davit street lamps with red banners reading NORTHEASTERN; twin-globe black lamps near Forsyth Street.
- **Order of fronts, SW to NE, campus side:** Cargill's low roof pavilion with its banded sign wall, Stearns, Knowles, the raised law school plaza, Forsyth Street, the big windows of Cabot, its forecourt, Richards end wall, Krentzman Quad, Dodge end wall, YMCA. Far side, SW to NE: the White Hall lot, Forsyth Street, Marino with its glass corner, the end walls of Speare behind an iron fence, then five-storey row houses.
- The curved stone sign wall and white umbrellas at Marino's corner, (-164, -108), mark the Forsyth crossing.

## 5. Artworks and landmarks: position, size, kind

| Position | Size | Kind |
|---|---|---|
| Ell Hall lobby, centre | about life size on a 1 m plinth (E) | bronze statue (dog), black marble plinth |
| Curry 2nd-floor balcony | life size (E) | statue (dog) |
| (-24, -8) garden by Cabot | about life size (E) | bronze standing figure on a small slab |
| (-139, 58) at Dockser | 4.9 m high (S) | metal sculpture |
| about (116, 11), off Curry's E corner (position probable, E) | 2.4 m across (S) | water sculpture in a round basin of about 4.5 m |
| (113, 25) and (79, 29), lawn behind Curry | 1.5 to 2.5 m (E) | metal sculptures on small bases |
| Lawn behind Curry | 1.5 to 2.5 m (E) | two more sculptures |
| (-221, -12) law school | group about 10 m long (E) | seating sculpture in several parts |
| (-182, -187) near Marino/Forsyth | 2 to 3 m (E) | sculpture |
| (-12, 98) Egan plaza | small (E) | memorial stone or plaque |
| (-86, 154) Forsyth side of Egan | wall about 10 m (E) | veterans memorial |
| (147, 14) stair wall of the rail footbridge | about 12 x 4 m (E) | mural |
| (-260, -4) Stearns, Huntington side | 3 to 4 storeys high (E) | mural |
| Meserve end wall on Leon Street | about 4 storeys (E) | mural |
| (-103, 92) Latinx Center | three walls of about 12 x 7 m (A) | mural |
| (-259, -113) day-care playground wall | about 20 x 3 m (E) | mural |
| Huntington side of the White Hall lot | about 40 x 2.4 m (E) | printed vinyl panel on the hoarding |
| Snell Engineering interior, East Village lobby, Dodge conference room, Curry game room | one wall each | murals |
| (-226, 25), (-245, 20), (-238, 16), (-271, 3), (-194, 49), (217, -179), (294, -157) | 1 to 3 m each (E) | small stencil pieces at street level |

Not confirmed: a clock on a tall post in or near Krentzman Quad (mentioned in 2008). Leave it out.

## 6. Street furniture

- **Paving:** red clay-tone brick pavers 197 x 89 mm in running bond or herringbone, granite edging; grey pavers on the winding paths; concrete only at service lanes (S, P).
- **Bins:** grey-green double recycling and litter boxes 0.50 x 0.55 x 1.20 m (S); black slatted round bins at the halls.
- **Bikes:** stainless hoops 0.82 x 0.91 m (S). Big covered racks under the library arcade: (23, 83) 54 spaces, (21, 66) 56, (18, 79) 27, (10, 49) 22. Others: (-42, -72), (-30, -54) by Hayden; (-49, -57), (-55, -69) Cabot; (-58, 6) Churchill; (65, -106) Dodge; (-180, -132), (-205, -93), (-213, -96) Marino; (-149, 21), (-188, -3) law; (-196, -210), (-127, -193), (-92, -211) dorms. Bluebikes docks (15 each): (-178, -117) and (-138, -313). Repair stand (166, -173) (S).
- **Blue-light emergency phones:** (28, -57), (32, -97), (-56, -56), (28, 36), (-118, 33), (7, 127), (-104, -201), (-199, -214), (-18, -306), (151, -145), (253, -178), (-119, 114), (-202, 108), and one free-standing at (-175, -38) (S).
- **Loading and parking:** Mugar yard (82, -59), Hurtig yard (185, -55), Robinson lane (171, -14), North Lot (-126, -324) (S).
- **Trees:** honey locust, ginkgo, dawn redwood, Scots pine, river birch, paperbark maple, southern magnolia (evergreen), swamp white oak and tupelo on Forsyth, Himalayan pine at Stetson West (S). In late December only the pines, cypresses, magnolias, hollies and rhododendrons are green.

## 7. Tunnels

One connected network, 1,550 m2 of corridors, joining **exactly 11 buildings**: Dodge, Mugar, Ell, Curry, Richards, Hayden, Cabot/Barletta, Churchill, Forsyth Building, Snell Library, Snell Engineering (S). Robinson, Hurtig, Cullinane, Egan and Dana are NOT on it.

Node points, for a buildable graph (S: official map lines, positions A):
- J1 (68, -102) under the Dodge/Mugar/Ell passage. Arms: Dodge (63, -126), Mugar (92, -101).
- J1 to J2 Ell (19, -76). J2 to Curry: under the auditorium to (48, -23), then along Curry to its NE doors (80, -48).
- J2 to J3 Richards/Hayden link (-2, -64). J3 to Richards, to Cabot/Barletta (-59, -41), and lengthwise under Hayden to J4 (-15, -10).
- J4 to Snell Library at stair 2 (8, 49). J4 along Churchill (doors (-31, 6) and (-51, 16)) to J5 (-61, 40).
- J5 to Forsyth Building (-73, 44) and to Snell Engineering (-22, 92).

Look: corridors 2.4 to 3 m wide and about 2.4 m high (E), white walls, white-painted pipes and linear LED lights overhead, long rows of grey-white metal lockers (1,286 in all), grey steel double doors, short ramps where levels meet. Floors: polished tan concrete (#9A8768) under Ell, Richards and Hayden; chequered vinyl tile in cream, burgundy, mustard and navy near the library; charcoal carpet planks near Curry. Full-height colour panels with white two-letter codes in circles and arrows point the way: EL red #D7263D, HA teal #0F9A9E, SL royal blue #1B3FBF, map panels sky blue #1F8FD6, lime #B4CF1E accents. The usual way in is beside the bookstore entrance between Curry and Ell.

## 8. "That is exactly it": details a student would check

1. Pale glazed brick with full-height window strips on Ell, Dodge and Richards, and window air conditioners stuck in Hayden and Hurtig.
2. The dog statue on its marble cube in Ell's stone lobby, up the steps behind the front doors.
3. The step down from the quad to Curry, and the wrapped stair beside it.
4. Curry's Indoor Quad: the sunken lounge with full tables, white waffle ceiling, red accents, balconies on three sides.
5. Everybody cutting through Curry and the tunnels in winter; lockers and coloured letter codes.
6. The library's blank corner tower, arcade full of bikes and the blue curved coffee counter.
7. Treadmills in a row behind Marino's curved glass, looking at the trolley stop.
8. Green and white trolleys grinding out of the portal in the middle of Huntington, red bus lanes on both sides.
9. Cabot's huge rust-brown factory windows with white arches behind them.
10. The koi pond, boulders and Adirondack chairs behind Curry.
11. Mugar's roof: a jungle of silver pipes and fans seen from Ell.
12. The gap where Matthews Arena stood, with fences and the view opened up to Massachusetts Avenue.
13. The hoarding and trailers where White Hall was, opposite Marino.
14. Wreaths with red bows on the halls, strings of light by Curry, worn red brick everywhere.
15. The dark, empty shopfront next to Tatte where the taqueria used to be.

## 9. Weak spots

- Hurtig, Robinson, Dana, Holmes, Nightingale, Cushing, Light, Smith, Kennedy, Melvin and Hastings: outside details partly estimated, interiors generic.
- Upper-floor layouts of all academic halls are generic (central corridor); only named rooms are sourced.
- Sizes of artworks marked (E).
- Whether digging on the Matthews lot has restarted since October 2026.

Sources: official campus map (experience.arcgis.com/experience/b24181de18b74d20a369865de2a44ef3), MassGIS 2025 aerial photos, OpenStreetMap, City of Boston building heights, Institutional Master Plan 2013 to 2023, publicart.northeastern.edu, pref.northeastern.edu design guidelines, news.northeastern.edu, huntnewsnu.com, eventvenues.sites.northeastern.edu, Wikimedia Commons photographs. Page addresses are listed per building in the JSON.
