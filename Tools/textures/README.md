# Material library

Builds `Assets/materials/materials.json`, `Assets/materials/signs.json` and the textures in `Assets/textures`.

## Units

**Emission** is on the relative scale of `docs/ARCHITECTURE.md`, section 7: 1.0 is white paper in a normally lit room. Each value is multiplied by the colour of the lamp: light_panel 12, light_warm 8, led_blue and led_red 4, sign_exit 3, screen_on 1.5.

**Lengths** are metres. `tileSize` is the width and height of one repeat, for UVs in metres (flag `metricUV`). Materials without `tileSize` use UVs from 0 to 1.

**Colours** in the JSON are linear. `averageAlbedo` is measured on the compressed texture and multiplied by `baseColor`; cut-outs count only their covered part.

## Conventions

- v = 0 is the top of the image. On a wall u runs to the side and v decreases going up.
- Wood grain runs along v, brushed metal along u, courses of brick and paving along u.
- Normal map: x in red, y in green (+y up), blue is constant, the shader rebuilds z. Height is in alpha: 1 is the highest point, 0 the lowest. `heightScale` is the distance between them in metres. Sets without height have alpha 1 and no `heightScale`.
- ORM: occlusion, roughness, metalness. Detail that the normal map loses in its smaller mips comes back as roughness.
- Mips are made in linear light. Those of cut-outs keep the covered area, and colour continues past the edge of the alpha.
- ASTC 4x4 for normals, 6x6 for the rest, 8x8 for roof gravel. The encoder is `astc.c`, compiled on first use.

## Brick grid

All facade bricks share courses of **67 mm** (57 mm brick, 10 mm joint; 8 mm on the glazed brick), with a joint in the middle of y = 0, 67, 134 mm and so on. A stretcher with its joint is 214.4 mm.

| Material | Tile | Repeat of the bond |
|---|---|---|
| brick_red | 4.288 m = 64 courses, 20 stretchers | running bond, every 8th course Flemish (536 mm high) |
| brick_tan, brick_buff | 4.288 m | running bond, 134 mm high |
| brick_dark | 2.144 m = 32 courses | running bond |
| brick_grey_glazed | 4.288 m | monk bond: two stretchers and a header, 536 mm wide, 134 mm high |
| brick_striped | 3.216 m = 48 courses | three courses red-brown, three buff, 402 mm high, red-brown first above y = 0 |

Start walls at a whole number of courses and keep u continuous round corners; then courses stay level and the bond meets.

Clay pavers are 203 x 102 mm with a tile of 2.4384 m (12 x 24 pavers); the slabs of `paver_grey` are 610 x 305 mm. Joints of `concrete_sidewalk` lie at multiples of 1.5 m.

## Atlases

- `prop_posters`, `prop_posters_b`: 4 x 4 posters each, a cell is 0.25 x 0.25 in UV and 2 : 3 in shape.
- `book_spines`: four rows of 0.25 in v, 1.0 m wide.
- `screen_on`: one lecture slide on UV 0 to 1.
- Leaf cards: one spray for each image, stem at the bottom centre, empty rim on the other sides. `leaves_hedge` (0.55 m) and `ivy` (1.0 m) tile.
- `signs`: see `signs.json`. A quad of height h shows capitals `capHeight * h` high, standing `baseline * h` below its top edge. `aspect` is width / height. Every name exists in title case and in capitals; rooms are 001 to 499.

## Regenerate

```
/usr/local/bin/python3 -I Tools/textures/build.py --all
/usr/local/bin/python3 -I Tools/textures/build.py brick_red 'world_*'
/usr/local/bin/python3 -I Tools/textures/build.py --json
```

Needs Python 3.12 with numpy and Pillow, and `cc`. The python3 from Homebrew on this Mac is 3.15 and has no numpy. Everything takes about half an hour. Names are texture sets or patterns; `--json` only rewrites the material file, the credits and the table below. Do not run two builds at the same time: both write `maps.json`.

Source photographs are downloaded when a recipe asks for them, into `src` below `$HF_TEXTURE_WORK` (default: `$CLAUDE_JOB_DIR/tmp/textures`, or `$TMPDIR/tmp/textures`), and can be deleted afterwards. `sources.json` records page, author and licence of each; the section in `docs/CREDITS.md` is written from it. All are CC0.

## Files

`build.py` command line. `registry.py` declares sets (`@maps`) and materials (`mat`). `texlib.py` noise, scans, mips, writing. `brickwork.py` cuts single bricks out of photographs and lays them in a bond. `sources.py` downloads. `facade.py`, `ground.py`, `interior.py`, `common.py`, `plants.py`, `prints.py`, `posters.py`, `signs.py` hold the recipes; `ink.py` is the drawing kit for prints. `maps.json` holds what was measured on each finished set.

## Materials

<!-- table:begin (written by build.py) -->
| Materials | Texture set | Pixels | Tile in metres | Source |
|---|---|---|---|---|
| brick_red | brick_red | 2048 | 4.288 | red_brick, red_brick_03 |
| brick_tan | brick_tan | 2048 | 4.288 | brick_wall_10 |
| brick_striped | brick_striped | 2048 | 3.216 | brick_wall_10 |
| sandstone_buff | sandstone_buff | 1024 | 2.4 | drawn |
| brick_dark | brick_dark | 1024 | 2.144 | brick_wall_10 |
| brick_grey_glazed | brick_grey_glazed | 2048 | 4.288 | Bricks092 |
| brick_buff | brick_buff | 2048 | 4.288 | brick_wall_10 |
| concrete_smooth | concrete_smooth | 2048 | 3 | Concrete034 |
| concrete_board | concrete_board | 1024 | 2.4 | Concrete034, oak_veneer_01 |
| concrete_panel | concrete_panel | 2048 | 3 | Concrete025 |
| limestone | limestone | 1024 | 2 | drawn |
| granite_grey | granite_grey | 1024 | 1.2 | Granite002A |
| granite_dark | granite_dark | 1024 | 1.2 | Granite002A |
| terracotta_panel | terracotta_panel | 1024 | 2.4 | drawn |
| metal_panel_silver, metal_panel_bronze, metal_panel_dark | metal_panel | 1024 | 3.6 | drawn |
| metal_fin_bronze, metal_black, metal_white, metal_red, metal_grey, sign_plate | paint | 512 | 0.5 | drawn |
| stucco_cream | stucco_cream | 1024 | 2 | drawn |
| roof_membrane | roof_membrane | 1024 | 3 | drawn |
| roof_gravel | roof_gravel | 1024 | 2 | Gravel035 |
| roof_shingle | roof_shingle | 1024 | 2 | drawn |
| roof_slate | roof_slate | 1024 | 2.4 | drawn |
| roof_copper | roof_copper | 1024 | 2 | Metal058C |
| window_frame_dark, window_frame_white, window_frame_bronze, glass_clear, glass_tinted, glass_opaque, glass_frosted, chrome, brass, paper_white, whiteboard, screen_off, mirror, light_panel, light_warm, sign_exit, led_blue, led_red, car_red, car_black, car_white, car_silver, car_blue, car_glass, train_orange, train_green, train_purple | - | - | - | values only |
| asphalt | asphalt | 2048 | 3 | asphalt_04, asphalt_track |
| asphalt_worn | asphalt_worn | 2048 | 4 | asphalt_04 |
| road_marking_white | road_marking_white | 1024 | 2 | asphalt_pit_lane |
| road_marking_yellow | road_marking_yellow | 1024 | 2 | asphalt_pit_lane |
| concrete_sidewalk | concrete_sidewalk | 2048 | 3 | brushed_concrete_03, concrete_floor_02 |
| brick_paver_red | brick_paver_red | 2048 | 2.4384 | double_brick_floor |
| paver_grey | paver_grey | 2048 | 2.4384 | Concrete025 |
| granite_curb, world_kerb_light | granite_curb | 2048 | 2 | Granite002A |
| grass_lawn | grass_lawn | 2048 | 3 | Grass004, Ground103 |
| mulch | mulch | 2048 | 2 | Ground048 |
| dirt | dirt | 2048 | 3 | Ground103 |
| gravel_ballast | gravel_ballast | 2048 | 3.2 | gravel_stones |
| turf_field | turf_field | 2048 | 2 | drawn |
| track_rubber | track_rubber | 1024 | 2 | rubberized_track |
| rail_steel | rail_steel | 512 | 0.5 | drawn |
| tie_wood | tie_wood | 1024 | 1 | Wood006 |
| tactile_yellow | tactile_yellow | 1024 | 0.6096 | drawn |
| drywall_white, drywall_grey, drywall_red, drywall_blue, drywall_yellow | drywall | 1024 | 1 | drawn |
| cmu_painted | cmu_painted | 2048 | 1.6256 | Concrete025 |
| plaster_cream | plaster_cream | 1024 | 2 | drawn |
| wood_panel_oak | wood_panel_oak | 1024 | 1.8 | oak_veneer_01 |
| wood_panel_walnut | wood_panel_walnut | 1024 | 1.8 | walnut_veneer |
| acoustic_tile | acoustic_tile | 2048 | 1.2192 | drawn |
| ceiling_exposed | ceiling_exposed | 1024 | 1.2 | drawn |
| terrazzo_light | terrazzo_light | 2048 | 2.4 | Terrazzo012 |
| terrazzo_dark | terrazzo_dark | 1024 | 1.2 | Terrazzo003 |
| vct_beige | vct_beige | 2048 | 2.4384 | drawn |
| vct_grey | vct_grey | 1024 | 2.4384 | drawn |
| carpet_grey, carpet_red, carpet_blue | carpet | 2048 | 1.2192 | Carpet012 |
| wood_floor_maple | wood_floor_maple | 2048 | 1.824 | white_maple_veneer |
| wood_floor_oak | wood_floor_oak | 2048 | 1.824 | red_oak_veneer |
| tile_white | tile_white | 1024 | 1.2192 | drawn |
| tile_subway | tile_subway | 1024 | 1.2192 | drawn |
| rubber_floor | rubber_floor | 1024 | 1.5 | Rubber001 |
| concrete_polished | concrete_polished | 1024 | 3 | Concrete020 |
| marble_light | marble_light | 1024 | 1.5 | drawn |
| wood_oak | wood_oak | 1024 | 1 | red_oak_veneer |
| wood_dark | wood_dark | 1024 | 1 | american_walnut_veneer |
| wood_ply | wood_ply | 1024 | 1 | white_maple_veneer |
| metal_brushed | metal_brushed | 1024 | 0.5 | drawn |
| metal_galvanized | metal_galvanized | 512 | 0.6 | drawn |
| plastic_black, plastic_white, plastic_red, plastic_blue, plastic_grey, rubber_black, asphalt_tar | plastic | 512 | 0.25 | drawn |
| fabric_grey, fabric_red, fabric_navy, fabric_tan | fabric | 1024 | 0.4 | Fabric066 |
| leather_black, leather_brown | leather | 1024 | 0.4 | brown_leather |
| cardboard | cardboard | 512 | 0.6 | Cardboard002 |
| book_spines | book_spines | 2048 | 1 | drawn |
| screen_on | screen | 1024 x 640 | UV 0 to 1 | drawn |
| water | water | 512 | 2 | drawn |
| ice_blue | ice_blue | 1024 | 2 | drawn |
| ice_frost | ice_frost | 1024 | 0.6 | drawn |
| snow | snow | 2048 | 3 | snow_02 |
| bark_grey | bark_grey | 1024 | 1 | Bark002 |
| bark_brown | bark_brown | 1024 | 1 | pine_bark |
| leaves_locust | leaves_locust | 1024 | UV 0 to 1 | drawn |
| leaves_oak | leaves_oak | 1024 | UV 0 to 1 | drawn |
| leaves_maple | leaves_maple | 1024 | UV 0 to 1 | drawn |
| leaves_elm | leaves_elm | 1024 | UV 0 to 1 | drawn |
| leaves_hedge | leaves_hedge | 1024 | UV 0 to 1 | drawn |
| needles_pine | needles_pine | 1024 | UV 0 to 1 | drawn |
| ivy | ivy | 1024 | UV 0 to 1 | drawn |
| concrete_aggregate | concrete_aggregate | 2048 | 3 | Concrete025 |
| metal_ribbed, metal_ribbed_dark | metal_ribbed | 1024 | 1.6 | drawn |
| world_bus_lane_red | world_bus_lane_red | 1024 | 3 | asphalt_02 |
| world_bike_green | world_bike_green | 1024 | 3 | asphalt_02 |
| brick_paver_herringbone | brick_paver_herringbone | 2048 | 2.4384 | double_brick_floor |
| world_brick_tile_dark | world_brick_tile_dark | 2048 | 2.4384 | double_brick_floor |
| world_paver_dark | world_paver_dark | 2048 | 2.4384 | brick_pavement_04 |
| world_paver_light | world_paver_light | 2048 | 2.4384 | brick_pavement_04 |
| cobblestone | cobblestone | 2048 | 2 | cobblestone_floor_08 |
| granite_setts | granite_setts | 2048 | 2.5 | cobblestone_pavement |
| world_turf_clay | world_turf_clay | 1024 | 3 | Ground103 |
| world_sand | world_sand | 1024 | 2 | playground_sand |
| world_gravel_path | world_gravel_path | 2048 | 2 | gravel_floor_02 |
| ice_rink, ice_rink_red, ice_rink_blue, ice_rink_light, ice_rink_black | ice_rink | 2048 | 4 | drawn |
| world_court_blue, world_court_green | world_court | 1024 | 3 | drawn |
| resin_floor | resin_floor | 1024 | 3 | drawn |
| screen_storm | screen_storm | 1024 x 576 | UV 0 to 1 | drawn |
| prop_posters | prop_posters | 2048 x 3072 | UV 0 to 1 | drawn |
| prop_posters_b | prop_posters_b | 2048 x 3072 | UV 0 to 1 | drawn |
| sign_letters, sign_letters_white | signs | 2048 x 4096 | UV 0 to 1 | drawn |
<!-- table:end -->
