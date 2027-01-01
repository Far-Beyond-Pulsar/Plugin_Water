# Shoreline input contract

Waves break on a shore by the time that they take to it, over the depths there.
Two inputs tell that, and one set of trains (`shore_wave`) is drawn for both:

| Water | Input | Who makes it |
|---|---|---|
| Flat, with an authored shore map (`set_shore_map`) | That map, below | The scene's author, once |
| Round, and flat without that map | The depths round the eye (`WATER_BEDS`), see [Coasts that the depths tell](#coasts-that-the-depths-tell) | The host, as the eye goes on |

One authored map is for all flat waters: with it, none of them has breakers of its
depths. The pass never infers coastlines from water-volume AABBs.

## The authored map

The water pass draws every flat volume's surface from one camera-centered grid.
One map is shared by the volumes. Each `WaterVolumeComponent` row supplies its
own rest height and optical settings; `wave_params.x` scales how much of the
four shared FFT spectra it takes (0.5 m and above: all of it). Breaker spray, caustics, transmission and
shafts take the volume at their own place (`water_volume_pick.wgsl`); an emitter
no volume covers throws no spray.

`WaterSimPass::set_shore_map(Some(map))` uploads a complete terrain-derived
512×512 map and adopts its absolute rest height for planar reflection. Keep
that height equal to `bounds_max.w` on the live water volume rows. Each field
is row-major RGBA32F:

| Field | R | G | B | A |
|---|---|---|---|---|
| `shore` | Terrain elevation relative to ocean rest plane (m) | Signed coast distance (m; positive in water) | Coast-distance gradient X | Coast-distance gradient Z |
| `travel` | Signed shallow-water travel time (s) | Direction toward shore X | Direction toward shore Z | Shoaling factor |

Both maps share an absolute-world XZ center and full XZ extent. The pass
converts the center to its camera-relative frame in f64, uploads maps only when
they change, and bilinearly samples them. Out-of-map points are open ocean.
`set_shore_map(None)` disables shore waves and leaves the FFT ocean active.

Breaker spray emitters are deterministically packed from the same authored
map. Candidate texels use Ultra-Water's depth interval (0.3–3.2 m) and maximum
150 m positive coast distance; accepted emitter positions receive an
independent jitter within the source texel. `WaterSpraySettings::emitter_count`
requests 150,000 by default and is capped at that count. Valid texels are
sampled uniformly with replacement, so narrow surf zones still get the full
requested density when they contain eligible map samples. Rows store XZ
offsets from the map center and stay stable through camera-origin rebases. The
GPU buffer is rebuilt only after a map or requested-count change, and its row
count is reduced when the device's storage-binding or buffer-size limits
require it; `WaterSimPass::effective_spray_emitter_count()` returns the bound
count. An empty surf zone binds one inert dummy row and draws no breakers.

`WaterShoreMap::from_terrain` samples every texel from the heights its caller
gives and fails if any elevation is unavailable. It computes
an exact separable Euclidean coast-distance transform with light blur, floods
land islets smaller than 64 texels, then solves the shallow-water eikonal field
with fast sweeping and `sqrt(g * clamp(depth, 0.3, 14))` speed. Front direction
and coherence, curvature, Green's-law shoaling and ray-tube convergence follow
Ultra-Water's `shoreMap.js` pipeline.

Water names no terrain. The voxel terrain's heights are
`helio_pass_voxel_planet::ground_height`: it samples the voxel world's canonical `Matter::Ground` column query,
including terrain edits. Install the result with
`WaterSimPass::set_shore_map`. The scene author chooses the ocean rest
height and map domain; baking is a one-time CPU authoring operation.

## Coasts that the depths tell

No flat map fits a planet, and nobody authors one for each beach. The
host keeps a map of the depths 1 km wide round the eye (`WaterBed::maps`, a point
every 8 m). With it come the `Breakers` of its coasts, made on the same task from
the same depths by the code of the authored map (`shoreline::breakers`): 512×512
points, 2 m apart, in one RGBA32F layer of the shore fields for each water.

| R | G, B | A |
|---|---|---|
| Signed shallow-water travel time (s) | Way to the shore along the map's two sides, as long as the share of a breaker that there is | Shoaling factor |

The depth is not in it: the trains read that from `water_beds`, as the damping
does. The share is 0 more than 180 m from the coast, and where a coast past the
map's edge may be nearer than the one that the map has.

- **They stay in place.** The points of the map keep their places on the planet
  while it goes on with the eye (`pulsar_solids::map`), and the noise in the
  trains counts metres along the same points (`Breakers::begins`). Maps on the
  same points have the same `Breakers::line` and replace each other at once.
  Where the points are others (another side of the planet's grid, or the eye went
  far at once), the old breakers fade before the new ones come.
- **Two maps tell of them.** The narrowest has the coast by the eye, and the next,
  4 km wide and four times as coarse, takes over between 190 and 290 m from it
  (`SURF_MEETS`). There the time to the coast is the mean of both, so a crest goes
  on from one into the other. The two differ by about a second.
- **They fade with distance**, from 1 to 1.5 km from the eye (`SURF_FADES`): the
  wider map always reaches as far. A planet too small for a wider map, or ground
  that is not loaded so far, leaves the narrowest: 240 to 370 m.
- **Crests that cannot be told apart are not drawn as crests.** Where a pixel or a
  triangle is a good part of a wave wide, the surface gets as rough and as white
  as they make it on the whole (`shore_seen`), and nothing crawls.
- **They are as the sea is.** Half its significant height in deep water is what
  the first train has before it shoals. Its period is the mean of the wind sea
  and the swell by their energies, and follows it over 20 s. How far the trains
  have come is counted (`surf_clock`), so a change of period moves no wave far.
  The longest patch of the spectrum loses the share that the breakers have.
  Foam and the bends of the crests take as many seconds as those of the authored
  trains, so slow waves are not white for longer. The white front is ragged, and
  thick and thin along the crest (`Surf::lump`), and what broke leaves lace that
  thins out until the next wave comes. The film of water that a wave leaves on
  flat sand has lace too, not the full foam of a water's edge
  (`water_film_foam`). By the edge the depth limits
  them further, so that no trough lays the sand bare behind a crest.
- **Digging** makes the depths again there, and the breakers with them.

- **They curl over.** Once a crest is 0.2 to 0.3 as high (its amplitude) as the
  water under it is deep, it throws a lip forward, which arches over the hollowed
  face and falls in when the depth has come down by a third or so (`shore_curl_at`).
  The whole front of a wave goes by the depth under its crest. The points of the
  mesh move, and the normal leans past the horizontal with them, so the lip has
  an underside. The mesh shows it while a wave is ten of its cells long or
  more over a radian of its phase, which is some tens of metres from a standing
  eye, and fades it out by five. The lip is not in `ShoreWave::displacement`: who asks how high the
  water is gets one answer. The authored shores have none.
- **They throw spray** where they break (`spray.rs`). The places it comes from are
  made with the breakers, four for each point where the water is 0.3 to 10 m deep,
  from the number of that point on the land: a map that goes on with the eye has
  the same ones. A frame draws those of the 64 m blocks round the eye, as far as
  `WaterSpraySettings::max_distance`.

Spray of both kinds asks `water_sea` what the wave does at its place. It leaves the
top of the crest, or its lip, as that comes by, and is lit by the sky and the suns.
The authored shore's waves are low and seldom break hard, so its spray is shown thicker
than that alone makes it (`SPRAY_AUTHORED_THICK`): the sprites are mostly empty, and
without it no one sees them.

## Wet ground

`WetShorePass` (`wet.rs`, `wet_shore.wgsl`) wets the ground where waves run up it,
for both kinds of water. It draws over the G-buffer after every surface and decal,
so sand, rocks and whatever stands there get wet alike, whoever drew them; the
lighting does the rest. It changes the colour and the roughness, and leaves out what
takes no overlays.

- **How high they run up** is by Stockdon's formula (2006), of the waves' height and
  length in deep water, for a beach that rises 1 in 20: `0.06 * sqrt(H * L)`.
- **How far** is what the water's speed at the coast, `sqrt(2 g R)`, takes it until it
  turns. That is less on a flat beach, and the steps of a ground of blocks, all as far
  from the coast, get wet together.
- **When** is the first train's time at the coast: the water runs up for 0.45 of its
  period, slower and slower, and drains for the rest. Waves come between 0.6 and all
  of the way.
- **What it leaves** is a film with foam along its ragged front and lace behind it,
  then ground that keeps its shine for some seconds and stays dark. Beyond where the
  highest come it is less and less damp. Where the waves run up no more than a hand's
  breadth, as on a lake, the film and what it leaves darken and shine a quarter as much.

A pixel's height is that of the ground it shows, not of a map. Farther inland than the
waves run nothing gets wet, however low it lies.
