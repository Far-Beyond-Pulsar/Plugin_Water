# Water

Add lakes, oceans and rivers with waves, reflections and light under the surface.

## Getting started

Open the **World** tab next to Properties, choose **Add component** under the environment and pick **Water Volume**.

For a river, draw a spline, select it, choose **Water** in the tool mode menu and click **Make River**.

## What you need

Pulsar. The plugin comes with the engine and is on by default, so there is nothing to install. A project can turn it off in its `Pulsar.toml`:

```toml
[plugins]
"pulsar.water" = false
```

- For rivers, the Splines plugin.

## Editing: rivers and boxes

The water tools work on the selected object in Level Edit. With a spline, the toolbar sets the width and depth of a
river along the curve, which is then previewed with handles, and **Make River** writes
`water/rivers/<object>_<hash>.watersurface`, a new file for each shape so that undo finds the earlier ones, and gives
the object a volume that draws it. After moving the spline's points, press
**Rebuild River**. Water shows only where the surface is above what is under it, so a spline that lies on flat
ground makes a river that cannot be seen: the toolbar says so. The surface is in the object's space by translation only, so rotating the object does not turn a
river until it is rebuilt. With a bounded flat volume, handles on its box size it about its middle and one on the
surface raises or lowers the water.

## For developers

`pulsar.water` ("Water") is a plugin of
[Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native), the engine and editor that renders with
[Helio](https://github.com/Far-Beyond-Pulsar/Helio). Pulsar-Native vendors this repository as a git submodule
at `plugins/vendor/water`.

### What it owns

Every object kind is a plugin. A plugin owns its SceneDB components (their
data and scriptable methods; the editor calls the same methods scripts do),
the contracts other kinds read (its `api` crate: graph keys, row ABIs, WGSL
snippets), the Helio feature that renders it (passes, scene derivations,
settings), its file formats and its editor UI. Helio knows no object kind,
and other kinds meet this one only through frame contracts, extension points,
draw phases and api crates.

| Crate | Path | What |
|---|---|---|
| `water_plugin` | `./` | Water (`pulsar.water`): the plugin's root crate, the one place it registers everything it contributes (runtime registrations always, the editor's with `editor`) |
| `helio-water-api` | `api/` | The water feature's public contract: the terrain elevation seam its shoreline bakes from, and the `.watersurface` file and pools of a surface given as a mesh, and the surfaces other plugins simulate. |
| `water_component` | `component/` | Water (pulsar.water): the water volume component, its rows, its row join and the plugin's Helio feature set (the water simulation and draw); the plugin's root crate registers them |
| `water_editor` | `editor/` | Water (pulsar.water): the editor crate -- the level editor's water entries and water tools, over the plugin's component crate |
| `water-examples` | `examples/` | The water plugin's standalone hosts on Helio: the cathedral water and the oil rig at night |
| `helio-pass-water-sim` | `feature/` | Helio feature: water simulation, lighting, caustics (the frame's transmission) and drawing |

- **Root crate**: `water_plugin`. It is the one place the plugin submits
  its contributions (component classes, features, scene seams, settings,
  editor tools), each naming it as origin, so the plugin gate and the
  plugin catalog see all of them. The other crates submit none (only type
  attachments, such as a component's GPU mirror, stay with their types). A
  game links the root without its `editor` feature; the editor links it with.
- **Requires**: nothing. A project enables or disables the plugin in its
  `Pulsar.toml` (`[plugins]`); disabled, the kind is absent and the frame
  draws without it.
- **Reads other kinds through**: `helio-light-api` (lights); `helio-mesh-api` and `helio-mats` (the meshes and materials a traced sun ray meets, optional); the frame's sky contracts (`helio_frame_api::lighting::sky`: sky frame, sky view, aerial perspective). Its planar reflection is a mirrored capture view of the frame (`helio_core::view`): every feature the frame places at the capture's slots and phases draws in it, and water names none of them.
- **Its standalone hosts also compose**: `helio-pass-volumetric-fog` (fog); `helio-pass-gi` (gi); `helio-pass-flare, helio-pass-lens` (lens); `helio-light-api, helio-light-host` (lights); `helio-mats` (materials); `helio-asset-compat, helio-mesh-api, helio-mesh-host, helio-pass-forward-lit, helio-pass-vg, helio-vg-build, helio-vg-format, helio-vg-stream` (meshes); `helio-pass-sky` (sky) (demos and GPU tests
  draw a whole scene; the plugin itself does not depend on these).

### Render graph nodes

Every pass the plugin's feature adds to the default pipeline is a node of `.rendergraph` assets, registered from its feature (`registrar.node`, so only while the plugin is enabled) with generated pins, an `Enabled` parameter and the default placement below. A graph naming one while `pulsar.water` is disabled fails validation with the plugin named. Test: `tests/graph_node.rs`; see Pulsar-Native's `.agents/RENDER_GRAPH.md` ("Plugin nodes").

| Node kind | Title | Default placement |
|---|---|---|
| `helio.pass.water_transmission` | Water: Caustics | Lighting-inputs slot, order 20 (builds nothing where lighting runs before the inputs) |
| `helio.pass.water_sim` | Water: Simulate + Draw | Overlay phase drawer, order 30 |
| `helio.pass.water_reactivity` | Water: TSR Reactivity | Transparent phase drawer, order 50 (builds only when the frame resolves temporally; runs only while the scene holds water) |
| `helio.pass.water_spray` | Water: Spray | Transparent phase drawer, order 55: after the frame's media, so droplets are seen through the fog at their own distance (runs only while the scene holds water) |

### Waves and wind

`water_component::sea` keeps the waves of every volume: a wind sea that grows with
how fast, how long and over how much water the wind blows (JONSWAP, the Coastal
Engineering Manual), and the swell of the winds before. The system `pulsar.water.sea`
moves them on wherever the sky's weather is simulated, on a server too. The renderer
has one field of waves (`ocean_fft.rs`), made of the two trains of the water where
they are highest (`WATER_WAVES`); each volume shows its share of that height.

`helio_water_api::waves` makes the two larger patches of that field without a graphics card, at the
time that `water_component::clock` keeps, and `water_component::swell` gives them to what floats
(`pulsar_liquids::Waves`). The renderer follows the same clock (`OceanFft::follow`). In an online game the server
tells its players the time and the trains (`water_component::online`), and every machine makes the same surface.
`feature/tests/ocean_waves_gpu.rs` holds the two against each other.

The surface reads the frame's wind (`helio_frame_api::wind`): a gust steepens the
ripples that no wave of the field shows (`water_blow`), and the wave field's own
fold says what breaks (`water_breaking`), cut so that the white share is what is
measured at that wind (Monahan and Muircheartaigh, 1980) from any distance. The guide
is `rendering/waves` in the engine documentation.

Waves calm down where the ground is near (`helio_water_api::shallow`: the depth factor of the
TMA spectrum, and a breaking limit of 0.6 of the depth). `water_component::depths` tells how
deep a water is, from whatever is solid there (`pulsar_solids`): one place at once
(`depth_at`, on a server too), and for the renderer three maps round the eye of each of the
four nearest waters (`DepthMaps`, made on a task; `WATER_BEDS`). The shader damps each patch
of the spectrum by its own peak (`water_waves_kept`). A water with an authored shore map
([`feature/SHORELINE.md`](feature/SHORELINE.md)) keeps that map's curves instead.

Water also breaks on its shores, round or flat, unless an authored map tells flat water's. The task that makes the two narrower maps (1 and 4 km wide) works out from
them how the waves run to the coast (`helio_pass_water_sim::Breakers`), so there is one source
of depth, and they follow the ground when somebody digs. `surf.rs` has their time, and lets
them come and go slowly where a map begins anew. They are as high and as frequent as the sea
is, and the longest waves of the spectrum lose what they take. Where the
narrowest map nears its edge the next one, four times as coarse, takes over: a crest comes when
both say in the mean, so there is one wave and not two (`surf_told` in `water_surf.wgsl`). They
fade out from 1 to 1.5 km from the eye. Where a pixel or a triangle is too wide to tell the crests
apart, the sea is as rough and as white as they make it (`shore_seen`).

Close to the eye their crests curl over (`shore_curl` in `water_surface_shared.wgsl`): a
lip is thrown forward and falls in as the wave comes to water about three times as deep as
its amplitude. Only the drawn surface has it. What asks how high the water is, such as
the eye, the sand and floating bodies, gets the wave without its lip.

Their crests throw spray (`spray.rs`), and `WetShorePass` (`wet.rs`) wets the ground that
they run up, over the G-buffer. Both ask the shader code that the surface draws them by.

### Sunlight on the surface

What stands between a sun and the water takes the sun's glare, the light in the
water and the light on its foam (`water_sun_visibility` in `surface.wgsl`), tinted
where glass lets it through. The frame's shadow tier answers (`sun_reach.rs`): a ray
per sun and pixel where the frame traces its shadows, else the sun's shadow maps,
which water then asks for. Terrain and clouds take their part as before. Lamps are
not shadowed on the water.

One loop over the suns (`water_suns`) asks this once for each and adds up all that the
sun gives: the drivers write every call out where it stands, so a ray traversal asked for
in many places compiles as many times.

### Flat surfaces

Every placed flat volume draws its own surface, up to eight volumes
(`MAX_SIM_VOLUMES`, mesh surfaces counted), at its rest height with its own
colour, absorption, foam, reflection, refraction and wave amplitude. A compute
shader (`surface_draws.wgsl`) writes one indirect draw a volume: of the
camera-centred grid, only the rings that reach the volume's box, its outer
vertices pulled in to the box, so a lake costs the area it covers. An ocean takes
the whole grid. Where surfaces overlap on screen the nearer one is drawn (one is
not seen through another). Shared by all of them: the ocean spectrum, the foam
material, the shore map, the caustics field and the planar reflection capture
(see `feature/OPTICS.md`).

### Water on planets

Where a planet pulls (`pulsar_gravity`), a volume's surface is round its centre
(`water_component::waters`). An ocean goes all the way round, at its object's height,
or at the planet's own radius when its object is the planet
(`surface_height_offset` moves it). A lake is as high as its object, its box stands on
the ground there, and it is headed as its object is.

The component says where the water is twice, from one place: to whatever floats or
swims in it (`pulsar_liquids`), and to the feature (`helio_pass_water_sim::ROUND_WATERS`, a
payload with the centre in `f64`). Waves, foam and caustics are made on a flat map, for
round water as for flat; `water_place.wgsl` lays the map on the sphere. The map begins
under the eye and is moved on after 64 m or 1% of the radius, so nothing is stretched near the
eye on any side of the planet. Where its waves begin follows from the place alone
(`helio_water_api::chart`: the nearest of points about 300 km apart), so every machine has the same ones there. Flat water has a curve of zero, so
one path draws both. The rings of the grid reach to the horizon seen from the eye's height.

A surface given as a mesh (below) is not laid on the sphere: it keeps its shape, stands on the
ground where its object is and is headed as the object is. Its ripples, foam and falls follow
the ground's up there (`water_turn`, `water_up` in `water_place.wgsl`).

Round water reflects the sky and the screen: it has no plane to mirror the scene
in. Its waves calm down towards its shores, as those of flat water do, and break there.

### Surfaces given as meshes (rivers)

A volume's surface is a flat rest height (an ocean, or a lake inside its box)
unless `WaterVolumeComponent::surface_file` names a `.watersurface` file
(`helio-water-api::surface`: vertices `[x, y, z, depth]` in the owner's space and
triangle indices). Then the surface is that mesh, placed at the owner's position
(on a planet, turned as the owner is too): a river that falls along its course. The file decodes on a SceneDB worker into two
pools (`water_surface_vertices`, `water_surface_indices`, with their `::handles`
tables by the volume's row); the surface pass draws every mesh surface in one
non-indexed draw over the index pool (`vs_mesh` finds each index's volume by its
range) with the same `fs_main`. A mesh surface is seen from above only, except
where it is steeper than about 56 degrees: that is falling water, a white sheet as thick
as its vertices' depth, seen from any height. It has no planar
capture (it has no one plane: the sky and screen-space reflections stand in), no
underwater medium, no caustics. Rows past the placed volumes are zero and hold no
water (`water_volume_live`). Water takes the frame's aerial perspective
(`helio_frame_api::lighting::sky::SKY_AERIAL`), as the ground beside it does.

A surface that moves comes from whoever simulates it (the fluids plugin): a
`helio_water_api::LiveSurface` on an object of its own, with the fluid's look.
Once a frame that is drawn, in the editor too, the scene subsystem
`water_component::live::LiveSurfaces` gives that object a water volume and, when the surface
was replaced, its new mesh under a new key, so the same pools and
the same draw show it. A change uploads the whole mesh.

### Water that gives light

A volume or a live surface with a `glow` gives that much light in each metre of itself, less what the water over it
takes (`water_own_light`): lava, a slime. `crust` is how much of it dark plates keep that cool on the surface
(`water_crust.wgsl`), with bright cracks between them that drift with the flow; it breaks up where that is fast.
`SurfaceLook::shines` says how much light that is a square metre, for whoever gives the scene a lamp for it: the
surface itself lights nothing.

### Water simulation and GPU profiling

The FFT ocean provides wind-driven waves. What happens in a water beyond them (a boat's
wake, a splash, a hole dug in its bed) is not simulated here: whoever simulates it (the
fluids plugin) puts a `helio_water_api::SurfaceChange` on an object, squares of points that
say how far the water stands off its rest, where it is foam and where there is none. The
feature draws the changes of up to four waters into maps around the eye (`changes.rs`), three
levels of 512² out to 2 km, only while a water has any; the surface, the caustics, the
spray, the underwater fog and shafts all read them.

The graph's `WaterSim` timing contains the `Water: FFT`, `Water: changes`,
`Water: caustics`, and `Water: surface` GPU subscopes. The planar reflection
runs in the earlier mirrored view and has separate view-graph timings.

### Building and testing

Like [Plugin_Physics](https://github.com/Far-Beyond-Pulsar/Plugin_Physics), this plugin's crates are members
of Pulsar-Native's workspace: their dependencies are `workspace = true`, and
Helio comes from Pulsar-Native's `crates/renderer/helio` submodule. It builds
only inside a Pulsar-Native checkout:

```bash
git clone --recursive https://github.com/Far-Beyond-Pulsar/Pulsar-Native
cd Pulsar-Native
cargo check -p helio-water-api -p water_component -p water_plugin -p water_editor -p water-examples -p helio-pass-water-sim --tests
cargo test -p helio-water-api -p water_plugin -p water_component -p helio-pass-water-sim
```

Suites that render real frames need a GPU; CI leaves them out by name
(Pulsar-Native's `.config/nextest.toml`, `ci` profile). This repository's CI
checks the plugin inside a Pulsar-Native checkout: rustfmt, clippy and the
`ci` profile's tests.

A change that spans this plugin and Pulsar-Native (or Helio) merges
dependency-first: merge here, re-pin `plugins/vendor/water` in Pulsar-Native to
this repository's `main`, then merge the Pulsar-Native PR (Pulsar-Native's
`.agents/CRATES.md`, "Submodule pins").

### Architecture

- [Every object kind is a plugin](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/plugin-migration.md): the
  rule, what Helio is, the plugin table and the "As built" notes of each
  phase.
- [The layered rewrite](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/layered-rewrite.md): layers, buffer
  contracts, extension points and why the renderer has this shape.
- [The `helio-architecture` skill](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/.agents/skills/helio-architecture/SKILL.md): required reading for any change
  here (see `AGENTS.md`).
- Pulsar-Native's `.agents/PLUGIN_SYSTEM.md` and `.agents/CRATES.md`: plugin
  descriptors, the installed set and the submodule pins.

History before 2026-11-02 (when the plugin moved into Pulsar-Native) is in
Helio's repository; this repository's history starts with that move
(`git subtree split` of `plugins/vendor/water`).

### License

MPL-2.0, as the rest of Pulsar (`LICENSE.md`).
