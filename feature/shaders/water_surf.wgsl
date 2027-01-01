// Where waves break and how they come there (marker `water_surf`): from the
// authored shore map of flat water, or from the depths round the eye (`surf.rs`).
// The surface makes trains of it (`shore_wave`), and the ground by the water gets
// wet of it (`wet_shore.wgsl`). A shader that includes it has `water_volume` and
// `water_place`.
struct ShoreParams { center_extent: vec4f, state: vec4f }
@group(0) @binding(15) var shore_fields: texture_2d_array<f32>;
@group(0) @binding(16) var<uniform> shore_params: ShoreParams;

fn hash21(p: vec2f) -> f32 {
    var h = fract(p * vec2f(0.1031, 0.1030));
    h += dot(h, h.yx + 33.33);
    return fract((h.x + h.y) * h.x);
}

fn value_noise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2f(1.0, 0.0)), u.x),
        mix(hash21(i + vec2f(0.0, 1.0)), hash21(i + vec2f(1.0, 1.0)), u.x),
        u.y,
    );
}

// Whether the water at hand has the shore map: it is one of flat ground.
fn water_has_shore() -> bool {
    return shore_params.state.x >= 0.5 && !water_is_round();
}

fn shore_field(world_xz: vec2f, layer: i32) -> vec4f {
    if !water_has_shore() {
        if layer == 1 { return vec4f(0.0); }
        return vec4f(-60.0, 1e6, 0.0, 0.0);
    }
    let extent = max(shore_params.center_extent.zw, vec2f(1e-3));
    let uv = (world_xz - shore_params.center_extent.xy) / extent + vec2f(0.5);
    if any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) {
        if layer == 1 { return vec4f(0.0); }
        // Match OceanSurface.shoreSample outside the baked map: deep offshore
        // water keeps the full swell spectrum and has no nearby wave front.
        return vec4f(-60.0, 1e6, 0.0, 0.0);
    }
    return shore_texel(uv * vec2f(textureDimensions(shore_fields, 0)) - vec2f(0.5), layer);
}

// The shore fields between their points, `p` counted from the middle of the first.
fn shore_texel(p: vec2f, layer: i32) -> vec4f {
    let base = vec2i(floor(p));
    let f = fract(p);
    let hi = vec2i(textureDimensions(shore_fields, 0)) - vec2i(1);
    let p00 = clamp(base, vec2i(0), hi);
    let p10 = clamp(base + vec2i(1, 0), vec2i(0), hi);
    let p01 = clamp(base + vec2i(0, 1), vec2i(0), hi);
    let p11 = clamp(base + vec2i(1), vec2i(0), hi);
    return mix(
        mix(textureLoad(shore_fields, p00, layer, 0), textureLoad(shore_fields, p10, layer, 0), f.x),
        mix(textureLoad(shore_fields, p01, layer, 0), textureLoad(shore_fields, p11, layer, 0), f.x),
        f.y,
    );
}

// Waves are flat where the terrain is above the rest height and build with
// depth from the waterline: a crest never rides up over dry ground (the
// surface draw only hides water the terrain is in front of, so any
// displacement over the land would show as sheets and dashes on the beach).
// The shoreline wave trains' scale (`WaterSimPass::set_shore_swell`), carried in the
// shore params' enabled word: 1.0 is full breakers (and the default), 0.5 none.
fn shore_swell_scale() -> f32 {
    return clamp((shore_params.state.x - 0.5) * 2.0, 0.0, 1.0);
}

/// The share of the ocean spectrum's waves the volume at hand asks for. The
/// spectrum is one for every volume; each scales it by its own wave amplitude:
/// the reference 0.5 m or more is the spectrum in full, 0 a flat sea (a calm
/// lake). Set by `water_take` before a volume's waves are read.
const OCEAN_REFERENCE_AMPLITUDE: f32 = 0.5;
var<private> water_calm: f32 = 1.0;

/// How high the ripples of the shortest cascade are of what they are in the
/// mean wind: a gust raises them.
var<private> water_ripple: f32 = 1.0;

/// Makes `vol` the volume at hand: its place (`water`) and its waves.
fn water_take(vol: WaterVolume) {
    water = water_place(vol);
    water_calm = clamp(vol.wave_params.x / OCEAN_REFERENCE_AMPLITUDE, 0.0, 1.0);
}

/// What the breakers of a water are at a place.
struct Surf {
    // How deep it is there.
    depth: f32,
    // The share of a breaker that there is, by where it is and which way it goes.
    share: f32,
    // The way to the shore on the water's map, and seconds until there.
    way: vec2f,
    travel: f32,
    // How much higher a wave is there than in deep water, and how high the first
    // train is in that, from the rest (m).
    shoal: f32,
    high: f32,
    // Radians a second, how far each train has come, and seconds.
    often: f32,
    phases: vec2f,
    time: f32,
    // The place as the noise of the waves takes it, m; the same for noise finer
    // than a metre; and in how many metres they change from high to low along the
    // shore, as 1 / that.
    place: vec2f,
    fine: vec2f,
    groups: f32,
    // What is left of the highest wave that a depth can have, by the edge.
    edge: f32,
    // How white the water is there of what it is on the whole, 0 to 1; below 0 it
    // is as white everywhere.
    lump: f32,
    // Scales what is left of the waves at last.
    swell: f32,
}

/// No breakers.
fn surf_none() -> Surf {
    return Surf(0.0, 0.0, vec2f(1.0, 0.0), 0.0, 1.0, 0.0, 1.0, vec2f(0.0), 0.0, vec2f(0.0), vec2f(0.0), 0.0, 0.0, -1.0, 0.0);
}

/// How far a wave goes against the sea: a shore in its lee gets a quarter.
fn surf_exposure(way: vec2f, sea: vec2f) -> f32 {
    return mix(0.25, 1.0, smoothstep(-0.3, 0.7, dot(way, sea)));
}

/// How often the second train comes, of the first: it is 0.61 of it long.
const SURF_SECOND: f32 = 1.2803688;
/// How often the authored breakers come, radians a second: 30 m long in deep
/// water. What the others do in a second they do in the same one.
const SURF_AUTHORED: f32 = 1.4333882;

/// The breakers of the authored shore map, but for the edge of the water; `field`:
/// its first layer there.
fn surf_authored(world_xz: vec2f, field: vec4f) -> Surf {
    let depth = -field.x;
    let env = water_calm * (1.0 - smoothstep(70.0, 180.0, field.y))
            * smoothstep(0.35, 0.8, length(field.zw));
    if env <= 1e-4 { return surf_none(); }
    let travel = shore_field(world_xz, 1);
    let has_front = dot(travel.yz, travel.yz) > 0.25;
    let fallback_dir = -field.zw / max(length(field.zw), 1e-3);
    var surf: Surf;
    surf.depth = depth;
    surf.way = select(fallback_dir, normalize(travel.yz), has_front);
    // defaultOceanParams().swell.direction is -15 degrees. This differs from
    // the wind vector used to orient the FFT spectrum.
    surf.share = env * surf_exposure(surf.way, vec2f(-0.9659258, 0.2588190));
    surf.travel = travel.x;
    surf.shoal = select(pow(clamp(max(depth, 0.6) / 14.0, 0.04, 1.0), -0.25), max(travel.w, 0.05), has_front);
    surf.high = 0.55;
    surf.often = SURF_AUTHORED;
    surf.time = shore_params.state.y;
    surf.phases = surf.often * surf.time * vec2f(1.0, SURF_SECOND);
    surf.place = world_xz;
    surf.fine = world_xz;
    surf.groups = 0.004;
    surf.edge = 1.0;
    surf.lump = -1.0;
    surf.swell = shore_swell_scale();
    return surf;
}

/// Points along each side of a map of the depths (`beds::SIDE`).
const WATER_BED_SIDE: f32 = 128.0;

/// The maps that tell the breakers of a water (`surf::SURF_MAPS`).
const WATER_SURF_MAPS: i32 = 2;
/// How many points of a map from the eye its breakers begin to fade at, and are
/// gone: a map goes on with the eye, and always reaches so far. 240 and 370 m of
/// the narrower, 1 and 1.5 km of the wider.
const SURF_FADES: vec2f = vec2f(30.0, 46.25);
/// The same of the narrower where the wider takes over: before it nears its edge,
/// past which a coast may be.
const SURF_MEETS: vec2f = vec2f(24.0, 36.0);

/// The breakers that the depths round the eye tell of (`surf.rs`) at `place` in
/// the world, but for how deep it is there and what that does to them.
fn surf_told(world_xz: vec2f, place: vec4f) -> Surf {
    if water.surf < 0 { return surf_none(); }
    // Where two maps meet, a crest comes when both say in the mean: they tell the
    // way to the shore a little differently, and there is one crest.
    var share = 0.0;
    var travel = 0.0;
    var shoal = 0.0;
    var way = vec3f(0.0);
    var counted = vec2f(0.0);
    // What the narrower leaves to the wider.
    var left = 1.0;
    for (var i = 0; i < WATER_SURF_MAPS && left > 0.0; i++) {
        let its = ocean_phase.surf[water.surf].maps[i].its;
        if its.z <= 0.0 { continue; }
        let about = ocean_phase.surf[water.surf].maps[i].about;
        let x = ocean_phase.surf[water.surf].maps[i].points[0];
        let y = ocean_phase.surf[water.surf].maps[i].points[1];
        let at = vec2f(dot(x, place), dot(y, place));
        if any(at < vec2f(0.0)) || any(at > vec2f(WATER_BED_SIDE - 1.0)) { continue; }
        var fades = SURF_FADES;
        if i + 1 < WATER_SURF_MAPS {
            fades = mix(SURF_FADES, SURF_MEETS, ocean_phase.surf[water.surf].maps[i + 1].its.z);
        }
        let weight = left * its.z * (1.0 - smoothstep(fades.x, fades.y, distance(at, about.xy)));
        if weight <= 0.0 { continue; }
        left -= weight;
        let finer = f32(textureDimensions(shore_fields, 0).x) / WATER_BED_SIDE;
        let field = shore_texel((at + 0.5) * finer - 0.5, i32(its.x));
        let there = weight * length(field.yz);
        if there <= 0.0 { continue; }
        // (Every map counts from the same place.)
        if share <= 0.0 { counted = about.zw + (at + 0.5) * its.y; }
        share += there;
        travel += there * field.x;
        shoal += there * field.w;
        way += weight * its.y * (x.xyz * field.y + y.xyz * field.z);
    }
    if share <= 1e-4 { return surf_none(); }
    var surf: Surf;
    surf.way = normalize((way * water_turn(world_xz)).xz);
    let clock = ocean_phase.surf_clock;
    surf.share = share * surf_exposure(surf.way, clock[1].xy);
    surf.travel = travel / share;
    surf.shoal = shoal / share;
    surf.high = clock[1].z;
    surf.often = clock[0].x;
    surf.phases = clock[0].yz;
    surf.time = clock[0].w;
    surf.place = counted;
    surf.groups = 0.0015;
    // (On a planet the place is known to half a metre in an f32. This noise is
    // finer, so it counts from nearer by.)
    surf.fine = counted - 65536.0 * round(counted / 65536.0);
    surf.lump = 0.6 * value_noise(surf.fine * 0.11) + 0.4 * value_noise(surf.fine * 0.37 + vec2f(9.0));
    surf.swell = 1.0;
    return surf;
}

/// How high the waves of a place are of what they are on the whole, 0.45 to 1:
/// they come in groups.
fn surf_group(surf: Surf) -> f32 {
    return 0.45 + 0.55 * value_noise(surf.place * surf.groups
        + vec2f(surf.time * 0.021, -surf.time * 0.017));
}

/// How much sooner or later the first train comes there than its way tells,
/// radians: crests are not straight. (So many seconds: those of slow waves bend no
/// more than those of quick ones.)
fn surf_bend(surf: Surf) -> f32 {
    return (value_noise(surf.place * 0.0042) * 9.0
          + value_noise(surf.place * 0.011 + vec2f(7.0)) * 2.5) * surf.often / SURF_AUTHORED;
}
