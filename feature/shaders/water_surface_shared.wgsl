struct ShoreParams { center_extent: vec4f, state: vec4f }
@group(0) @binding(15) var shore_fields: texture_2d_array<f32>;
@group(0) @binding(16) var<uniform> shore_params: ShoreParams;
// The depths of the waters round the eye (`beds.rs`): two layers for each.
@group(0) @binding(26) var water_beds: texture_2d_array<f32>;

struct ShoreWave {
    displacement: vec3f,
    slope: vec2f,
    foam: f32,
    direction: vec2f,
    first_train: vec4f, // amplitude, k, omega, phase
    residual: f32,
    // How much of the first train's crest breaks there.
    breaking: f32,
}

const WATER_GEOMETRIC_PATCH_SIZES: array<f32, 3> = array(600.0, 85.0, 12.0);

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

fn water_wave_amplitude(vol: WaterVolume) -> f32 {
    let headroom = min(water.below, water.above);
    return clamp(vol.wave_params.x, 0.0, max(headroom, 0.0));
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

/// Deeper than any wave reaches (`water_component::depths::DEEP`).
const WATER_DEEP: f32 = 300.0;
const WATER_BED_SIDE: f32 = 128.0;
/// What is highest over a depth, as a share of it (`shallow::BREAKS`).
const WATER_BREAKS: f32 = 0.6;

/// How deep the water at hand, which has a bed, is at `place` in the world: 0 or
/// less on land, `WATER_DEEP` where nothing tells.
fn water_bed_depth(place: vec4f) -> f32 {
    var depth = 0.0;
    // What the narrower map leaves to the wider: each fades out at its edge.
    var left = 1.0;
    for (var i = 0; i < 2 && left > 0.0; i++) {
        if ocean_phase.beds[water.bed].row[i + 1] == 0.0 { continue; }
        let at = vec2f(dot(ocean_phase.beds[water.bed].points[2 * i], place),
                       dot(ocean_phase.beds[water.bed].points[2 * i + 1], place));
        let inside = min(min(at.x, at.y), WATER_BED_SIDE - 1.0 - max(at.x, at.y));
        let share = left * saturate(inside / (WATER_BED_SIDE / 16.0));
        if share <= 0.0 { continue; }
        depth += share * textureSampleLevel(water_beds, water_samp,
            (at + 0.5) / WATER_BED_SIDE, 2 * water.bed + i, 0.0).x;
        left -= share;
    }
    return depth + left * WATER_DEEP;
}

/// The share of their height that waves with these peaks (radians a second) keep
/// over ground `depth` metres down, before they break (`shallow::felt`).
fn water_waves_felt(peaks: vec4f, depth: f32) -> vec4f {
    let far = peaks * sqrt(max(depth, 0.0) / 9.81);
    let past = max(2.0 - far, vec4f(0.0));
    return sqrt(select(1.0 - 0.5 * past * past, 0.5 * far * far, far <= vec4f(1.0)));
}

/// The share that each patch of the spectrum keeps of its waves over that depth
/// (`shallow::kept`). The longest has the waves of the wind and the swell both.
fn water_waves_kept(depth: f32) -> vec4f {
    if depth >= WATER_DEEP { return vec4f(1.0); }
    let sea = ocean_phase.sea[0];
    let whole = water_waves_felt(sea.xyxy, depth).xy;
    let heights = whole * sea.zw;
    let high = length(heights);
    let longest = high / max(length(sea.zw), 1e-6);
    let shorter = water_waves_felt(ocean_phase.sea[1], depth).xyz;
    let breaks = min(WATER_BREAKS * max(depth, 0.0) / max(high * water_calm, 1e-6), 1.0);
    return breaks * vec4f(longest, shorter);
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
    // The place as the noise of the waves takes it, m; and in how many metres
    // they change from high to low along the shore, as 1 / that.
    place: vec2f,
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
    return Surf(0.0, 0.0, vec2f(1.0, 0.0), 0.0, 1.0, 0.0, 1.0, vec2f(0.0), 0.0, vec2f(0.0), 0.0, 0.0, -1.0, 0.0);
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

/// The breakers of the authored shore map; `field`: its first layer there.
fn surf_authored(world_xz: vec2f, field: vec4f) -> Surf {
    let depth = -field.x;
    let env = water_calm * (1.0 - smoothstep(70.0, 180.0, field.y))
            * smoothstep(0.35, 0.8, length(field.zw))
            * smoothstep(0.0, 0.6, depth);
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
    surf.groups = 0.004;
    surf.edge = 1.0;
    surf.lump = -1.0;
    surf.swell = shore_swell_scale();
    return surf;
}

/// Metres from the eye that breakers begin to fade at, and are gone: the map that
/// they come from goes on with the eye, and always reaches so far.
const SURF_FADES: vec2f = vec2f(240.0, 370.0);

/// The breakers that the depths round the eye tell of (`surf.rs`) at `place` in
/// the world, but for how deep it is there and what that does to them.
fn surf_told(world_xz: vec2f, place: vec4f) -> Surf {
    if water.surf < 0 { return surf_none(); }
    let told = ocean_phase.surf[water.surf];
    let at = vec2f(dot(told.points[0], place), dot(told.points[1], place));
    let near = 1.0 - smoothstep(SURF_FADES.x, SURF_FADES.y, distance(at, told.about.xy) * told.row.z);
    if near <= 0.0 || any(at < vec2f(0.0)) || any(at > vec2f(WATER_BED_SIDE - 1.0)) { return surf_none(); }
    let finer = f32(textureDimensions(shore_fields, 0).x) / WATER_BED_SIDE;
    let field = shore_texel((at + 0.5) * finer - 0.5, i32(told.row.y));
    let share = length(field.yz);
    if share <= 1e-4 { return surf_none(); }
    let way = told.points[0].xyz * field.y + told.points[1].xyz * field.z;
    var surf: Surf;
    surf.way = normalize((way * water_turn(world_xz)).xz);
    let clock = ocean_phase.surf_clock;
    surf.share = share * near * told.row.w * surf_exposure(surf.way, clock[1].xy);
    surf.travel = field.x;
    surf.shoal = field.w;
    surf.high = clock[1].z;
    surf.often = clock[0].x;
    surf.phases = clock[0].yz;
    surf.time = clock[0].w;
    surf.place = told.about.zw + at * told.row.z;
    surf.groups = 0.0015;
    // (On a planet the place is known to half a metre in an f32. This noise is
    // finer, so it counts from nearer by.)
    let begins = told.about.zw - 65536.0 * floor(told.about.zw / 65536.0);
    let fine = begins + at * told.row.z;
    surf.lump = 0.6 * value_noise(fine * 0.11) + 0.4 * value_noise(fine * 0.37 + vec2f(9.0));
    surf.swell = 1.0;
    return surf;
}

/// What the shores make of the sea at a place.
struct WaterSea {
    // How deep the water is there: 0 or less on land.
    depth: f32,
    // The share that each patch of the spectrum keeps of its waves.
    damp: vec4f,
    // The waves that break.
    wave: ShoreWave,
}

/// All of it at the place `world_xz` of the map. (Ask once and hand it on: it
/// costs a good part of the surface.)
fn water_sea(world_xz: vec2f) -> WaterSea {
    let calm = water_calm * vec4f(1.0, 1.0, 1.0, water_ripple);
    if water_has_shore() {
        let field = shore_field(world_xz, 0);
        let depth = max(-field.x, 0.0);
        let swell = smoothstep(2.0, 26.0, depth);
        let chop = smoothstep(0.0, 2.0, depth) * mix(0.55, 1.0, smoothstep(0.0, 10.0, depth));
        return WaterSea(-field.x, vec4f(swell, chop, chop, chop) * calm,
            shore_wave(surf_authored(world_xz, field)));
    }
    if water.bed < 0 { return WaterSea(WATER_DEEP, calm, shore_wave(surf_none())); }
    let place = vec4f(water_out(world_xz, 0.0), 1.0);
    let depth = water_bed_depth(place);
    var surf = surf_told(world_xz, place);
    var kept = water_waves_kept(depth);
    // The longest waves are those that break: what they are as breakers they
    // are not in the spectrum too.
    kept.x *= 1.0 - surf.share;
    surf.depth = depth;
    surf.edge = smoothstep(0.0, 0.6, depth);
    surf.share *= water_calm * surf.edge;
    return WaterSea(depth, calm * kept, shore_wave(surf));
}

/// How far the crest of a breaker leans out before its place, m.
fn shore_pitch(amplitude: f32, relative_height: f32, k: f32) -> f32 {
    let leans = 2.0 * amplitude * smoothstep(0.16, 0.28, relative_height)
        * (1.0 - smoothstep(0.4, 0.6, relative_height));
    return min(leans, 0.35 / (1.08 * max(k, 1e-4)));
}

/// Shallow-water trains on the travel time and depth of the shore.
fn shore_wave(surf: Surf) -> ShoreWave {
    var result = ShoreWave(vec3f(0.0), vec2f(0.0), 0.0, vec2f(0.0), vec4f(0.0), 0.0, 0.0);
    if surf.share <= 1e-4 { return result; }
    let depth = surf.depth;
    let dir = surf.way;
    let celerity = sqrt(9.81 * clamp(depth, 0.3, 14.0));
    // (So many seconds sooner or later: the crests of slow waves bend no more
    // than those of quick ones.)
    let brisk = surf.often / SURF_AUTHORED;
    let phase_noise = (value_noise(surf.place * 0.0042) * 9.0
                     + value_noise(surf.place * 0.011 + vec2f(7.0)) * 2.5) * brisk;
    let group = 0.45 + 0.55 * value_noise(surf.place * surf.groups
        + vec2f(surf.time * 0.021, -surf.time * 0.017));
    var compression = 0.85;
    for (var train = 0u; train < 2u; train++) {
        let omega = surf.often * select(1.0, SURF_SECOND, train == 1u);
        let k = omega / celerity;
        let amp_scale = select(1.0, 0.45, train == 1u);
        let amplitude_cap = (0.42 * max(depth, 0.0) + 0.14) * select(1.0, 0.5, train == 1u) * surf.edge;
        let amplitude = min(surf.high * amp_scale * surf.share * surf.shoal * group, amplitude_cap) * surf.swell;
        let phase = omega * surf.travel + surf.phases[train] + phase_noise * select(1.0, 1.37, train == 1u) + f32(train) * 2.1;
        let c = 0.5 + 0.5 * cos(phase);
        let s = sin(phase);
        let cp = pow(max(c, 1e-4), 0.6);
        let relative_height = amplitude / max(depth, 0.05);
        let cycle = floor((phase + HELIO_PI) / (2.0 * HELIO_PI));
        let early = value_noise(surf.place * 0.03 + vec2f(cycle * 7.3, cycle * 3.1 + f32(train) * 31.0));
        let breaking = smoothstep(0.12 + 0.14 * early, 0.3 + 0.2 * early, relative_height);
        let pitch = select(0.0, shore_pitch(amplitude, relative_height, k), train == 0u);
        compression -= 1.08 * pitch * k;
        let qak = min(compression, amplitude * k * 8.0);
        compression -= qak;
        result.displacement.y += amplitude * (2.0 * cp * c - 0.78);
        let c5 = c * c * c * c * c;
        let horizontal = (qak / max(k, 1e-4)) * s + pitch * c5 * c;
        result.displacement.x += dir.x * horizontal;
        result.displacement.z += dir.y * horizontal;
        let slope_scale = amplitude * k * 1.6 * cp * s
            / max(1.0 - qak * cos(phase) + 3.0 * pitch * k * c5 * s, 0.2);
        result.slope += dir * slope_scale;
        // JS uses mod(phase + PI, 2PI) - PI, equivalent to wrapping phase.
        let psi = atan2(sin(phase), cos(phase)) / brisk;
        if surf.lump < 0.0 {
            result.foam += breaking * smoothstep(-0.45, 0.0, psi) * exp(-max(psi, 0.0) * 0.8);
        } else {
            // The front of a wave that breaks is ragged, and thick and thin.
            let ragged = psi - 0.6 * (surf.lump - 0.5);
            result.foam += breaking * smoothstep(-0.45, 0.0, ragged) * exp(-max(ragged, 0.0) * 0.8)
                * mix(0.5, 1.1, surf.lump);
        }
        if train == 0u {
            // floor-based wrap is stable for negative travel time and keeps
            // the analytic foam-age envelope within [0, 2π).
            let phase_wrapped = phase - floor(phase / (2.0 * HELIO_PI)) * (2.0 * HELIO_PI);
            result.direction = dir;
            result.breaking = breaking * select(mix(0.5, 1.1, surf.lump), 1.0, surf.lump < 0.0);
            result.first_train = vec4f(amplitude, k, omega, phase);
            result.residual = smoothstep(0.18, 0.4, relative_height)
                * (0.3 + 0.45 * exp(-phase_wrapped * 0.4));
            if surf.lump >= 0.0 {
                // What broke leaves lace on the water until the next one comes,
                // for some seconds.
                result.residual = breaking * (0.8 + 0.4 * surf.lump)
                    * (0.4 + 0.6 * exp(-0.15 * phase_wrapped / omega));
            }
        }
    }
    return result;
}

/// Three geometric FFT bands, damped by authored shore depth, plus travelling
/// shore-wave displacement. The capillary band is intentionally omitted.
fn water_geometric_displacement(world_xz: vec2f, cell_size: f32, force_lod0: bool) -> vec3f {
    let sea = water_sea(world_xz);
    return sea.wave.displacement + water_wind_displacement(world_xz, sea.damp, cell_size, force_lod0);
}

/// Of that, what the spectrum makes, damped by `damp` (`WaterSea::damp`).
fn water_wind_displacement(world_xz: vec2f, damp: vec4f, cell_size: f32, force_lod0: bool) -> vec3f {
    var displacement = vec3f(0.0);
    for (var i = 0u; i < 3u; i++) {
        let patch_size = WATER_GEOMETRIC_PATCH_SIZES[i];
        let uv = fract((world_xz + water.phase[i]) / patch_size);
        var lod = 0.0;
        if !force_lod0 {
            lod = max(log2(max(cell_size, 1e-4) * 256.0 / patch_size) + 1.0, 0.0);
        }
        displacement += textureSampleLevel(ocean_displacement, water_samp, uv, i32(i), lod).xyz
            * damp[i];
    }
    return displacement;
}

fn water_surface_height_offset(world_xz: vec2f, cell_size: f32, force_lod0: bool) -> f32 {
    return water_geometric_displacement(world_xz, cell_size, force_lod0).y
        + water_change(world_xz).height;
}

/// The interface's height above the water at rest. Four fixed-point steps invert the lateral
/// choppiness before evaluating the vertical displacement, and what was done
/// to the water.
fn water_surface_height_at(
    world_xz: vec2f,
    cell_size: f32,
    force_lod0: bool,
    inversion_steps: u32,
) -> f32 {
    var param_xz = world_xz;
    for (var step = 0u; step < inversion_steps; step++) {
        let displacement = water_geometric_displacement(param_xz, cell_size, force_lod0);
        param_xz = world_xz - displacement.xz;
    }
    return water_surface_height_offset(param_xz, cell_size, force_lod0);
}
