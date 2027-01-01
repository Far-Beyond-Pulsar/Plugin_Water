// The depths of the waters round the eye (`beds.rs`): `WATER_BED_LEVELS` layers for each.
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
    // How far its crest has thrown its lip: 1 where that falls in, and on past it.
    curl: f32,
    // How far apart its points lie, of what they are in still water.
    drawn_out: f32,
    // 0 to 1: how early this crest breaks here, among others.
    early: f32,
    // What is there of waves that lie too close to be told apart (`shore_seen`):
    // the variance of their slope, and the share of them that is white.
    unseen: vec2f,
}

const WATER_GEOMETRIC_PATCH_SIZES: array<f32, 3> = array(600.0, 85.0, 12.0);

fn water_wave_amplitude(vol: WaterVolume) -> f32 {
    let headroom = min(water.below, water.above);
    return clamp(vol.wave_params.x, 0.0, max(headroom, 0.0));
}

/// Deeper than any wave reaches (`water_component::depths::DEEP`).
const WATER_DEEP: f32 = 300.0;
/// What is highest over a depth, as a share of it (`shallow::BREAKS`).
const WATER_BREAKS: f32 = 0.6;
/// Maps of a water (`beds::LEVELS`).
const WATER_BED_LEVELS: i32 = 3;

/// How deep the water at hand, which has a bed, is at `place` in the world: 0 or
/// less on land, `WATER_DEEP` where nothing tells.
fn water_bed_depth(place: vec4f) -> f32 {
    var depth = 0.0;
    // What the narrower map leaves to the wider: each fades out at its edge.
    var left = 1.0;
    for (var i = 0; i < WATER_BED_LEVELS && left > 0.0; i++) {
        if ocean_phase.beds[water.bed].row[i + 1] == 0.0 { continue; }
        let at = vec2f(dot(ocean_phase.beds[water.bed].points[2 * i], place),
                       dot(ocean_phase.beds[water.bed].points[2 * i + 1], place));
        let inside = min(min(at.x, at.y), WATER_BED_SIDE - 1.0 - max(at.x, at.y));
        let share = left * saturate(inside / (WATER_BED_SIDE / 16.0));
        if share <= 0.0 { continue; }
        depth += share * textureSampleLevel(water_beds, water_samp,
            (at + 0.5) / WATER_BED_SIDE, WATER_BED_LEVELS * water.bed + i, 0.0).x;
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
        var surf = surf_authored(world_xz, field);
        surf.share *= smoothstep(0.0, 0.6, -field.x);
        return WaterSea(-field.x, vec4f(swell, chop, chop, chop) * calm, shore_wave(surf));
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
    var wave = shore_wave(surf);
    // (The authored shores have the waves of their reference: no curls.)
    if wave.first_train.x > SHORE_CURLS_FROM {
        // How far a crest has curled goes by the depth where it is, not here: the
        // whole of its front does the same.
        let behind = clamp(shore_phase(wave), -2.4, 0.75) / wave.first_train.y;
        let crest = water_bed_depth(vec4f(water_out(world_xz + wave.direction * behind, 0.0), 1.0));
        let begins = 0.2 + 0.1 * wave.early;
        wave.curl = max((wave.first_train.x / max(crest, 0.05) - begins) / SHORE_CURL_TAKES, 0.0);
        // The lip is clear water until it falls in. Then the water before the crest
        // is white where it fell, and stays so as the rest of the wave breaks.
        wave.foam *= 1.0 - 0.7 * smoothstep(0.0, 0.3, wave.curl) * (1.0 - smoothstep(0.7, 1.0, wave.curl));
        let fell = smoothstep(0.75, 1.0, wave.curl) * exp(-0.8 * max(wave.curl - 1.0, 0.0))
            * smoothstep(SHORE_CURLS_FROM, SHORE_CURLS_WHOLE, wave.first_train.x);
        let phase = shore_phase(wave);
        wave.foam = max(wave.foam, fell * smoothstep(-1.5, -0.9, phase) * (1.0 - smoothstep(0.1, 0.8, phase)));
    }
    return WaterSea(depth, calm * kept, wave);
}

/// How far the crest of a breaker leans out before its place, m.
fn shore_pitch(amplitude: f32, relative_height: f32, k: f32) -> f32 {
    let leans = 2.0 * amplitude * smoothstep(0.16, 0.28, relative_height)
        * (1.0 - smoothstep(0.4, 0.6, relative_height));
    return min(leans, 0.35 / (1.08 * max(k, 1e-4)));
}

/// Shallow-water trains on the travel time and depth of the shore.
fn shore_wave(surf: Surf) -> ShoreWave {
    var result = ShoreWave(vec3f(0.0), vec2f(0.0), 0.0, vec2f(0.0), vec4f(0.0), 0.0, 0.0, 0.0, 1.0, 0.0, vec2f(0.0));
    if surf.share <= 1e-4 { return result; }
    let depth = surf.depth;
    let dir = surf.way;
    let celerity = sqrt(9.81 * clamp(depth, 0.3, 14.0));
    let brisk = surf.often / SURF_AUTHORED;
    let phase_noise = surf_bend(surf);
    let group = surf_group(surf);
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
        let drawn_out = max(1.0 - qak * cos(phase) + 3.0 * pitch * k * c5 * s, 0.2);
        let slope_scale = amplitude * k * 1.6 * cp * s / drawn_out;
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
            result.drawn_out = drawn_out;
            result.early = early;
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

/// `wave` for what sees it every `across` metres along its way, a pixel or a
/// vertex: where that is a good part of a wave its crests are not told apart, and
/// would crawl. What is left is a sea as rough and as white on the whole.
fn shore_seen(wave: ShoreWave, across: f32) -> ShoreWave {
    // (In radians of the wave.)
    let lost = smoothstep(1.0, 3.0, across * wave.first_train.y);
    if lost <= 0.0 { return wave; }
    var seen = wave;
    seen.displacement *= 1.0 - lost;
    seen.slope *= 1.0 - lost;
    seen.foam *= 1.0 - lost;
    let steep = wave.first_train.x * wave.first_train.y;
    // (A quarter of a wave that breaks is white.)
    seen.unseen = lost * vec2f(0.5 * steep * steep, 0.25 * wave.breaking);
    return seen;
}

/// How much higher a wave gets, of the depth, from where its crest begins to
/// throw a lip forward until that meets the water before it.
const SHORE_CURL_TAKES: f32 = 0.12;
/// The least amplitude, m, of a wave that curls.
const SHORE_CURLS_FROM: f32 = 0.2;
/// The amplitude, m, from which on it curls in full: along a crest that gets lower
/// the lip thins out.
const SHORE_CURLS_WHOLE: f32 = 0.65;
/// The phase where the lip ends, those where it begins behind and before it, and
/// how far (of the amplitude) it is thrown, falls, and the face under it is
/// hollowed.
const SHORE_LIP: f32 = -0.12;
const SHORE_LIP_BEGINS: vec2f = vec2f(0.75, -0.8);
const SHORE_LIP_THROWN: f32 = 2.4;
const SHORE_LIP_FALLS: f32 = 1.45;
const SHORE_FACE_HOLLOW: f32 = 2.4;

/// How much of the curl the surface shows where its points are `cell_size` apart:
/// none of a small wave, of one whose lip has fallen in, or too far off.
fn shore_curls(wave: ShoreWave, cell_size: f32) -> f32 {
    if wave.curl <= 0.0 { return 0.0; }
    return smoothstep(SHORE_CURLS_FROM, SHORE_CURLS_WHOLE, wave.first_train.x)
        * (1.0 - smoothstep(1.0, 1.9, wave.curl))
        * (1.0 - smoothstep(0.07, 0.15, cell_size * wave.first_train.y));
}

/// How much of what is seen at a place is the lip, 0 to 1.
fn shore_lip(wave: ShoreWave, cell_size: f32) -> f32 {
    let curls = shore_curls(wave, cell_size);
    if curls <= 0.0 { return 0.0; }
    let phase = shore_phase(wave);
    return curls * smoothstep(0.0, 0.3, wave.curl)
        * smoothstep(-1.2, SHORE_LIP_BEGINS.y, phase) * (1.0 - smoothstep(0.3, SHORE_LIP_BEGINS.x, phase));
}

/// How far the curl of a crest moves the surface at `phase` of the wave, along its
/// way and up. The lip goes over the face, so there is water over water: only what
/// is drawn has it, and nothing that asks how high the water is.
fn shore_curl_at(wave: ShoreWave, curls: f32, phase: f32) -> vec2f {
    let amplitude = wave.first_train.x * curls;
    let grown = min(wave.curl, 1.0);
    let behind = phase > SHORE_LIP;
    let lip = select(
        smoothstep(SHORE_LIP_BEGINS.y, SHORE_LIP, phase),
        1.0 - smoothstep(SHORE_LIP, SHORE_LIP_BEGINS.x, phase),
        behind,
    );
    let hollow = smoothstep(-2.4, -0.8, phase) * (1.0 - smoothstep(-0.8, 0.2, phase));
    return amplitude * vec2f(
        SHORE_LIP_THROWN * grown * lip - SHORE_FACE_HOLLOW * smoothstep(0.0, 0.6, grown) * hollow,
        // The top of the lip arches over what is under it.
        -SHORE_LIP_FALLS * grown * grown * pow(lip, select(2.3, 5.0, behind)),
    );
}

fn shore_phase(wave: ShoreWave) -> f32 {
    return atan2(sin(wave.first_train.w), cos(wave.first_train.w));
}

/// The curl's part of `wave`'s displacement.
fn shore_curl(wave: ShoreWave, cell_size: f32) -> vec3f {
    let curls = shore_curls(wave, cell_size);
    if curls <= 0.0 { return vec3f(0.0); }
    let moved = shore_curl_at(wave, curls, shore_phase(wave));
    return vec3f(wave.direction.x * moved.x, moved.y, wave.direction.y * moved.x);
}

/// The surface's slope with the curl in it, from `slope` without: the way that its
/// normal leans, and how far up that points, below 0 under the lip.
fn shore_curl_slope(wave: ShoreWave, cell_size: f32, slope: vec2f) -> vec3f {
    let curls = shore_curls(wave, cell_size);
    if curls <= 0.0 { return vec3f(slope, 1.0); }
    let phase = shore_phase(wave);
    let step = 0.04;
    let along = (shore_curl_at(wave, curls, phase - step) - shore_curl_at(wave, curls, phase + step))
        * wave.first_train.y / (2.0 * step * wave.drawn_out);
    return vec3f(slope + wave.direction * along.y, 1.0 + along.x);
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
    let param_xz = water_surface_from(world_xz, cell_size, force_lod0, inversion_steps);
    return water_surface_height_offset(param_xz, cell_size, force_lod0);
}

/// The place of still water whose water the surface at `world_xz` is, but for
/// a curl.
fn water_surface_from(
    world_xz: vec2f,
    cell_size: f32,
    force_lod0: bool,
    inversion_steps: u32,
) -> vec2f {
    var param_xz = world_xz;
    for (var step = 0u; step < inversion_steps; step++) {
        let displacement = water_geometric_displacement(param_xz, cell_size, force_lod0);
        param_xz = world_xz - displacement.xz;
    }
    return param_xz;
}

/// How many pieces the curled surface is cut into to ask what is over an eye.
const SHORE_CURL_PIECES: i32 = 32;

/// The point of the curled surface that began `x` metres along the wave's way
/// from where it is `base` high without the curl: how far along, and how high.
fn shore_curled_point(wave: ShoreWave, curls: f32, base: f32, x: f32) -> vec2f {
    let here = shore_phase(wave);
    let phase = here - x * wave.first_train.y / wave.drawn_out;
    let curl = shore_curl_at(wave, curls, atan2(sin(phase), cos(phase)));
    let rise = 2.0 * (pow(max(0.5 + 0.5 * cos(phase), 1e-4), 1.6)
        - pow(max(0.5 + 0.5 * cos(here), 1e-4), 1.6));
    return vec2f(x + curl.x, base + wave.first_train.x * rise + curl.y);
}

/// The height that says whether an eye at height `y` is under the water, where
/// it is `base` high without the curl: the first surface over an eye that is
/// in the water, else the highest one under it. A curl folds the surface, so
/// there can be water, air under its lip and water again, one over the other.
fn shore_curled_surface(wave: ShoreWave, curls: f32, base: f32, y: f32) -> f32 {
    if curls <= 0.0 { return base; }
    let reach = 2.5 * wave.first_train.x * curls;
    var last = shore_curled_point(wave, curls, base, -reach);
    var over = 0u;
    var lowest_over = 1e9;
    var highest_under = -1e9;
    for (var i = 1; i <= SHORE_CURL_PIECES; i++) {
        let next = shore_curled_point(wave, curls, base,
            reach * (2.0 * f32(i) / f32(SHORE_CURL_PIECES) - 1.0));
        if (last.x <= 0.0) != (next.x <= 0.0) {
            let height = mix(last.y, next.y, -last.x / (next.x - last.x));
            if height > y {
                over += 1u;
                lowest_over = min(lowest_over, height);
            } else {
                highest_under = max(highest_under, height);
            }
        }
        last = next;
    }
    return select(highest_under, lowest_over, (over & 1u) == 1u);
}

/// How near the water at rest an eye has to be, m, for the waves to say which
/// side of it the eye is on.
const WATER_EYE_NEAR: f32 = 24.0;

/// `shore_curled_surface` at the place `world_xz` of the map: what every test of
/// which side of the water an eye is on goes by.
fn water_surface_for_eye(world_xz: vec2f, y: f32, inversion_steps: u32) -> f32 {
    let param_xz = water_surface_from(world_xz, 0.0, true, inversion_steps);
    let base = water_surface_height_offset(param_xz, 0.0, true);
    let wave = water_sea(param_xz).wave;
    return shore_curled_surface(wave, shore_curls(wave, 0.0), base, y);
}
