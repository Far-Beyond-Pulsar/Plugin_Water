// Where the water lies (`helio_pass_water_sim::WATER_PLACE_SNIPPET`, marker
// `water_place`; `places.rs` writes it): flat over the world, or round a
// planet's centre.
//
// Waves, foam and caustics are patterns on a flat map, and what they do to
// light is worked out in the world. `water_at` takes a point of the world to
// the map (its place there as x and z, its height above the water at rest as
// y) and `water_out` back; `water_turn` turns a direction told on the map at a
// place into the world. The map is laid from the point under the eye along the
// water's great circles, so near the eye it is the surface unrolled. For flat
// water, whose curve is 0, all of them are what the flat formulas say.
//
// A shader that includes it has this at its own binding:
//     var<uniform> ocean_phase: WaterPlaces;
// and calls `water_take` with a volume before it asks about its water.

struct WaterRound {
    // The map's axes in the world: x, up, z. Their w: the volume's source row
    // + 1 (0: no more rounds), 1 / the water's radius, 1 if it is a lake.
    x:     vec4f,
    up:    vec4f,
    z:     vec4f,
    // xyz = where the map begins, on the water at rest; w = how far below that
    // the volume ends.
    start: vec4f,
    // The waves' phase there, x and z for each of the four patches.
    phase: array<vec4f, 2>,
    // xy = half a lake's size on the map, z = how far above the water at rest
    // the volume ends, w = how far the surface is drawn, along it.
    size:  vec4f,
}

// How deep a water is, in up to three maps, each wider than the one before
// (`beds.rs`).
struct WaterBed {
    // x = the volume's source row + 1 (0: no more), yzw = 1 for each map there is.
    row:    vec4f,
    // Two for each map: a place's point in it is their products with the place.
    points: array<vec4f, 6>,
}

// Where the waves break on the shores of a water round the eye (`surf.rs`).
struct WaterSurf {
    // x = the volume's source row + 1 (0: no more).
    row:  vec4f,
    // The narrower first.
    maps: array<WaterSurfMap, 2>,
}

struct WaterSurfMap {
    // x = its layer in the shore fields, y = metres from one of its points to the
    // next, z = what share of its breakers there is now (0: no map).
    its:    vec4f,
    // A place's point in the map is their products with the place.
    points: array<vec4f, 2>,
    // xy = where the eye is in it, zw = where it begins, m.
    about:  vec4f,
}

struct WaterPlaces {
    // The phase of flat water: x and z of the world's origin in each patch.
    patches: array<vec4f, 4>,
    rounds:  array<WaterRound, 8>,
    // The waters something was done to (`changes.rs`): x = the volume's source
    // row + 1 (0: no more), y = its first layer in the maps of that, zw = the
    // middle of those maps, on the water's.
    changes: array<vec4f, 4>,
    // x = how far the waves lean over (`OceanSpectrum::choppiness`) where they
    // are those of the wind that blows, and break as it makes them; 0 where they
    // are an authored sea's. y = how high above the rest they run up a shore, m.
    waves:   vec4f,
    // What shallow ground needs to know of them: the peaks (radians a second) of
    // the wind's and of the swell's, and their significant heights (m); then
    // where the second to the last of the patches have most of theirs.
    sea:     array<vec4f, 2>,
    beds:    array<WaterBed, 4>,
    surf:    array<WaterSurf, 4>,
    // The time of the breakers: how often they come (radians a second), how far
    // the first and the second train have come (radians), and seconds; then the
    // way that the sea goes on its map, and half its height in deep water (m).
    surf_clock: array<vec4f, 2>,
}

struct WaterPlace {
    axes:    mat3x3f,
    start:   vec3f,
    curve:   f32,
    phase:   array<vec2f, 4>,
    // A lake's edges on the map.
    lo:      vec2f,
    hi:      vec2f,
    // How far the volume goes below and above the water at rest.
    below:   f32,
    above:   f32,
    // How far the surface is drawn, along it (round water without edges).
    reach:   f32,
    bounded: bool,
    // The first of its maps of what was done to it (`water_change`), or -1; and
    // their middle.
    changed: i32,
    changed_about: vec2f,
    // Which of `WaterPlaces::beds` is its own, or -1; and which of `surf`.
    bed:     i32,
    surf:    i32,
}

var<private> water: WaterPlace;

// The round water of `vol`, or `WATER_MAX_VOLUMES` where it is flat.
fn water_round(vol: WaterVolume) -> u32 {
    let row = vol.glow_source.w;
    for (var i = 0u; i < WATER_MAX_VOLUMES; i++) {
        let of_row = ocean_phase.rounds[i].x.w;
        if of_row == 0.0 { break; }
        if of_row == row { return i; }
    }
    return WATER_MAX_VOLUMES;
}

fn water_place(vol: WaterVolume) -> WaterPlace {
    var place: WaterPlace;
    place.changed = -1;
    for (var i = 0u; i < 4u; i++) {
        let of_row = ocean_phase.changes[i].x;
        if of_row == 0.0 { break; }
        if of_row == vol.glow_source.w {
            place.changed = i32(ocean_phase.changes[i].y);
            place.changed_about = ocean_phase.changes[i].zw;
        }
    }
    place.bed = -1;
    for (var i = 0u; i < 4u; i++) {
        let of_row = ocean_phase.beds[i].row.x;
        if of_row == 0.0 { break; }
        if of_row == vol.glow_source.w { place.bed = i32(i); }
    }
    place.surf = -1;
    for (var i = 0u; i < 4u; i++) {
        let of_row = ocean_phase.surf[i].row.x;
        if of_row == 0.0 { break; }
        if of_row == vol.glow_source.w { place.surf = i32(i); }
    }
    let i = water_round(vol);
    if i < WATER_MAX_VOLUMES {
        let r = ocean_phase.rounds[i];
        place.axes = mat3x3f(r.x.xyz, r.up.xyz, r.z.xyz);
        place.start = r.start.xyz;
        place.curve = r.up.w;
        place.phase = array<vec2f, 4>(r.phase[0].xy, r.phase[0].zw, r.phase[1].xy, r.phase[1].zw);
        place.lo = -r.size.xy;
        place.hi = r.size.xy;
        place.below = r.start.w;
        place.above = r.size.z;
        place.reach = r.size.w;
        place.bounded = r.z.w > 0.5;
        return place;
    }
    let rest = vol.bounds_max.w;
    place.axes = mat3x3f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    place.start = vec3f(0.0, rest, 0.0);
    for (var i = 0u; i < 4u; i++) {
        place.phase[i] = ocean_phase.patches[i].xy;
    }
    place.lo = vol.bounds_min.xz;
    place.hi = vol.bounds_max.xz;
    place.below = rest - vol.bounds_min.y;
    place.above = vol.bounds_max.y - rest;
    place.bounded = vol.shape.z >= 0.5;
    return place;
}

// sin(x) / x.
fn water_sinc(x: f32) -> f32 {
    return select(sin(x) / x, 1.0 - x * x / 6.0, abs(x) < 1e-2);
}

fn water_at_in(place: WaterPlace, point: vec3f) -> vec3f {
    let q = (point - place.start) * place.axes;
    let k = place.curve;
    // |q + up / k| - 1 / k, without the difference of two large numbers.
    let height = (2.0 * q.y + k * dot(q, q)) / (length(k * q + vec3f(0.0, 1.0, 0.0)) + 1.0);
    let across = k * length(q.xz);
    let down = 1.0 + k * q.y;
    let stretch = select(atan2(across, down) / across, 1.0 / down, across < 1e-4 * down);
    return vec3f(q.x * stretch, height, q.z * stretch);
}

fn water_at(point: vec3f) -> vec3f {
    return water_at_in(water, point);
}

fn water_out(xz: vec2f, height: f32) -> vec3f {
    let k = water.curve;
    let angle = k * length(xz);
    let half = water_sinc(0.5 * angle);
    let flat = xz * water_sinc(angle) * (1.0 + k * height);
    let y = height * cos(angle) - 0.5 * k * dot(xz, xz) * half * half;
    return water.start + water.axes * vec3f(flat.x, y, flat.y);
}

fn water_turn(xz: vec2f) -> mat3x3f {
    let k = water.curve;
    let far = length(xz);
    let angle = k * far;
    let s = k * water_sinc(angle) * xz;                       // sin(angle) toward xz
    let c = cos(angle);
    let t = 0.5 * k * k * water_sinc(0.5 * angle) * water_sinc(0.5 * angle); // (1 - cos) / far^2
    return water.axes * mat3x3f(
        vec3f(1.0 - t * xz.x * xz.x, -s.x, -t * xz.x * xz.y),
        vec3f(s.x, c, s.y),
        vec3f(-t * xz.x * xz.y, -s.y, 1.0 - t * xz.y * xz.y),
    );
}

// Up at `point`.
fn water_up(point: vec3f) -> vec3f {
    return normalize(water.curve * (point - water.start) + water.axes[1]);
}

// How far along `dir` from `origin` (`water_at`), under the surface, the water's
// height is `height`. Far more than any ray where it never is.
fn water_exit(origin: vec3f, dir: vec3f, height: f32) -> f32 {
    let k = water.curve;
    let b = dot(dir, water_turn(origin.xz)[1]) * (1.0 + k * origin.y);
    let c = (height - origin.y) * (2.0 + k * (height + origin.y));
    let d = b + sqrt(max(b * b + k * c, 0.0));
    return select(1e9, c / d, d > 1e-4);
}

// Whether the water's surface goes over the place `xz` of its map: everywhere
// but past a lake's edges.
fn water_covers(xz: vec2f) -> bool {
    return !water.bounded || (all(xz >= water.lo) && all(xz <= water.hi));
}

// Whether the volume holds what is at `at` (`water_at`): the sea has no floor
// or sides, a lake ends at its box.
fn water_contains(at: vec3f) -> bool {
    return !water.bounded || (water_covers(at.xz) && at.y >= -water.below);
}

fn water_is_round() -> bool {
    return water.curve > 0.0;
}

// Whether ground at view depth `ground` hides water at view depth `surface`
// (both as the frame's depths tell them). The ground wins a tie, and by a
// little more than the two can differ in where they lie on each other: what
// lays the clouds and the fog over the frame takes a pixel for water where the
// surface's stored depth is the nearer one, so water let through behind the
// ground is taken for ground, and shows through every cloud.
fn water_behind(surface: f32, ground: f32) -> bool {
    return ground - surface < max(0.002, 1e-6 * surface);
}
