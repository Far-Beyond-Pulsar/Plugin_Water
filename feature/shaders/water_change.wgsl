// What was done to a water's surface (`helio_pass_water_sim::
// WATER_CHANGE_SNIPPET`, marker `water_change`; `changes.rs` draws it): how much
// higher or lower the water stands than it would, and where there is none of
// it. About the eye, on the water's own map (`water_at`), in layers each of
// which is coarser and wider than the one before.
//
// A shader that includes it has the maps at its own binding:
//     var water_changes: texture_2d_array<f32>;
// and asks about the water at hand (`water`).

const WATER_CHANGE_LEVELS: i32 = 3;
// Metres a texel of the first layer, and how many times that in each next one.
const WATER_CHANGE_TEXEL: f32 = 0.5;
const WATER_CHANGE_COARSER: f32 = 4.0;

struct WaterChange {
    // Metres the surface is over the water at rest.
    height: f32,
    foam:   f32,
    // How much of it is no surface: air, or other water.
    hole:   f32,
}

fn water_change_texel(level: i32) -> f32 {
    return WATER_CHANGE_TEXEL * pow(WATER_CHANGE_COARSER, f32(level));
}

// The finest layer that has the place `xz` and what is around it, or -1.
fn water_change_level(xz: vec2f) -> i32 {
    // (The last frame's maps may not have this water yet.)
    let layers = i32(textureNumLayers(water_changes));
    if water.changed < 0 || water.changed + WATER_CHANGE_LEVELS > layers { return -1; }
    let away = abs(xz - water.changed_about);
    let far = max(away.x, away.y);
    let half = 0.5 * f32(textureDimensions(water_changes).x) - 2.0;
    for (var level = 0; level < WATER_CHANGE_LEVELS; level++) {
        if far < half * water_change_texel(level) { return level; }
    }
    return -1;
}

// Where `xz` is in a layer, in texels.
fn water_change_place(xz: vec2f, level: i32) -> vec2f {
    let half = 0.5 * f32(textureDimensions(water_changes).x);
    return (xz - water.changed_about) / water_change_texel(level) + half;
}

fn water_change_in(xz: vec2f, level: i32) -> WaterChange {
    let at = water_change_place(xz, level) - 0.5;
    let f = at - floor(at);
    // (Held to the texture: a driver that runs both sides of a branch reads
    // it for places outside of every layer too.)
    let last = vec2f(textureDimensions(water_changes)) - 2.0;
    let base = vec2i(clamp(floor(at), vec2f(0.0), last));
    let layer = max(water.changed + level, 0);
    let near = mix(textureLoad(water_changes, base, layer, 0).xyz,
        textureLoad(water_changes, base + vec2i(1, 0), layer, 0).xyz, f.x);
    let far = mix(textureLoad(water_changes, base + vec2i(0, 1), layer, 0).xyz,
        textureLoad(water_changes, base + vec2i(1, 1), layer, 0).xyz, f.x);
    let all = mix(near, far, f.y);
    return WaterChange(all.x, all.y, all.z);
}

fn water_change(xz: vec2f) -> WaterChange {
    let level = water_change_level(xz);
    if level < 0 { return WaterChange(0.0, 0.0, 0.0); }
    return water_change_in(xz, level);
}

// How the changed surface climbs along the map.
fn water_change_slope(xz: vec2f) -> vec2f {
    let level = water_change_level(xz);
    if level < 0 { return vec2f(0.0); }
    let step = water_change_texel(level);
    let x = vec2f(step, 0.0);
    return vec2f(
        water_change_in(xz + x, level).height - water_change_in(xz - x, level).height,
        water_change_in(xz + x.yx, level).height - water_change_in(xz - x.yx, level).height,
    ) / (2.0 * step);
}

// Whether there is no water at a place under its level: in a pit it has not
// filled, or in a room under its bed. `at` is of `water_at`.
fn water_is_dry(at: vec3f) -> bool {
    let level = water_change_level(at.xz);
    if level < 0 { return false; }
    let texel = vec2i(floor(water_change_place(at.xz, level)));
    let here = textureLoad(water_changes, texel, water.changed + level, 0);
    return at.y < here.w;
}
