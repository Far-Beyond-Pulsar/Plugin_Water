// The water the eye is in (marker `water_eye`), and the vertex stage of the
// passes that show it from there. It is the same for the whole picture, so it
// is found once for each corner and not for each pixel, and an eye out of the
// water leaves nothing to draw.
//
// A shader that includes it has `water_pick` and `water_shore_surface`, and the
// frame's cameras as `cameras: array<Camera, 2>`.

// Vertical distance over which entering the water ramps in, in metres. Without
// this the effect switches on the instant the camera crosses the plane, which
// pops hard exactly when the camera sits at the waterline with waves rolling
// over it.
const SUBMERGE_BLEND: f32 = 0.35;

struct WaterEye {
    // Its row (`water_take`), if `submersion` is not 0.
    volume:     u32,
    // From 0 out of the water to 1 well in it.
    submersion: f32,
    // The water's surface over the eye, on its map.
    surface:    f32,
}

// The interface's height at a place of the map, at the finest it is drawn: a
// picture's own detail must not move it.
fn water_surface_at(xz: vec2f) -> f32 {
    return water_surface_height_at(xz, 0.0, true, 4u);
}

fn water_eye(eye: vec3f) -> WaterEye {
    for (var i = 0u; i < water_volume_rows(arrayLength(&volumes)); i++) {
        if !water_volume_holds(volumes[i]) { continue; }
        water_take(volumes[i]);
        let at = water_at(eye);
        // A lake or pool has only an eye inside its box.
        if !water_contains(at) || water_is_dry(at) { continue; }
        // Against the displaced surface, not the water at rest: the test would
        // be wrong precisely when the eye is at the waterline.
        let surface = water_surface_for_eye(at.xz, at.y, 4u);
        let submersion = smoothstep(-SUBMERGE_BLEND, SUBMERGE_BLEND, surface - at.y);
        if submersion > 0.0 { return WaterEye(i, submersion, surface); }
    }
    return WaterEye(0u, 0.0, 0.0);
}

struct FromUnderWater {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) volume: u32,
    @location(2) @interpolate(flat) submersion: f32,
    @location(3) @interpolate(flat) surface: f32,
}

@vertex
fn vs_under_water(@builtin(vertex_index) index: u32) -> FromUnderWater {
    let eye = water_eye(cameras[0].position_near.xyz);
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    var out: FromUnderWater;
    // Out of the water: behind the far plane, all of it.
    out.position = vec4f(0.0, 0.0, 2.0, 1.0);
    if eye.submersion > 0.0 {
        out.position = vec4f(corner.x * 2.0 - 1.0, 1.0 - corner.y * 2.0, 0.0, 1.0);
    }
    out.uv = corner;
    out.volume = eye.volume;
    out.submersion = eye.submersion;
    out.surface = eye.surface;
    return out;
}
