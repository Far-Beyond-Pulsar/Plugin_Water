//!use helio_prelude
//!use water_volume
//!use water_place
//!use water_change
//!use water_surf
//!use water_shore_surface

// One indirect draw of the camera-centred surface grid per volume row
// (`surface_draws.rs`): the instance is the row, and the indices are only the
// grid's rings that reach the volume's box, so a lake costs the area it covers
// and not the whole grid. An ocean takes every ring. A row with no flat
// surface, or whose box is out of view, draws nothing. One row a volume for the
// frame's own view, then for each portal that may show water.
//
// It also finds how high each water's surface stands over the frame's own eye,
// which every pixel and every droplet of the frame asks.

struct SurfaceView {
    // The view's frustum planes, frame space.
    planes: array<vec4f, 6>,
    // xyz = the eye, w = how far the spectrum moves the surface (m).
    eye: vec4f,
    // Which it is (`helio_view`).
    index: u32,
}

struct DrawIndexed {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

@group(0) @binding(0) var<storage, read> volumes: array<WaterVolume>;
@group(0) @binding(1) var<storage, read> radii: array<f32>;
@group(0) @binding(2) var<storage, read> views: array<SurfaceView>;
@group(0) @binding(3) var<storage, read_write> draws: array<DrawIndexed>;
@group(0) @binding(4) var<uniform> ocean_phase: WaterPlaces;
@group(0) @binding(5) var ocean_displacement: texture_2d_array<f32>;
@group(0) @binding(6) var water_samp: sampler;
@group(0) @binding(7) var water_changes: texture_2d_array<f32>;
// By row: the surface over the eye, on the water's map.
@group(0) @binding(8) var<storage, read_write> eye_surfaces: array<f32>;

// `make_top_grid`: its columns, and the radius past which a ring is the far
// skirt that `vs_main` does not scale with the eye's height.
const ANGULAR: u32 = 384u;
const UNSCALED_PAST: f32 = 6000.0;

var<private> view: SurfaceView;

fn in_frustum(lo: vec3f, hi: vec3f) -> bool {
    for (var i = 0u; i < 6u; i++) {
        let plane = view.planes[i];
        let farthest = select(lo, hi, plane.xyz >= vec3f(0.0));
        if dot(plane.xyz, farthest) + plane.w < 0.0 {
            return false;
        }
    }
    return true;
}

fn sphere_in_frustum(middle: vec3f, radius: f32) -> bool {
    for (var i = 0u; i < 6u; i++) {
        let plane = view.planes[i];
        if dot(plane.xyz, middle) + plane.w < -radius {
            return false;
        }
    }
    return true;
}

// The first index of ring band `band`: band 0 is the fan about the centre,
// band `n` the ring of quads between radius `n - 1` and radius `n`.
fn band_start(band: u32) -> u32 {
    if band == 0u {
        return 0u;
    }
    return ANGULAR * 3u + (band - 1u) * ANGULAR * 6u;
}

fn surface_draw(row: u32) -> DrawIndexed {
    // The instance tells both (`vs_main`).
    let instance = view.index * WATER_MAX_VOLUMES + row;
    let nothing = DrawIndexed(0u, 0u, 0u, 0, instance);
    if row >= water_volume_rows(arrayLength(&volumes)) {
        return nothing;
    }
    let vol = volumes[row];
    if !water_volume_live(vol) || water_volume_is_mesh(vol) {
        return nothing;
    }
    let bands = arrayLength(&radii);
    let whole = DrawIndexed(band_start(bands), 1u, 0u, 0, instance);
    water = water_place(vol);
    let reach = view.eye.w + 2.0 * abs(vol.wave_params.x);
    if !water.bounded {
        // A sea about a planet that is behind the eye is not drawn.
        if water_is_round() {
            let radius = 1.0 / water.curve;
            if !sphere_in_frustum(water.start - water.axes[1] * radius, radius + reach) {
                return nothing;
            }
        }
        return whole;
    }
    if water_is_round() {
        // (Its corners lie lower than its middle, by less than its size.)
        let far = length(vec3f(water.hi, max(water.below, water.above))) + reach;
        if !sphere_in_frustum(water.start, far) {
            return nothing;
        }
    } else {
        let rest = vol.bounds_max.w;
        let lo = vec3f(vol.bounds_min.x - reach, min(vol.bounds_min.y, rest - reach), vol.bounds_min.z - reach);
        let hi = vec3f(vol.bounds_max.x + reach, max(vol.bounds_max.y, rest + reach), vol.bounds_max.z + reach);
        if !in_frustum(lo, hi) {
            return nothing;
        }
    }
    // The nearest and farthest the box lies from the eye across the ground:
    // the grid's vertices sit at those distances before the waves move them,
    // and a fragment is kept by that undisplaced point.
    let eye = water_at(view.eye.xyz);
    let near_side = max(max(water.lo - eye.xz, eye.xz - water.hi), vec2f(0.0));
    let far_side = max(abs(water.lo - eye.xz), abs(water.hi - eye.xz));
    let nearest = length(near_side) * 0.999;
    let farthest = length(far_side) * 1.001;
    let grid_scale = max(1.0, abs(eye.y) * 0.5);
    var first = bands;
    var last = 0u;
    var inner = 0.0;
    for (var band = 0u; band < bands; band++) {
        let radius = radii[band];
        let outer = radius * select(grid_scale, 1.0, radius > UNSCALED_PAST);
        // (0.999: a quad's inner edge is a chord, a little inside its radius.)
        if max(inner, outer) >= nearest && min(inner, outer) * 0.999 <= farthest {
            first = min(first, band);
            last = band;
        }
        inner = outer;
    }
    if first >= bands {
        return nothing;
    }
    return DrawIndexed(band_start(last + 1u) - band_start(first), 1u, band_start(first), 0, instance);
}

// 0 where nothing asks: the eye is far from that water, and so is its surface.
fn eye_surface(row: u32) -> f32 {
    if row >= water_volume_rows(arrayLength(&volumes)) {
        return 0.0;
    }
    let vol = volumes[row];
    if !water_volume_live(vol) || water_volume_is_mesh(vol) {
        return 0.0;
    }
    water_take(vol);
    let eye = water_at(view.eye.xyz);
    if abs(eye.y) >= WATER_EYE_NEAR {
        return 0.0;
    }
    return water_surface_for_eye(eye.xz, eye.y, 4u);
}

@compute @workgroup_size(1)
fn cs_surface_draws(@builtin(workgroup_id) which: vec3u) {
    view = views[which.x];
    for (var row = 0u; row < WATER_MAX_VOLUMES; row++) {
        draws[which.x * WATER_MAX_VOLUMES + row] = surface_draw(row);
        // (Seen or not: spray flies over water that is out of view.)
        if view.index == 0u {
            eye_surfaces[row] = eye_surface(row);
        }
    }
}
