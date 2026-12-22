//!use water_volume

// One indirect draw of the camera-centred surface grid per volume row
// (`surface_draws.rs`): the instance is the row, and the indices are only the
// grid's rings that reach the volume's box, so a lake costs the area it covers
// and not the whole grid. An ocean takes every ring. A row with no flat
// surface, or whose box is out of view, draws nothing.

struct SurfaceView {
    // The view's frustum planes, frame space.
    planes: array<vec4f, 6>,
    // xyz = the eye, w = how far the spectrum moves the surface (m).
    eye: vec4f,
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
@group(0) @binding(2) var<uniform> view: SurfaceView;
@group(0) @binding(3) var<storage, read_write> draws: array<DrawIndexed>;

// `make_top_grid`: its columns, and the radius past which a ring is the far
// skirt that `vs_main` does not scale with the eye's height.
const ANGULAR: u32 = 384u;
const UNSCALED_PAST: f32 = 6000.0;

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

// The first index of ring band `band`: band 0 is the fan about the centre,
// band `n` the ring of quads between radius `n - 1` and radius `n`.
fn band_start(band: u32) -> u32 {
    if band == 0u {
        return 0u;
    }
    return ANGULAR * 3u + (band - 1u) * ANGULAR * 6u;
}

fn surface_draw(row: u32) -> DrawIndexed {
    let nothing = DrawIndexed(0u, 0u, 0u, 0, row);
    if row >= water_volume_rows(arrayLength(&volumes)) {
        return nothing;
    }
    let vol = volumes[row];
    if !water_volume_live(vol) || water_volume_is_mesh(vol) {
        return nothing;
    }
    let bands = arrayLength(&radii);
    let whole = DrawIndexed(band_start(bands), 1u, 0u, 0, row);
    if vol.world_phase.z < 0.5 {
        return whole;
    }
    let rest = vol.bounds_max.w;
    let reach = view.eye.w + 2.0 * abs(vol.wave_params.x);
    let lo = vec3f(vol.bounds_min.x - reach, min(vol.bounds_min.y, rest - reach), vol.bounds_min.z - reach);
    let hi = vec3f(vol.bounds_max.x + reach, max(vol.bounds_max.y, rest + reach), vol.bounds_max.z + reach);
    if !in_frustum(lo, hi) {
        return nothing;
    }
    // The nearest and farthest the box lies from the eye across the ground:
    // the grid's vertices sit at those distances before the waves move them,
    // and a fragment is kept by that undisplaced point.
    let near_side = max(max(vol.bounds_min.xz - view.eye.xz, view.eye.xz - vol.bounds_max.xz), vec2f(0.0));
    let far_side = max(abs(vol.bounds_min.xz - view.eye.xz), abs(vol.bounds_max.xz - view.eye.xz));
    let nearest = length(near_side) * 0.999;
    let farthest = length(far_side) * 1.001;
    let grid_scale = max(1.0, abs(view.eye.y - rest) * 0.5);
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
    return DrawIndexed(band_start(last + 1u) - band_start(first), 1u, band_start(first), 0, row);
}

@compute @workgroup_size(1)
fn cs_surface_draws() {
    for (var row = 0u; row < arrayLength(&draws); row++) {
        draws[row] = surface_draw(row);
    }
}
