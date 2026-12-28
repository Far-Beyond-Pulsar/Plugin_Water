// The crust that cools on a fluid that gives light by itself, such as lava
// (`helio_water_api::SurfaceLook::crust`; marker `water_crust`): dark plates,
// wide bright cracks between them, and fine ones in them. Needs
// `helio_prelude`. Only a surface with a crust pays for it.

/// The part of a crusted surface that is cracks, by how bright they are
/// (`SurfaceLook::CRACKS`).
const WATER_CRACKS: f32 = 0.13;
/// Metres a second at which most of a crust is broken up
/// (`SurfaceLook::CRUST_BREAKS`).
const WATER_CRUST_BREAKS: f32 = 0.5;
/// Metres across the plates, and across those the fine cracks part.
const WATER_PLATES: f32 = 2.2;
const WATER_PLATES_FINE: f32 = 0.7;

/// How far `p` is from the nearest side of the cell it is in, of cells one
/// across around a point each.
fn water_cell_side(p: vec2f, seed: u32) -> f32 {
    let first = floor(p);
    var points: array<vec2f, 9>;
    var own = vec2f(9.0);
    for (var i = 0u; i < 9u; i++) {
        let step = vec2f(f32(i % 3u), f32(i / 3u)) - vec2f(1.0);
        let cell = vec2<u32>(vec2<i32>(first + step));
        let random = helio_pcg(cell.x + helio_pcg(cell.y + seed));
        let at = step + vec2f(f32(random & 0xffffu), f32(random >> 16u)) / 65535.0 - (p - first);
        points[i] = at;
        if dot(at, at) < dot(own, own) { own = at; }
    }
    var side = 9.0;
    for (var i = 0u; i < 9u; i++) {
        let across = points[i] - own;
        let apart = length(across);
        if apart > 1e-4 { side = min(side, dot(0.5 * (points[i] + own), across) / apart); }
    }
    return side;
}

/// How bright the cracks of a crust are at a place, 0 to 1. `footprint`: metres
/// from one pixel to the next. A crack is never narrower, only dimmer, and
/// far away there is as much as on average.
fn water_cracks(xz: vec2f, footprint: f32) -> f32 {
    let bent = xz + 0.3 * sin(xz.yx * 1.7 + vec2f(0.7, 2.9)) + 0.09 * sin(xz.yx * 5.3 + vec2f(4.1, 1.3));
    let width = 0.13 + 0.11 * sin(xz.x * 0.9 + 1.3 * sin(xz.y * 0.7));
    let seen = max(width, footprint);
    let wide = saturate(1.0 - water_cell_side(bent / WATER_PLATES, 0u) * WATER_PLATES / seen);
    let seen_fine = max(0.06, footprint);
    let fine = saturate(1.0 - water_cell_side(bent / WATER_PLATES_FINE, 7u) * WATER_PLATES_FINE / seen_fine);
    let cracks = max(
        wide * wide * (3.0 - 2.0 * wide) * width / seen,
        0.12 * fine * 0.06 / seen_fine,
    );
    return mix(cracks, WATER_CRACKS, smoothstep(0.1, 0.6, footprint));
}
