//!use water_volume
//!use water_place

// Draws what was done to the waters into their maps (`changes.rs`): squares of
// points, from above, where they are on the water's map.

struct Point {
    place:     vec3f,
    rise:      f32,
    foam:      f32,
    hole:      f32,
    // Under this height over the water at rest it is dry.
    dry_under: f32,
    unused:    f32,
}

struct Square {
    // Its axes in the world, and where it is in the frame's space.
    x:      vec3f,
    // The water's source row + 1.
    row:    f32,
    up:     vec3f,
    // Its first point.
    first:  u32,
    z:      vec3f,
    // How many seconds ago it is drawn.
    behind: f32,
    start:  vec3f,
    unused: f32,
}

@group(0) @binding(0) var<storage, read> volumes: array<WaterVolume>;
@group(0) @binding(1) var<uniform> ocean_phase: WaterPlaces;
@group(0) @binding(2) var<storage, read> points: array<Point>;
@group(0) @binding(3) var<storage, read> squares: array<Square>;
// x = 1 / half the width of this layer, metres.
@group(1) @binding(0) var<uniform> layer: vec4f;

struct Out {
    @builtin(position) position: vec4f,
    @location(0) change: vec4f,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32, @builtin(instance_index) instance: u32) -> Out {
    let square = squares[instance];
    let rows = water_volume_rows(arrayLength(&volumes));
    var row = rows;
    for (var i = 0u; i < rows; i++) {
        if volumes[i].glow_source.w == square.row && water_volume_live(volumes[i]) { row = i; }
    }
    water = water_place(volumes[min(row, rows - 1u)]);
    let point = points[square.first + index];
    let world = square.start + mat3x3f(square.x, square.up, square.z) * point.place;
    let at = water_at(world);
    let across = (at.xz - water.changed_about) * layer.x;
    var out: Out;
    out.position = vec4f(across.x, -across.y, 0.0, 1.0);
    // Its water is not among those that are drawn.
    if row == rows { out.position = vec4f(0.0, 0.0, 2.0, 1.0); }
    out.change = vec4f(at.y - point.rise * square.behind, point.foam, point.hole, point.dry_under);
    return out;
}

@fragment
fn fs_main(in: Out) -> @location(0) vec4f {
    return in.change;
}
