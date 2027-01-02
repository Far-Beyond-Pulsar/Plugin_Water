//! The volume row's coverage tests (`water_volume.wgsl`) on a GPU, the
//! software adapter (`force_fallback_adapter`), as the water passes run them.
//!
//! Regression: the rows past the placed volumes are zero, and a zero row read
//! as an unbounded ocean at the frame origin's height, so with only a lake or
//! a mesh surface (a river) in the scene every eye below the frame origin's
//! height was "under water": the underwater pass drew the whole picture with
//! the zero row's empty medium, black.

#![expect(clippy::disallowed_methods)]

use wgpu::util::DeviceExt;

const ROW_FLOATS: usize = 64;

const SNIPPETS: [helio_core::shader::ShaderSnippet; 3] = [
    helio_pass_water_sim::WATER_VOLUME_SNIPPET,
    helio_pass_water_sim::WATER_PLACE_SNIPPET,
    helio_pass_water_sim::WATER_PICK_SNIPPET,
];

/// Runs `source`'s `main` over `rows` (binding 0) and `points` (binding 1, when
/// the shader reads them), and returns the `words` it writes at binding 2.
fn run(
    source: &str,
    snippets: &[helio_core::shader::ShaderSnippet],
    rows: &[[f32; ROW_FLOATS]],
    points: Option<&[[f32; 4]]>,
    words: usize,
    dispatch: (u32, u32),
) -> Option<Vec<u32>> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let Ok(adapter) = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                force_fallback_adapter: true,
                ..Default::default()
            })
            .await
        else {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_SOFTWARE_ADAPTER: water volume rows");
            return None;
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .expect("software device");
        let shader = helio_core::shader::module_with(
            &device,
            "Water volume rows regression",
            source,
            snippets,
        );
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let rows_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(rows),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let points_buf = points.map(|points| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(points),
                usage: wgpu::BufferUsages::STORAGE,
            })
        });
        let size = (words * 4) as u64;
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: rows_buf.as_entire_binding(),
        }];
        if let Some(points_buf) = &points_buf {
            entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: points_buf.as_entire_binding(),
            });
        }
        entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: output.as_entire_binding(),
        });
        // Every volume here is flat.
        let places = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: helio_pass_water_sim::PLACES_BYTES,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 3,
            resource: places.as_entire_binding(),
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(dispatch.0, dispatch.1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
        queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).unwrap();
        });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let data = readback.slice(..).get_mapped_range().unwrap();
        let result = bytemuck::cast_slice::<u8, u32>(&data).to_vec();
        drop(data);
        readback.unmap();
        Some(result)
    })
}

/// The coverage of four points for every row of `rows`: bit 0 covers, bit 1
/// contains, bit 2 live, bit 3 mesh.
fn evaluate(rows: &[[f32; ROW_FLOATS]], points: &[[f32; 4]]) -> Option<Vec<u32>> {
    let source = r#"//!use water_volume
//!use water_place
//!use water_pick
@group(0) @binding(0) var<storage, read> volumes: array<WaterVolume>;
@group(0) @binding(1) var<storage, read> points: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(3) var<uniform> ocean_phase: WaterPlaces;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let vol = volumes[id.x];
    let p = points[id.y].xyz;
    var bits = 0u;
    water = water_place(vol);
    let holds = water_volume_holds(vol);
    if holds && water_covers(p.xz) { bits |= 1u; }
    if holds && water_contains(water_at(p)) { bits |= 2u; }
    if water_volume_live(vol) { bits |= 4u; }
    if water_volume_is_mesh(vol) { bits |= 8u; }
    output[id.x * arrayLength(&points) + id.y] = bits;
}
"#;
    run(
        source,
        &SNIPPETS,
        rows,
        Some(points),
        rows.len() * points.len(),
        (rows.len() as u32, points.len() as u32),
    )
}

/// A row with the box `min..max` (rest height `rest`), bounded or not, and a
/// mesh surface's mark (`shape.w`).
fn row(
    min: [f32; 3],
    max: [f32; 3],
    rest: f32,
    bounded: bool,
    mesh_row: Option<u32>,
) -> [f32; ROW_FLOATS] {
    let mut r = [0.0; ROW_FLOATS];
    r[0..3].copy_from_slice(&min);
    r[4..7].copy_from_slice(&max);
    r[7] = rest;
    r[62] = if bounded { 1.0 } else { 0.0 };
    r[63] = mesh_row.map_or(0.0, |row| row as f32 + 1.0);
    r
}

#[test]
fn only_placed_flat_volumes_hold_water() {
    let rows = [
        // unused rows past the placed ones: zero
        [0.0; ROW_FLOATS],
        // a river given as a mesh, its box around the whole map
        row(
            [-60_000.0, -1000.0, -60_000.0],
            [60_000.0, 1000.0, 60_000.0],
            0.0,
            true,
            Some(5),
        ),
        // a lake: a bounded box
        row([-10.0, -5.0, -10.0], [10.0, 5.0, 10.0], 0.0, true, None),
        // an ocean: unbounded
        row(
            [-100.0, -10.0, -100.0],
            [100.0, 50.0, 100.0],
            0.0,
            false,
            None,
        ),
    ];
    let points = [
        // an eye below the frame origin's height, far from the lake
        [500.0, -136.0, 300.0, 0.0],
        // a point under the lake's surface, inside its box
        [1.0, -1.0, 1.0, 0.0],
    ];
    let Some(bits) = evaluate(&rows, &points) else {
        return;
    };
    let at = |r: usize, p: usize| bits[r * points.len() + p];
    for p in 0..points.len() {
        assert_eq!(at(0, p), 0, "a zero row is no water at all (point {p})");
        assert_eq!(
            at(1, p) & 3,
            0,
            "a mesh surface has no flat surface or medium (point {p})"
        );
        assert_eq!(at(1, p) & 12, 12, "the mesh row is live and a mesh");
    }
    assert_eq!(at(2, 0), 4, "the lake does not reach the far eye");
    assert_eq!(at(2, 1), 4 | 2 | 1, "a point in the lake is in it");
    assert_eq!(
        at(3, 0),
        4 | 2 | 1,
        "an ocean covers and holds everything below the eye"
    );
}

/// A host's buffer may be longer than the volumes (rows indexed by entity):
/// the shaders' loops over it stop at `MAX_SIM_VOLUMES`.
#[test]
fn rows_past_the_volume_limit_are_not_walked() {
    let limit = helio_pass_water_sim::MAX_SIM_VOLUMES as usize;
    let covering = |lake_row: usize| {
        let mut rows = vec![[0.0; ROW_FLOATS]; limit + 4];
        rows[lake_row] = row([-10.0, -5.0, -10.0], [10.0, 5.0, 10.0], 0.0, true, None);
        pick(&rows, &[[0.0, -1.0, 0.0, 0.0]]).map(|picked| picked[0][1])
    };
    let Some(last) = covering(limit - 1) else {
        return;
    };
    assert_eq!(last, limit as u32 - 1, "the last volume row is read");
    assert_eq!(
        covering(limit + 2),
        Some(limit as u32),
        "a row past it is not"
    );
}

/// Every loop over the volumes' rows is bounded by `water_volume_rows`, whose
/// limit is the Rust one.
#[test]
fn every_loop_over_the_rows_is_bounded() {
    let limit = format!(
        "const WATER_MAX_VOLUMES: u32 = {}u;",
        helio_pass_water_sim::MAX_SIM_VOLUMES
    );
    assert!(include_str!("../shaders/water_volume.wgsl").contains(&limit));
    let shaders = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    for entry in std::fs::read_dir(shaders).expect("shader folder") {
        let path = entry.expect("shader file").path();
        let text = std::fs::read_to_string(&path).expect("shader text");
        // No effect may take the first row for the water at its place.
        assert!(
            !text.contains("volumes[0]"),
            "{}: reads row 0 of the volumes",
            path.display()
        );
        for line in text.lines().map(str::trim) {
            let over_rows = line.contains("arrayLength(&volumes)")
                || line.contains("arrayLength(&water_volumes)");
            if over_rows && line.starts_with("for ") {
                assert!(
                    line.contains("water_volume_rows("),
                    "{}: unbounded loop over the volume rows: {line}",
                    path.display()
                );
            }
        }
    }
}

/// The rows each effect takes at `points`: the volume over the point
/// (underwater), the one covering its XZ (spray) and the
/// one the caustics field is projected for, `MAX_SIM_VOLUMES` for none.
fn pick(rows: &[[f32; ROW_FLOATS]], points: &[[f32; 4]]) -> Option<Vec<[u32; 4]>> {
    let source = r#"//!use water_volume
//!use water_place
//!use water_pick
@group(0) @binding(0) var<storage, read> volumes: array<WaterVolume>;
@group(0) @binding(1) var<storage, read> points: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> output: array<vec4u>;
@group(0) @binding(3) var<uniform> ocean_phase: WaterPlaces;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let p = points[id.x].xyz;
    output[id.x] = vec4u(water_volume_over(p), water_volume_covering(p.xz),
        water_volume_of_caustics(), water_volume_lighting(p));
}
"#;
    let words = run(
        source,
        &SNIPPETS,
        rows,
        Some(points),
        points.len() * 4,
        (points.len() as u32, 1),
    )?;
    Some(
        words
            .chunks_exact(4)
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect(),
    )
}

/// [`row`] with caustics on (`caustics_params.x`, the row's word 28).
fn lit(mut r: [f32; ROW_FLOATS]) -> [f32; ROW_FLOATS] {
    r[28] = 1.0;
    r
}

#[test]
fn a_lake_behind_a_river_in_row_zero_gets_its_effects() {
    let none = helio_pass_water_sim::MAX_SIM_VOLUMES;
    let rows = [
        lit(row(
            [-500.0, -100.0, -500.0],
            [500.0, 100.0, 500.0],
            0.0,
            true,
            Some(0),
        )),
        lit(row(
            [-10.0, -5.0, -10.0],
            [10.0, 5.0, 10.0],
            0.0,
            true,
            None,
        )),
    ];
    let Some(picked) = pick(&rows, &[[1.0, -1.0, 1.0, 0.0], [200.0, -1.0, 200.0, 0.0]]) else {
        return;
    };
    assert_eq!(picked[0], [1, 1, 1, 1], "in the lake");
    assert_eq!(picked[1], [none, none, 1, none], "on the dry land");
}

#[test]
fn each_of_two_flat_volumes_takes_its_own_place() {
    let rows = [
        // a pool without caustics, and a lake higher up beside it
        row([-10.0, -5.0, -10.0], [10.0, 5.0, 10.0], 0.0, true, None),
        lit(row(
            [90.0, 15.0, -10.0],
            [110.0, 25.0, 10.0],
            20.0,
            true,
            None,
        )),
    ];
    let Some(picked) = pick(&rows, &[[0.0, -1.0, 0.0, 0.0], [100.0, 16.0, 0.0, 0.0]]) else {
        return;
    };
    assert_eq!(picked[0], [0, 0, 1, 0], "in the pool");
    assert_eq!(picked[1], [1, 1, 1, 1], "in the lake");
}

#[test]
fn a_place_takes_the_water_over_it() {
    let none = helio_pass_water_sim::MAX_SIM_VOLUMES;
    let rows = [
        // the sea, and a pool raised above it
        lit(row(
            [-100.0, -10.0, -100.0],
            [100.0, 10.0, 100.0],
            0.0,
            false,
            None,
        )),
        lit(row(
            [-10.0, 45.0, -10.0],
            [10.0, 55.0, 10.0],
            50.0,
            true,
            None,
        )),
    ];
    let points = [
        // under the pool's surface, and in a wave crest above it
        [0.0, 48.0, 0.0, 0.0],
        [0.0, 50.2, 0.0, 0.0],
    ];
    let Some(picked) = pick(&rows, &points) else {
        return;
    };
    assert_eq!([picked[0][0], picked[1][0]], [1, none]);
}

/// The bed seen down through a lake is lit through its water where it lies
/// below the box: caustics cut off at the floor ended in a straight line across
/// a sloping bed.
#[test]
fn a_bed_below_a_lakes_box_is_still_lit_through_its_water() {
    let none = helio_pass_water_sim::MAX_SIM_VOLUMES;
    let rows = [
        // a pond high up, and a lake under it whose floor is at -5
        lit(row(
            [-10.0, 15.0, -10.0],
            [10.0, 25.0, 10.0],
            20.0,
            true,
            None,
        )),
        lit(row(
            [-10.0, -5.0, -10.0],
            [10.0, 5.0, 10.0],
            0.0,
            true,
            None,
        )),
    ];
    let points = [
        [0.0, -4.0, 0.0, 0.0],
        [0.0, -30.0, 0.0, 0.0],
        [50.0, -30.0, 0.0, 0.0],
    ];
    let Some(picked) = pick(&rows, &points) else {
        return;
    };
    assert_eq!([picked[0][0], picked[0][3]], [1, 1], "in the box");
    assert_eq!([picked[1][0], picked[1][3]], [none, 1], "below the floor");
    assert_eq!(
        [picked[2][0], picked[2][3]],
        [none, none],
        "beside the lake"
    );
}

/// The eye is in the water it is under, waves and all, and in none over it: the
/// passes that show what is seen from there then draw nothing.
#[test]
fn an_eye_is_in_the_water_its_waves_go_over() {
    let source = r#"//!use helio_prelude
//!use water_volume
//!use water_place
//!use water_pick
//!use water_eye
@group(0) @binding(0) var<storage, read> volumes: array<WaterVolume>;
@group(0) @binding(1) var<storage, read> points: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> output: array<vec2u>;
@group(0) @binding(3) var<uniform> ocean_phase: WaterPlaces;
var<private> cameras: array<Camera, 2>;
fn water_take(vol: WaterVolume) { water = water_place(vol); }
// A crest of two metres everywhere, and a dry room.
fn water_surface_height_at(xz: vec2f, cell: f32, finest: bool, steps: u32) -> f32 { return 2.0; }
fn water_surface_for_eye(xz: vec2f, y: f32, steps: u32) -> f32 { return 2.0; }
fn water_is_dry(at: vec3f) -> bool { return at.x > 5.0; }
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let eye = water_eye(points[id.x].xyz);
    output[id.x] = vec2u(eye.volume, bitcast<u32>(eye.submersion));
}
"#;
    // The sea, and a pool raised above it.
    let sea = row(
        [-100.0, -10.0, -100.0],
        [100.0, 10.0, 100.0],
        0.0,
        false,
        None,
    );
    let pool = row([-10.0, 45.0, -10.0], [10.0, 55.0, 10.0], 50.0, true, None);
    let points = [
        // In the pool, in its crest and over it.
        [0.0, 48.0, 0.0, 0.0],
        [0.0, 51.0, 0.0, 0.0],
        [0.0, 53.0, 0.0, 0.0],
        // In the sea's crest and in its dry room.
        [-50.0, 1.0, 0.0, 0.0],
        [50.0, -1.0, 0.0, 0.0],
    ];
    let snippets = [
        SNIPPETS[0],
        SNIPPETS[1],
        SNIPPETS[2],
        helio_pass_water_sim::pipeline::WATER_EYE_SNIPPET,
    ];
    let words = points.len() * 2;
    let dispatch = (points.len() as u32, 1);
    let Some(found) = run(
        source,
        &snippets,
        &[sea, pool],
        Some(&points),
        words,
        dispatch,
    ) else {
        return;
    };
    let found: Vec<_> = found
        .chunks_exact(2)
        .map(|eye| (eye[0], f32::from_bits(eye[1])))
        .collect();
    let none = (0, 0.0);
    assert_eq!(found, [(1, 1.0), (1, 1.0), none, (0, 1.0), none]);
}

/// Water that is let through is the nearer one by the stored depths too: what
/// lays the clouds over the frame goes by those, and left them off the water
/// where the two disagreed (white specks of shore foam through every cloud,
/// seen from kilometres up).
#[test]
fn water_that_shows_is_nearer_by_its_stored_depth() {
    let source = r#"//!use helio_prelude
//!use water_volume
//!use water_place
@group(0) @binding(0) var<storage, read> volumes: array<WaterVolume>;
@group(0) @binding(1) var<storage, read> points: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> output: array<vec2u>;
@group(0) @binding(3) var<uniform> ocean_phase: WaterPlaces;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    // An endless reverse-Z view whose near plane is 0.1 m off.
    let near = 0.1;
    let proj = mat4x4f(vec4f(1.0, 0.0, 0.0, 0.0), vec4f(0.0, 1.0, 0.0, 0.0),
        vec4f(0.0, 0.0, 0.0, -1.0), vec4f(0.0, 0.0, near, 0.0));
    let surface = near / points[id.x].x;
    let ground = near / points[id.x].y;
    let hidden = water_behind(helio_view_depth(proj, surface), helio_view_depth(proj, ground));
    output[id.x] = vec2u(u32(hidden), u32(helio_depth_is_nearer(surface, ground)));
    // (The layout holds every binding.)
    if arrayLength(&volumes) == 0u { output[id.x].x = u32(ocean_phase.patches[0].x); }
}
"#;
    // How far the ground lies behind the water, from 1 m in front of it.
    let behind = [
        -1.0f32, -0.1, -0.02, -0.001, 0.0, 0.0005, 0.001, 0.02, 0.1, 1.0,
    ];
    let points: Vec<[f32; 4]> = [0.5f32, 3.0, 40.0, 900.0, 5000.0, 9000.0, 300_000.0]
        .iter()
        .flat_map(|&at| behind.map(|by| [at, at + by, by, 0.0]))
        .filter(|p| p[1] > 0.1)
        .collect();
    let snippets = [
        helio_pass_water_sim::WATER_VOLUME_SNIPPET,
        helio_pass_water_sim::WATER_PLACE_SNIPPET,
    ];
    let rows = [[0.0; ROW_FLOATS]];
    let count = points.len();
    let Some(words) = run(
        source,
        &snippets,
        &rows,
        Some(&points),
        count * 2,
        (count as u32, 1),
    ) else {
        return;
    };
    for (point, word) in points.iter().zip(words.chunks_exact(2)) {
        let (hidden, nearer) = (word[0] != 0, word[1] != 0);
        assert!(hidden || nearer, "water let through behind: {point:?}");
        // And no more is lost than a film no one sees.
        if point[2] <= 0.0 || point[2] >= 1.0 {
            assert_eq!(hidden, point[2] <= 0.0, "{point:?}");
        }
    }
}

/// What a crust hides of the light of lava is also what whoever simulates it
/// leaves out of the lamp it gives the scene (`SurfaceLook::shines`).
#[test]
fn the_cracks_of_a_crust_are_as_much_of_it_as_its_lamp_is_told() {
    use helio_water_api::SurfaceLook;
    let told = include_str!("../shaders/water_crust.wgsl");
    for (name, value) in [
        ("WATER_CRACKS", SurfaceLook::CRACKS),
        ("WATER_CRUST_BREAKS", SurfaceLook::CRUST_BREAKS),
    ] {
        assert!(
            told.contains(&format!("const {name}: f32 = {value};")),
            "{name}"
        );
    }
    const SIDE: u32 = 256;
    let source = format!(
        "//!use helio_prelude\n//!use water_volume\n//!use water_place\n//!use water_crust{}",
        r#"
@group(0) @binding(0) var<storage, read> volumes: array<WaterVolume>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(3) var<uniform> ocean_phase: WaterPlaces;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    // (A step that meets no crack twice in the same place.)
    let xz = vec2f(id.xy) * vec2f(0.773, 0.811) - vec2f(100.0);
    output[id.x + 256u * id.y] = bitcast<u32>(water_cracks(xz, 0.0));
    // (The layout holds every binding.)
    if arrayLength(&volumes) == 0u { output[0] = u32(ocean_phase.patches[0].x); }
}
"#
    );
    let snippets = [
        helio_pass_water_sim::WATER_VOLUME_SNIPPET,
        helio_pass_water_sim::WATER_PLACE_SNIPPET,
        helio_pass_water_sim::WATER_CRUST_SNIPPET,
    ];
    let rows = [[0.0; ROW_FLOATS]];
    let words = (SIDE * SIDE) as usize;
    let Some(words) = run(&source, &snippets, &rows, None, words, (SIDE, SIDE)) else {
        return;
    };
    let open: f32 = words.iter().map(|word| f32::from_bits(*word)).sum();
    let open = open / words.len() as f32;
    assert!((open - SurfaceLook::CRACKS).abs() < 0.02, "{open}");
}
