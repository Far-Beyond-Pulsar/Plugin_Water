//! The volume row's coverage tests (`water_volume.wgsl`) on a GPU, the
//! software adapter (`force_fallback_adapter`), as the water passes run them.
//!
//! Regression: the rows past the placed volumes are zero, and a zero row read
//! as an unbounded ocean at the frame origin's height, so with only a lake or
//! a mesh surface (a river) in the scene every eye below the frame origin's
//! height was "under water": the underwater pass drew the whole picture with
//! the zero row's empty medium, black.

use wgpu::util::DeviceExt;

const ROW_FLOATS: usize = 64;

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
@group(0) @binding(0) var<storage, read> volumes: array<WaterVolume>;
@group(0) @binding(1) var<storage, read> points: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let vol = volumes[id.x];
    let p = points[id.y].xyz;
    var bits = 0u;
    if water_volume_covers(vol, p.xz) { bits |= 1u; }
    if water_volume_contains(vol, p) { bits |= 2u; }
    if water_volume_live(vol) { bits |= 4u; }
    if water_volume_is_mesh(vol) { bits |= 8u; }
    output[id.x * arrayLength(&points) + id.y] = bits;
}
"#;
    run(
        source,
        &[helio_pass_water_sim::WATER_VOLUME_SNIPPET],
        rows,
        Some(points),
        rows.len() * points.len(),
        (rows.len() as u32, points.len() as u32),
    )
}

/// A row with the box `min..max` (rest height `rest`), bounded or not, and a
/// mesh surface's mark (`world_phase.w`).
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
    let source = r#"//!use helio_prelude
//!use water_volume
//!use water_shore_surface
struct OceanPhase { patches: array<vec4f, 4> }
@group(0) @binding(0) var<storage, read> volumes: array<WaterVolume>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(6) var ocean_displacement: texture_2d_array<f32>;
@group(0) @binding(7) var water_samp: sampler;
@group(0) @binding(8) var<uniform> ocean_phase: OceanPhase;
@group(0) @binding(10) var water_interaction: texture_2d_array<f32>;
@compute @workgroup_size(1)
fn main() {
    output[0] = bitcast<u32>(ocean_calm());
}
"#;
    let calm = |wavy_row: usize| {
        let mut rows =
            vec![row([-10.0, -5.0, -10.0], [10.0, 5.0, 10.0], 0.0, true, None); limit + 4];
        // `wave_params.x`, the row's word 8: the only volume asking for waves.
        rows[wavy_row][8] = 1.0;
        run(
            source,
            &[
                helio_pass_water_sim::WATER_VOLUME_SNIPPET,
                helio_pass_water_sim::pipeline::WATER_SHORE_SNIPPET,
            ],
            &rows,
            None,
            1,
            (1, 1),
        )
        .map(|bits| f32::from_bits(bits[0]))
    };
    let Some(last) = calm(limit - 1) else { return };
    assert_eq!(last, 1.0, "the last volume row is read");
    assert_eq!(calm(limit + 2), Some(0.0), "a row past the limit is not");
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
