//! The flat surfaces of two volumes, drawn on a GPU by the real grid, draw
//! writer (`surface_draws.wgsl`) and vertex stage (`vs_main`), seen over one
//! another, and a mesh on a planet (`vs_mesh`); a probe fragment stage writes
//! which surface each pixel shows.

use bytemuck::Zeroable;
use glam::{DVec3, Mat4, Vec3, Vec4};
use helio_core::{CommandRecorder, GpuCameraUniforms, RenderCmds};
use helio_water_api::{ChangePoint, ChangedSquare, SurfaceVertex};
use wgpu::util::DeviceExt;

use super::SurfaceDraws;
use crate::beds::{BedMap, Beds, WaterBed, SIDE};
use crate::changes::{ChangeMaps, ChangedWater};
use crate::places::{Extent, From, RoundWater, Shores, WaterPlaces};
use crate::shoreline::{ShoreTexture, AUTHORED_LAYERS};
use crate::surf::{Breakers, GpuClock, Surf};
use crate::{GpuWaterVolume, MAX_SIM_VOLUMES};

const SIZE: u32 = 256;
const EYE: Vec3 = Vec3::new(0.0, 10.0, 0.0);

/// What a pixel shows: the row + 1 (0: no water), the surface's height, the
/// volume's own colour and whether it reflects the planar capture. It keeps a
/// fragment by its box whatever `bounded` says, so an unclamped grid draws the
/// same surface.
const PROBE: &str = r#"
@fragment
fn fs_probe(in: VertexOutput) -> @location(0) vec4f {
    let vol = volumes[in.vol_index];
    water_take(vol);
    if water_change(in.surface_xz).hole > WATER_HOLE { discard; }
    let whole = water_is_round() && !water.bounded;
    if !whole && (any(in.surface_xz < water.lo) || any(in.surface_xz > water.hi)) {
        discard;
    }
    return vec4f(f32(in.vol_index) + 1.0, in.world_pos.y, vol.water_color.x,
        select(0.0, 1.0, water_reflects_capture(vol)));
}

@fragment
fn fs_probe_mesh(in: VertexOutput) -> @location(0) vec4f {
    water_take(volumes[in.vol_index]);
    water_up_here = water_up(in.world_pos);
    let face = water_face(in.world_pos);
    let told = water_turn(in.surface_xz) * normalize(vec3f(-in.slope.x, 1.0, -in.slope.y));
    return vec4f(f32(in.vol_index) + 1.0, in.world_pos.y, distance(face, told), water_falling(face));
}
"#;

/// What is drawn of the rows.
enum Draw<'a> {
    /// Flat surfaces, by the written indirect draws.
    Written,
    /// Flat surfaces, by every index of the grid for each row.
    WholeGrid,
    /// The mesh of the first row. A pixel shows the row + 1, the surface's
    /// height, how far the triangle's normal is from the one its vertices
    /// tell, and how much it falls.
    Mesh(&'a [SurfaceVertex], &'a [u32]),
}

fn lake(x: [f32; 2], z: [f32; 2], rest: f32, color: f32) -> GpuWaterVolume {
    let mut row = GpuWaterVolume::zeroed();
    row.bounds_min = [x[0], rest - 2.0, z[0], 0.0];
    row.bounds_max = [x[1], rest + 2.0, z[1], rest];
    row.water_color[0] = color;
    row.shape[2] = 1.0;
    row
}

/// A wide lake at height 0 and a small one above it at height 4, between it
/// and the eye.
fn low() -> GpuWaterVolume {
    lake([-20.0, 20.0], [-60.0, -10.0], 0.0, 0.25)
}
fn high() -> GpuWaterVolume {
    lake([-4.0, 4.0], [-30.0, -22.0], 4.0, 0.75)
}

fn camera() -> GpuCameraUniforms {
    let view = glam::camera::rh::view::look_at_mat4(EYE, Vec3::new(0.0, 0.0, -40.0), Vec3::Y);
    let proj = helio_core::depth::perspective(1.0, 1.0, 0.1);
    GpuCameraUniforms::new(view, proj, EYE, 0.1, 1000.0, 0, [0.0; 2], proj * view)
}

fn pixel(point: Vec3) -> usize {
    let clip = Mat4::from_cols_array(&camera().view_proj) * Vec4::from((point, 1.0));
    let ndc = clip.truncate() / clip.w;
    assert!(
        ndc.x.abs() < 1.0 && ndc.y.abs() < 1.0,
        "{point} is off screen"
    );
    let x = ((ndc.x * 0.5 + 0.5) * SIZE as f32) as u32;
    let y = ((0.5 - ndc.y * 0.5) * SIZE as f32) as u32;
    (y * SIZE + x) as usize
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn gpu() -> Option<Gpu> {
    pollster::block_on(async {
        // Without the flags as in a release build: with its checks of indirect
        // draws on, wgpu tells DX12 what a draw's first instance is.
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            flags: wgpu::InstanceFlags::empty(),
            ..helio_core::wgpu_instance_descriptor()
        });
        let Ok(adapter) = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
        else {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: water surface draws");
            return None;
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                // As every Helio renderer requires: the draw's instance is its row.
                required_features: wgpu::Features::INDIRECT_FIRST_INSTANCE,
                ..Default::default()
            })
            .await
            .expect("surface test device");
        Some(Gpu { device, queue })
    })
}

fn read(gpu: &Gpu, buffer: &wgpu::Buffer) -> Vec<u8> {
    let (tx, rx) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    rx.recv().unwrap().unwrap();
    let bytes = buffer.slice(..).get_mapped_range().unwrap().to_vec();
    buffer.unmap();
    bytes
}

fn readback(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn texture(
    device: &wgpu::Device,
    size: u32,
    layers: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// Renders the surfaces of `rows`, the capture mirrored about height `plane`.
/// Returns the pixels and each flat row's index count.
fn render(
    gpu: &Gpu,
    rows: &[GpuWaterVolume],
    rounds: &[RoundWater],
    plane: f32,
    what: Draw,
) -> (Vec<[f32; 4]>, Vec<u32>) {
    render_told(gpu, rows, rounds, Told::default(), plane, what)
}

/// What more is told of the waters.
#[derive(Default)]
struct Told<'a> {
    /// What was done to them.
    changed: &'a [ChangedWater],
    /// How deep they are, and the waves that feel it (`beds::sea`): the longest
    /// patch of the spectrum is this high everywhere.
    beds: &'a [WaterBed],
    sea: [[f32; 4]; 2],
    high: f32,
    /// The time of their breakers.
    clock: GpuClock,
}

fn done(changed: &[ChangedWater]) -> Told<'_> {
    Told {
        changed,
        ..Told::default()
    }
}

fn render_told(
    gpu: &Gpu,
    rows: &[GpuWaterVolume],
    rounds: &[RoundWater],
    told: Told,
    plane: f32,
    what: Draw,
) -> (Vec<[f32; 4]>, Vec<u32>) {
    let device = &gpu.device;
    let (surface, snippets) = crate::sun_reach::SunReach::maps(device).surface_shader(device);
    let source = format!("{surface}\n{PROBE}");
    let shader = helio_core::shader::module_with(device, "Water surface probe", &source, &snippets);
    let grid = super::vertex_buffers();
    let (vertex_stage, probe, buffers) = match what {
        Draw::Mesh(..) => ("vs_mesh", "fs_probe_mesh", &[][..]),
        _ => ("vs_main", "fs_probe", &grid[..]),
    };
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some(vertex_stage),
            buffers,
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some(probe),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba32Float.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(helio_core::depth::NEARER),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });

    let storage = |contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM,
        })
    };
    let mut table = [GpuWaterVolume::zeroed(); MAX_SIM_VOLUMES as usize];
    table[..rows.len()].copy_from_slice(rows);
    let volumes = storage(bytemuck::cast_slice(&table));
    let camera = camera();
    let cameras = storage(bytemuck::cast_slice(&[camera, camera]));
    let mut mirrored = camera;
    mirrored.position_near[1] = 2.0 * plane - EYE.y;
    let reflection = storage(bytemuck::cast_slice(&[mirrored, mirrored]));
    let origin = DVec3::ZERO;
    let mut places = WaterPlaces::new(device);
    let from = From {
        origin,
        eye: origin + EYE.as_dvec3(),
    };
    let mut maps = ChangeMaps::new(device);
    let mapped = maps.prepare((device, &gpu.queue), told.changed, from);
    let mut shore = ShoreTexture::new(device, AUTHORED_LAYERS);
    let mut surf = Surf::default();
    let eye = from.eye;
    // The second time all of them have come.
    for seconds in [0.0, 60.0] {
        surf.prepare(
            (device, &gpu.queue),
            &mut shore,
            told.beds,
            (origin, eye),
            seconds,
        );
    }
    let (its, _) = surf.prepare(
        (device, &gpu.queue),
        &mut shore,
        told.beds,
        (origin, eye),
        0.0,
    );
    let mut beds = Beds::new(device);
    let deep = beds.prepare((device, &gpu.queue), told.beds, origin);
    let waves = (|_| 0.0, [0.0; 2]);
    places.prepare(
        &gpu.queue,
        rounds,
        &mapped,
        from,
        waves,
        Shores {
            sea: told.sea,
            beds: deep,
            surf: its,
            surf_clock: told.clock,
        },
    );
    let places = places.buffer();
    let shore_params = storage(&[0u8; 32]);
    let view_of = |layers| {
        let texture = texture(
            device,
            4,
            layers,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        (texture, view)
    };
    // A flat sea, or one as high everywhere, and zeroed shore fields.
    let (waves, displacement) = view_of(4);
    let up = [0.0, told.high, 0.0, 0.0].map(half::f16::from_f32);
    gpu.queue.write_texture(
        waves.as_image_copy(),
        bytemuck::cast_slice(&[up.map(half::f16::to_bits); 16]),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(32),
            rows_per_image: None,
        },
        wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
    );
    let (_, slopes) = view_of(4);
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    fn buffer(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        }
    }
    fn view(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        }
    }
    let both = [
        buffer(0, &cameras),
        buffer(1, &volumes),
        wgpu::BindGroupEntry {
            binding: 3,
            resource: wgpu::BindingResource::Sampler(&sampler),
        },
        view(12, &slopes),
        buffer(14, places),
    ];
    let pools: [Vec<u8>; 4] = match what {
        Draw::Mesh(vertices, indices) => {
            let mut handles = [[[0u32; 2]; MAX_SIM_VOLUMES as usize]; 2];
            let row = rows[0].shape[3] as usize - 1;
            handles[0][row][1] = vertices.len() as u32;
            handles[1][row][1] = indices.len() as u32;
            [
                bytemuck::cast_slice(vertices).to_vec(),
                bytemuck::cast_slice(indices).to_vec(),
                bytemuck::cast_slice(&handles[0]).to_vec(),
                bytemuck::cast_slice(&handles[1]).to_vec(),
            ]
        }
        _ => Default::default(),
    };
    let pools = pools.map(|bytes| storage(if bytes.is_empty() { &[0; 16] } else { &bytes }));
    let its_own = match what {
        Draw::Mesh(..) => (29..)
            .zip(&pools)
            .map(|(at, pool)| buffer(at, pool))
            .collect(),
        _ => vec![
            view(2, &displacement),
            view(13, maps.view()),
            view(15, shore.view()),
            buffer(16, &shore_params),
            buffer(19, &reflection),
            view(26, beds.view()),
        ],
    };
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[&both[..], &its_own].concat(),
    });

    let (vertices, indices, index_count) = crate::make_top_grid(device);
    let mut draws = SurfaceDraws::new(device, &crate::top_grid_radii());
    let planes = helio_core::depth::frustum_planes(camera.view_proj);
    gpu.queue.write_buffer(
        draws.view_buffer(),
        0,
        bytemuck::bytes_of(&SurfaceDraws::view_of(&planes, EYE.to_array(), 0.0)),
    );

    let color = texture(
        device,
        SIZE,
        1,
        wgpu::TextureFormat::Rgba32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let depth = texture(
        device,
        SIZE,
        1,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let color_view = color.create_view(&Default::default());
    let depth_view = depth.create_view(&Default::default());
    let pixels = readback(device, u64::from(SIZE * SIZE) * 16);
    let written = readback(device, u64::from(MAX_SIM_VOLUMES) * 20);

    let mut encoder = device.create_command_encoder(&Default::default());
    let mut commands = CommandRecorder::from_encoder(&mut encoder);
    maps.draw(device, &mut commands, &volumes, places);
    draws.encode(device, &mut commands, &volumes, places);
    drop(commands);
    encoder.copy_buffer_to_buffer(&draws.draws, 0, &written, 0, written.size());
    {
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(helio_core::depth::CLEAR),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let mut pass = RenderCmds::from_wgpu(pass);
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.set_vertex_buffer(0, vertices.slice(..));
        pass.set_vertex_buffer(1, draws.rows.slice(..));
        pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
        match what {
            Draw::Written => draws.draw(&mut pass),
            Draw::WholeGrid => {
                for row in 0..rows.len() as u32 {
                    pass.draw_indexed(0..index_count, 0, row..row + 1);
                }
            }
            Draw::Mesh(_, indices) => pass.draw(0..indices.len() as u32, 0..1),
        }
    }
    encoder.copy_texture_to_buffer(
        color.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &pixels,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIZE * 16),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit([encoder.finish()]);
    let image = bytemuck::pod_collect_to_vec(&read(gpu, &pixels));
    let words: Vec<u32> = bytemuck::pod_collect_to_vec(&read(gpu, &written));
    (image, words.chunks_exact(5).map(|draw| draw[0]).collect())
}

#[test]
fn two_volumes_at_two_heights_each_draw_and_the_nearer_wins() {
    let Some(gpu) = gpu() else { return };
    // Either row order: neither surface comes from being first.
    for rows in [[low(), high()], [high(), low()]] {
        let row_of = |color: f32| {
            rows.iter()
                .position(|row| row.water_color[0] == color)
                .unwrap() as f32
                + 1.0
        };
        for plane in [0.0, 4.0] {
            let (image, _) = render(&gpu, &rows, &[], plane, Draw::Written);
            // The low lake beside the high one.
            let [row, height, color, capture] = image[pixel(Vec3::new(12.0, 0.0, -40.0))];
            assert_eq!([row, color], [row_of(0.25), 0.25]);
            assert!(height.abs() < 1e-3);
            assert_eq!(capture, f32::from(plane == 0.0));
            // The high lake, with the low one behind it on screen.
            let [row, height, color, capture] = image[pixel(Vec3::new(0.0, 4.0, -26.0))];
            assert_eq!([row, color], [row_of(0.75), 0.75]);
            assert!((height - 4.0).abs() < 1e-3);
            assert_eq!(capture, f32::from(plane == 4.0));
            // Past both.
            assert_eq!(image[pixel(Vec3::new(0.0, 0.0, -90.0))], [0.0; 4]);
        }
    }
}

/// Drawing only the rings that reach a box, with the vertices outside pulled
/// in, covers the pixels the whole grid covers.
#[test]
fn the_rings_of_a_box_draw_what_the_whole_grid_draws() {
    let Some(gpu) = gpu() else { return };
    let rows = [low(), high()];
    let (clipped, counts) = render(&gpu, &rows, &[], 0.0, Draw::Written);
    // The reference: the same boxes as oceans, so no vertex moves.
    let reference = rows.map(|mut row| {
        row.shape[2] = 0.0;
        row
    });
    let (whole, _) = render(&gpu, &reference, &[], 0.0, Draw::WholeGrid);
    assert!(whole.iter().any(|p| p[0] == 1.0) && whole.iter().any(|p| p[0] == 2.0));
    let differing = clipped.iter().zip(&whole).filter(|(a, b)| a != b).count();
    assert_eq!(differing, 0);
    assert!(counts[0] > 0 && counts[1] > 0);
}

#[test]
fn a_surface_costs_the_rings_it_covers() {
    let Some(gpu) = gpu() else { return };
    let mut ocean = low();
    ocean.shape[2] = 0.0;
    let far = lake([-10.0, 10.0], [-510.0, -490.0], 0.0, 0.0);
    let behind = lake([-10.0, 10.0], [190.0, 210.0], 0.0, 0.0);
    let mut river = low();
    river.shape[3] = 1.0;
    let (_, counts) = render(&gpu, &[ocean, far, behind, river], &[], 0.0, Draw::Written);
    let (_, _, whole) = crate::make_top_grid(&gpu.device);
    assert_eq!(counts[0], whole, "an ocean takes every ring");
    assert!(
        counts[1] > 0 && counts[1] < whole / 50,
        "a far lake takes a few rings: {}",
        counts[1]
    );
    assert_eq!(
        counts[2..],
        [0, 0, 0, 0, 0, 0],
        "out of view, a river, unused"
    );
}

/// Each pixel shows the sea where its ray meets the planet's round water, and
/// none where it passes over the horizon.
#[test]
fn a_planets_sea_is_round_to_its_horizon() {
    let Some(gpu) = gpu() else { return };
    // A small planet, 10 m under the eye: its horizon is close and well down.
    const RADIUS: f64 = 200.0;
    let centre = DVec3::new(0.0, -RADIUS, 0.0);
    let sea = RoundWater {
        row: 6,
        centre,
        radius: RADIUS,
        below: 1.0,
        above: 1.0,
        extent: Extent::Sea,
        waves: 0.0,
        caustics: false,
    };
    let mut row = lake([-300.0, 300.0], [-300.0, 300.0], 0.0, 0.5);
    row.shape[2] = 0.0;
    row.glow_source[3] = 7.0;
    let (image, _) = render(&gpu, &[row], &[sea], 0.0, Draw::Written);
    let unproject = Mat4::from_cols_array(&camera().view_proj).inverse();
    let eye = EYE.as_dvec3() - centre;
    let (mut met, mut missed) = (0, 0);
    for (i, pixel) in image.iter().enumerate() {
        let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
        let ndc = |at: u32| (f64::from(at) + 0.5) / f64::from(SIZE) * 2.0 - 1.0;
        let far = unproject.project_point3(Vec3::new(ndc(x) as f32, -ndc(y) as f32, 0.5));
        let ray = (far - EYE).as_dvec3().normalize();
        let along = -eye.dot(ray);
        let past = (eye + ray * along).length() - RADIUS;
        // (The grid's last chords pass a little inside the horizon.)
        if past > 0.0 {
            assert_eq!(pixel[0], 0.0, "{x}, {y}: over the horizon by {past} m");
            missed += 1;
        } else if past < -0.05 {
            let hit = eye + ray * (along - (RADIUS * RADIUS - (RADIUS + past).powi(2)).sqrt());
            let height = (hit + centre).y;
            assert_eq!(pixel[0], 1.0, "{x}, {y}");
            let off = (f64::from(pixel[1]) - height).abs();
            assert!(off < 0.02, "{x}, {y}: {} is not {height}", pixel[1]);
            met += 1;
        }
    }
    assert!(met > 1000 && missed > 1000, "{met} met, {missed} missed");
}

/// A lake on the planet's side is in its own box there.
#[test]
fn a_lake_on_a_planets_side_is_drawn_where_it_is() {
    let Some(gpu) = gpu() else { return };
    const RADIUS: f64 = 200.0;
    let centre = DVec3::new(0.0, -RADIUS, 0.0);
    // 30 m ahead along the ground, 8 by 6 m.
    let turn = glam::DQuat::from_rotation_x(-30.0 / RADIUS);
    let lake_there = RoundWater {
        row: 2,
        centre,
        radius: RADIUS,
        below: 1.0,
        above: 1.0,
        extent: Extent::Lake(crate::Lake {
            rotation: turn,
            half: glam::DVec2::new(4.0, 3.0),
        }),
        waves: 0.0,
        caustics: false,
    };
    let mut row = lake([-9.0, 9.0], [-40.0, -20.0], 0.0, 0.5);
    row.glow_source[3] = 3.0;
    let (image, counts) = render(&gpu, &[row], &[lake_there], 0.0, Draw::Written);
    let at = |x: f64, z: f64| {
        let up = glam::DQuat::from_rotation_x((z - 30.0) / RADIUS)
            * glam::DQuat::from_rotation_z(-x / RADIUS)
            * DVec3::Y;
        image[pixel((centre + up * RADIUS).as_vec3())]
    };
    assert_eq!(at(0.0, 0.0)[0], 1.0);
    assert_eq!(at(3.5, 2.5)[0], 1.0);
    assert_eq!(at(-3.5, -2.5)[0], 1.0);
    for (x, z) in [(5.0, 0.0), (-5.0, 0.0), (0.0, 4.0), (0.0, -4.5)] {
        assert_eq!(at(x, z), [0.0; 4], "{x}, {z}");
    }
    let (_, _, whole) = crate::make_top_grid(&gpu.device);
    assert!(counts[0] > 0 && counts[0] < whole / 4, "{}", counts[0]);
}

/// What a mesh shows on a planet's side stands upright there and is turned as
/// its volume is, and its slopes are told along the ground.
#[test]
fn a_mesh_on_a_planets_side_stands_upright_there() {
    let Some(gpu) = gpu() else { return };
    const RADIUS: f64 = 200.0;
    let centre = DVec3::new(0.0, -RADIUS, 0.0);
    // 30 m ahead along the ground, headed half to the side.
    let stands = glam::DQuat::from_rotation_x(-30.0 / RADIUS) * glam::DQuat::from_rotation_y(0.7);
    let round = RoundWater {
        row: 2,
        centre,
        radius: RADIUS,
        below: 1.0,
        above: 1.0,
        extent: Extent::Mesh(stands),
        waves: 0.0,
        caustics: false,
    };
    // `x` and `z` metres along the ground from its middle, `height` over it.
    let over = |x: f64, z: f64, height: f64| {
        let far = x.hypot(z).max(1e-9);
        let (sine, cosine) = (far / RADIUS).sin_cos();
        let out = DVec3::new(x / far * sine, cosine, z / far * sine);
        out * (RADIUS + height) - DVec3::Y * RADIUS
    };
    // 8 by 6 m, uphill from side to side.
    let climb = 0.4;
    let vertex = |x: f64, z: f64, height: f64| {
        let place = over(x, z, height).as_vec3().to_array();
        SurfaceVertex::new(place, 1.0).flowing([0.0; 2], [climb as f32, 0.0])
    };
    let mut vertices = Vec::new();
    for column in 0..=16 {
        let x = f64::from(column) * 0.5 - 4.0;
        for row in 0..=12 {
            let z = f64::from(row) * 0.5 - 3.0;
            vertices.push(vertex(x, z, climb * x));
        }
    }
    let quad = |a: u32, b: u32| [a, a + 1, b, b, a + 1, b + 1];
    let mut indices = Vec::new();
    for column in 0..16 {
        for row in 0..12 {
            indices.extend(quad(column * 13 + row, column * 13 + 13 + row));
        }
    }
    let owner = (centre + stands * DVec3::Y * RADIUS).as_vec3();
    let mut row = lake(
        [owner.x - 1.0, owner.x + 1.0],
        [owner.z - 1.0, owner.z + 1.0],
        owner.y,
        0.5,
    );
    row.glow_source[3] = 3.0;
    row.shape[3] = 3.0;
    let show = |row: GpuWaterVolume, vertices: &[SurfaceVertex]| {
        let mesh = Draw::Mesh(vertices, &indices);
        render(&gpu, &[row], &[round], 0.0, mesh).0
    };
    let image = show(row, &vertices);
    let world =
        |x: f64, z: f64, height: f64| centre + stands * (over(x, z, height) + DVec3::Y * RADIUS);
    for x in [-3.7, -1.2, 0.1, 2.6, 3.7] {
        for z in [-2.7, 0.2, 2.7] {
            let there = world(x, z, climb * x).as_vec3();
            let [row, height, off, falls] = image[pixel(there)];
            assert_eq!(row, 1.0, "{x}, {z}");
            assert!(
                (height - there.y).abs() < 0.08,
                "{x}, {z}: {height} is not {}",
                there.y
            );
            // (A triangle half a metre wide is flat, the ground is not.)
            assert!(off < 0.01, "{x}, {z}: its normal is off by {off}");
            assert_eq!(falls, 0.0, "{x}, {z}");
        }
    }
    for (x, z) in [(-4.5, 0.0), (0.0, 3.6), (0.0, -3.6)] {
        assert_eq!(
            image[pixel(world(x, z, climb * x).as_vec3())],
            [0.0; 4],
            "{x}, {z}"
        );
    }
    // What rose 1 m in the half second it is drawn behind.
    row.fog_params[3] = 0.5;
    for vertex in &mut vertices {
        vertex.rise = 2.0;
    }
    let image = show(row, &vertices);
    let there = world(0.0, 0.0, -1.0).as_vec3();
    let [_, height, ..] = image[pixel(there)];
    assert!(
        (height - there.y).abs() < 0.08,
        "{height} is not {}",
        there.y
    );
}

/// Half a metre between places: a bank of water 1 m high, 10 by 10 m, with a
/// hole 4 m wide in it, 4 m from its middle. `over` puts a place, and its
/// height over the water at rest, in the square's own space.
fn a_bank(over: impl Fn(f64, f64, f64) -> DVec3) -> ChangedSquare {
    let side = 0..ChangedSquare::SIDE;
    let along = |index: usize| (index as f64 - (ChangedSquare::SIDE - 1) as f64 / 2.0) * 0.5;
    let places = side.clone().flat_map(|j| side.clone().map(move |i| (i, j)));
    let points = places.map(|(i, j)| {
        let (x, z) = (along(i), along(j));
        let is_high = x.abs() < 5.0 && z.abs() < 5.0;
        ChangePoint {
            place: over(x, z, f64::from(u8::from(is_high)))
                .as_vec3()
                .to_array(),
            rise: 0.0,
            foam: 0.0,
            hole: f32::from(u8::from((x - 4.0).abs() < 2.0 && z.abs() < 2.0)),
            dry_under: ChangePoint::NOT_DRY,
            unused: 0.0,
        }
    });
    ChangedSquare {
        points: points.collect(),
    }
}

/// What `a_bank` looks like: places on it, their height, and whether water is
/// there.
const ON_THE_BANK: [([f64; 2], f64, bool); 8] = [
    ([0.0, 0.0], 1.0, true),
    ([-4.0, 3.5], 1.0, true),
    ([0.0, -4.0], 1.0, true),
    ([3.0, 0.0], 1.0, false),
    ([4.0, 3.5], 1.0, true),
    ([-6.5, 0.0], 0.0, true),
    ([0.0, 7.0], 0.0, true),
    ([-12.0, 0.0], 0.0, true),
];

/// Water something was done to stands where that says, wherever the eye is, and
/// has holes where it says.
#[test]
fn a_sea_stands_as_high_as_it_was_told() {
    let Some(gpu) = gpu() else { return };
    let mut row = low();
    row.shape[2] = 0.0;
    row.glow_source[3] = 7.0;
    // 25 m ahead, and turned.
    let (position, rotation) = (
        DVec3::new(0.0, 0.0, -25.0),
        glam::DQuat::from_rotation_y(0.4),
    );
    let mut change = ChangedWater {
        row: 6,
        position,
        rotation,
        squares: [a_bank(|x, z, height| DVec3::new(x, height, z))].into(),
        behind: 0.0,
    };
    let show = |change: &ChangedWater| {
        render_told(
            &gpu,
            &[row],
            &[],
            done(std::slice::from_ref(change)),
            0.0,
            Draw::Written,
        )
        .0
    };
    let image = show(&change);
    let see = |image: &[[f32; 4]], x: f64, z: f64, height: f64| {
        image[pixel((position + rotation * DVec3::new(x, height, z)).as_vec3())]
    };
    for ([x, z], height, is_water) in ON_THE_BANK {
        let [row, seen, ..] = see(&image, x, z, height);
        assert_eq!(row > 0.0, is_water, "{x}, {z}");
        if is_water {
            assert!((f64::from(seen) - height).abs() < 0.02, "{x}, {z}: {seen}");
        }
    }
    // To another water nothing was done.
    change.row = 5;
    let image = show(&change);
    assert!(see(&image, 0.0, 0.0, 0.0)[1].abs() < 1e-3);
    assert_eq!(see(&image, 4.0, 0.0, 0.0)[0], 1.0);
    // What rises 2 m a second and is drawn half a second ago is 1 m lower.
    change.row = 6;
    change.behind = 0.5;
    let mut points = change.squares[0].points.to_vec();
    points.iter_mut().for_each(|point| point.rise = 2.0);
    change.squares = [ChangedSquare {
        points: points.into(),
    }]
    .into();
    let image = show(&change);
    assert!(see(&image, 0.0, 0.0, 0.0)[1].abs() < 0.02);
}

/// The same on a planet's side, where the square stands upright.
#[test]
fn a_planets_sea_stands_as_high_as_it_was_told() {
    let Some(gpu) = gpu() else { return };
    const RADIUS: f64 = 200.0;
    let centre = DVec3::new(0.0, -RADIUS, 0.0);
    let sea = RoundWater {
        row: 6,
        centre,
        radius: RADIUS,
        below: 5.0,
        above: 5.0,
        extent: Extent::Sea,
        waves: 0.0,
        caustics: false,
    };
    let mut row = lake([-300.0, 300.0], [-300.0, 300.0], 0.0, 0.5);
    row.shape[2] = 0.0;
    row.glow_source[3] = 7.0;
    let over = |x: f64, z: f64, height: f64| {
        let out = DVec3::new(x, (RADIUS * RADIUS - x * x - z * z).sqrt(), z) / RADIUS;
        out * (RADIUS + height) - DVec3::Y * RADIUS
    };
    let rotation = glam::DQuat::from_rotation_x(-25.0 / RADIUS) * glam::DQuat::from_rotation_y(0.4);
    let position = centre + rotation * DVec3::Y * RADIUS;
    let change = ChangedWater {
        row: 6,
        position,
        rotation,
        squares: [a_bank(over)].into(),
        behind: 0.0,
    };
    let (image, _) = render_told(&gpu, &[row], &[sea], done(&[change]), 0.0, Draw::Written);
    for ([x, z], height, is_water) in ON_THE_BANK {
        let there = position + rotation * over(x, z, height);
        let [row, seen, ..] = image[pixel(there.as_vec3())];
        assert_eq!(row > 0.0, is_water, "{x}, {z}");
        if is_water {
            let off = (f64::from(seen) - there.y).abs();
            // (As far as the water falls away across a pixel.)
            assert!(off < 0.08, "{x}, {z}: {seen} is not {}", there.y);
        }
    }
}

/// Waves are as high over a bed as the law says for how deep it is there
/// (`helio_water_api::shallow`), on flat water and on a planet's.
#[test]
fn waves_calm_down_over_shallow_ground() {
    use helio_water_api::shallow::{kept, Waves};
    let Some(gpu) = gpu() else { return };
    let mut row = low();
    row.shape[2] = 0.0;
    row.glow_source[3] = 7.0;
    row.wave_params[0] = 0.5;
    (row.bounds_min[1], row.bounds_max[1]) = (-5.0, 5.0);
    let swell = Waves {
        height: 2.0,
        period: 12.0,
    };
    let peak = (std::f64::consts::TAU / swell.period) as f32;
    // 2 m from point to point and half a metre deeper for each, from land on,
    // turned a little.
    let (sin, cos) = 0.3f64.sin_cos();
    let map = BedMap {
        anchor: DVec3::new(0.0, 0.0, -25.0),
        at: [40.0, 64.0],
        ways: [DVec3::new(cos, 0.0, sin), DVec3::new(-sin, 0.0, cos)].map(|way| way / 2.0),
        depths: (0..SIDE * SIDE)
            .map(|index| 0.5 * ((index % SIDE) as f32 - 36.0))
            .collect(),
        breakers: None,
    };
    let depth = |place: DVec3| {
        let points = map.at[0] + map.ways[0].dot(place - map.anchor);
        0.5 * (points - 36.0)
    };
    // With and without a narrower map that another water has the first of.
    let beds = [
        WaterBed {
            row: 4,
            maps: [None, None],
        },
        WaterBed {
            row: 6,
            maps: [None, Some(map.clone())],
        },
    ];
    const RADIUS: f64 = 2000.0;
    let centre = DVec3::new(0.0, -RADIUS, 0.0);
    let round = RoundWater {
        row: 6,
        centre,
        radius: RADIUS,
        below: 5.0,
        above: 5.0,
        extent: Extent::Sea,
        waves: 0.5,
        caustics: false,
    };
    for rounds in [&[][..], &[round]] {
        let told = Told {
            beds: &beds,
            sea: [[1.0, peak, 0.0, swell.height as f32], [1.0; 4]],
            high: 1.0,
            ..Told::default()
        };
        let (image, _) = render_told(&gpu, &[row], rounds, told, 0.0, Draw::Written);
        let mut shares = Vec::new();
        for x in [-12.0, -8.0, -4.0, 0.0, 6.0, 12.0] {
            let rest = |share: f64| match rounds {
                [] => DVec3::new(x, share, -25.0),
                _ => {
                    let out = DVec3::new(x, 0.0, -25.0) / RADIUS;
                    let up = (1.0 - out.length_squared()).sqrt();
                    centre + (out + DVec3::Y * up) * (RADIUS + share)
                }
            };
            let [share] = kept([swell], depth(rest(0.0)));
            let there = rest(share);
            let [_, seen, ..] = image[pixel(there.as_vec3())];
            let off = (f64::from(seen) - there.y).abs();
            assert!(off < 0.03, "{x}: {seen} is not {}", there.y);
            shares.push(share);
        }
        assert!(shares[0] == 0.0 && shares[5] > 0.2, "{shares:?}");
    }
}

/// Waves break on a planet's shore: they stand up where it gets shallow, run to
/// the land and not onto it, and stay where they are as the map goes on.
#[test]
fn waves_break_on_a_round_shore() {
    let Some(gpu) = gpu() else { return };
    let mut row = lake([-1.0e4, 1.0e4], [-1.0e4, 1.0e4], 0.0, 0.5);
    row.shape[2] = 0.0;
    row.wave_params[0] = 0.5;
    row.glow_source[3] = 7.0;
    const RADIUS: f64 = 2000.0;
    const CELL: f64 = 2.0;
    let round = RoundWater {
        row: 6,
        centre: DVec3::new(0.0, -RADIUS, 0.0),
        radius: RADIUS,
        below: 5.0,
        above: 5.0,
        extent: Extent::Sea,
        waves: 0.5,
        caustics: false,
    };
    // The land begins 60 m ahead, and the water gets a metre deeper every 20 m
    // from there.
    let bed = |first: [i64; 2]| {
        let depths: Vec<f32> = (0..SIDE * SIDE)
            .map(|index| ((index / SIDE) as i64 + first[1]) as f64 * CELL)
            .map(|z| ((z + 60.0) / 20.0) as f32)
            .collect();
        let map = BedMap {
            anchor: DVec3::ZERO,
            at: first.map(|first| -first as f64),
            ways: [DVec3::X, DVec3::Z].map(|way| way / CELL),
            breakers: Breakers::of(&depths, CELL).map(|fields| Breakers {
                fields,
                begins: first.map(|first| first as f64 * CELL),
                line: 0,
            }),
            depths: depths.into(),
        };
        [WaterBed {
            row: 6,
            maps: [Some(map), None],
        }]
    };
    let often = 1.43f32;
    let image = |first: [i64; 2], seconds: f32, high: f32| {
        let beds = bed(first);
        let phase = often * seconds;
        let told = Told {
            beds: &beds,
            // A sea of the breakers alone.
            sea: [[often, often, 0.0, 2.0 * high], [often; 4]],
            clock: [
                [often, phase, 1.28 * phase, seconds],
                [0.0, -1.0, high, 0.0],
            ],
            ..Told::default()
        };
        render_told(&gpu, &[row], &[round], told, 0.0, Draw::Written).0
    };
    // How high the surface is at places along the middle of the image.
    let heights = |image: &[[f32; 4]]| -> Vec<(f32, f32)> {
        let to_world = Mat4::from_cols_array(&camera().view_proj).inverse();
        (0..SIZE)
            .filter_map(|y| {
                let [row, height, ..] = image[(y * SIZE + SIZE / 2) as usize];
                let ndc = 1.0 - 2.0 * (y as f32 + 0.5) / SIZE as f32;
                let along = to_world.project_point3(Vec3::new(0.0, ndc, 0.5)) - EYE;
                (row > 0.0 && along.y < 0.0)
                    .then(|| (EYE.z + along.z * (height - EYE.y) / along.y, height))
            })
            .collect()
    };
    let rest = |z: f32| -z * z / (2.0 * RADIUS as f32);
    let highest = |heights: &[(f32, f32)], from: f32, to: f32| {
        let there = heights.iter().filter(|(z, _)| (from..to).contains(z));
        let over = there.map(|(z, height)| height - rest(*z));
        over.max_by(f32::total_cmp).expect("it is in view")
    };
    let mut crests = Vec::new();
    for step in 0..4 {
        let heights = heights(&image([-64, -64], 20.0 + 0.4 * step as f32, 0.6));
        assert!(highest(&heights, -55.0, -20.0) > 0.25, "{heights:?}");
        // On land there is only the water at rest, under the sand.
        assert!(highest(&heights, -90.0, -61.5) < 0.02, "{heights:?}");
        let there = heights.iter().filter(|(z, _)| (-55.0..-20.0).contains(z));
        let crest = there.max_by(|a, b| (a.1 - rest(a.0)).total_cmp(&(b.1 - rest(b.0))));
        crests.push(crest.expect("it is in view").0);
    }
    let shoreward = crests.windows(2).filter(|two| two[1] < two[0]).count();
    assert!(shoreward >= 2, "{crests:?}");
    // The map goes on with the eye, and nothing moves.
    let [was, is] = [[-64, -64], [-48, -72]].map(|first| image(first, 20.0, 0.6));
    let near = |pixel: &[f32; 4]| pixel[0] > 0.0 && pixel[1] > rest(-60.0);
    let pairs: Vec<_> = was.iter().zip(&is).filter(|(was, _)| near(was)).collect();
    assert!(pairs.len() > 10_000, "{}", pairs.len());
    for (was, is) in pairs {
        assert!((was[1] - is[1]).abs() < 0.02, "{was:?} {is:?}");
    }
    // Nor does a storm lay the sand bare behind a crest, which would cut off
    // the water that ran up the shore.
    for step in 0..4 {
        for (z, height) in heights(&image([-64, -64], 20.0 + step as f32, 3.5)) {
            let depth = (z + 60.0) / 20.0;
            if (0.1..2.0).contains(&depth) {
                let over = height - rest(z);
                assert!(over > -0.9 * depth, "{over} where it is {depth} deep");
            }
        }
    }
    // Without a sea there is nothing to break.
    let calm = heights(&image([-64, -64], 20.0, 0.0));
    assert!(highest(&calm, -90.0, -15.0) < 0.02, "{calm:?}");
}

/// The draws are indirect, so on DX12 `vs_main` would find 0 in
/// `instance_index` for every water (`helio_mesh_api::draw_slots`). Said here
/// too since most machines that run these tests draw with another API.
#[test]
fn a_draws_row_does_not_come_from_its_instance_index() {
    let shader = include_str!("../shaders/surface.wgsl");
    assert!(!shader.contains("@builtin(instance_index)"));
    assert!(shader.contains(&format!(
        "@location({}) flat_index: u32",
        helio_mesh_api::draw_slots::DRAW_SLOT_LOCATION
    )));
}

/// What the surface pass keeps of a water fragment, by the same two tests as
/// `fs_main`: the opaque scene in front of it and an opening (a portal) before
/// it.
const CUT_PROBE: &str = r#"
@fragment
fn fs_cut(in: VertexOutput) -> @location(0) vec4f {
    water_take(volumes[in.vol_index]);
    if !water_covers(in.surface_xz) { discard; }
    if water_surface_occluded(in.position) || water_behind_opening(in.position) { discard; }
    return vec4f(1.0);
}
"#;

/// A flat quad of the scene from four corners.
fn quad(corners: [Vec3; 4]) -> [[f32; 3]; 6] {
    let [a, b, c, d] = corners.map(|corner| corner.to_array());
    [a, b, c, a, c, d]
}

/// Draws a lake at height 0 over the depth of the opaque `scene` (triangles),
/// seen through `opening` if there is one (a quad in the world). Returns which
/// pixels show water.
fn water_over(gpu: &Gpu, scene: &[[f32; 3]], opening: Option<[Vec3; 4]>) -> Vec<bool> {
    let device = &gpu.device;
    let (surface, snippets) = crate::sun_reach::SunReach::maps(device).surface_shader(device);
    let source = format!("{surface}\n{CUT_PROBE}");
    let water = helio_core::shader::module_with(device, "Water cut probe", &source, &snippets);
    let solid = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            "@group(0) @binding(0) var<uniform> view_proj: mat4x4f;
             @vertex fn vs(@location(0) at: vec3f) -> @builtin(position) vec4f {
                 return view_proj * vec4f(at, 1.0);
             }"
            .into(),
        ),
    });
    let depth_state = Some(wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: Some(true),
        depth_compare: Some(helio_core::depth::NEARER),
        stencil: Default::default(),
        bias: Default::default(),
    });
    let solid_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &solid,
            entry_point: Some("vs"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 12,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3],
            })],
            compilation_options: Default::default(),
        },
        fragment: None,
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: depth_state.clone(),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let grid = super::vertex_buffers();
    let water_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &water,
            entry_point: Some("vs_main"),
            buffers: &grid,
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &water,
            entry_point: Some("fs_cut"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba32Float.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: depth_state,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });

    let init = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let uniform = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM;
    let camera = camera();
    let view_proj = init(bytemuck::cast_slice(&camera.view_proj), uniform);
    let cameras = init(bytemuck::cast_slice(&[camera, camera]), uniform);
    let mut table = [GpuWaterVolume::zeroed(); MAX_SIM_VOLUMES as usize];
    table[0] = lake([-30.0, 30.0], [-60.0, -5.0], 0.0, 0.5);
    let volumes = init(bytemuck::cast_slice(&table), uniform);
    let origin = DVec3::ZERO;
    let from = From {
        origin,
        eye: origin + EYE.as_dvec3(),
    };
    let mut maps = ChangeMaps::new(device);
    let mapped = maps.prepare((device, &gpu.queue), &[], from);
    let mut places = WaterPlaces::new(device);
    let mut shore = ShoreTexture::new(device, AUTHORED_LAYERS);
    let mut surf = Surf::default();
    let surf_time = (origin, from.eye);
    let (its, _) = surf.prepare((device, &gpu.queue), &mut shore, &[], surf_time, 0.0);
    let mut beds = Beds::new(device);
    let deep = beds.prepare((device, &gpu.queue), &[], origin);
    places.prepare(
        &gpu.queue,
        &[],
        &mapped,
        from,
        (|_| 0.0, [0.0; 2]),
        Shores {
            sea: Default::default(),
            beds: deep,
            surf: its,
            surf_clock: Default::default(),
        },
    );
    let flat = texture(
        device,
        4,
        4,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::TEXTURE_BINDING,
    )
    .create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let sampler = device.create_sampler(&Default::default());
    let shore_params = init(&[0u8; 32], uniform);
    let viewport = init(
        bytemuck::cast_slice(&[SIZE as f32, SIZE as f32, 0.0, 0.0]),
        uniform,
    );

    let target = |format, usage| texture(device, SIZE, 1, format, usage);
    let scene_depth = target(
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    )
    .create_view(&Default::default());
    // The mask as the portals' pass leaves it: the opening's id and the depth
    // of its plane.
    let mask = target(
        wgpu::TextureFormat::Rg32Uint,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    if let Some(corners) = opening {
        let inverse = Mat4::from_cols_array(&camera.view_proj).inverse();
        let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
        let mut texels = vec![[0u32; 2]; (SIZE * SIZE) as usize];
        for (i, texel) in texels.iter_mut().enumerate() {
            let ndc = |at: u32| (at as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
            let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
            let far = inverse.project_point3(Vec3::new(ndc(x), -ndc(y), 0.5));
            let ray = far - EYE;
            let hit = EYE + ray * (corners[0] - EYE).dot(normal) / ray.dot(normal);
            let inside = (0..4).all(|side| {
                let (a, b) = (corners[side], corners[(side + 1) % 4]);
                (b - a).cross(hit - a).dot(normal) >= 0.0
            });
            if inside {
                let clip = Mat4::from_cols_array(&camera.view_proj) * Vec4::from((hit, 1.0));
                *texel = [1, (clip.z / clip.w).to_bits()];
            }
        }
        gpu.queue.write_texture(
            mask.as_image_copy(),
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIZE * 8),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
        );
    }
    let mask = mask.create_view(&Default::default());

    fn buffer(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        }
    }
    fn view(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        }
    }
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &water_pipeline.get_bind_group_layout(0),
        entries: &[
            buffer(0, &cameras),
            buffer(1, &volumes),
            view(2, &flat),
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            buffer(7, &viewport),
            view(8, &scene_depth),
            view(12, &flat),
            view(13, maps.view()),
            buffer(14, places.buffer()),
            view(15, shore.view()),
            buffer(16, &shore_params),
            view(26, beds.view()),
            view(38, &mask),
        ],
    });
    let solid_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &solid_pipeline.get_bind_group_layout(0),
        entries: &[buffer(0, &view_proj)],
    });
    let scene_vertices = init(bytemuck::cast_slice(scene), wgpu::BufferUsages::VERTEX);

    let (vertices, indices, _) = crate::make_top_grid(device);
    let mut draws = SurfaceDraws::new(device, &crate::top_grid_radii());
    let planes = helio_core::depth::frustum_planes(camera.view_proj);
    gpu.queue.write_buffer(
        draws.view_buffer(),
        0,
        bytemuck::bytes_of(&SurfaceDraws::view_of(&planes, EYE.to_array(), 0.0)),
    );
    let color = target(
        wgpu::TextureFormat::Rgba32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let color_view = color.create_view(&Default::default());
    let water_depth = target(
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
    )
    .create_view(&Default::default());
    let pixels = readback(device, u64::from(SIZE * SIZE) * 16);

    let mut encoder = device.create_command_encoder(&Default::default());
    let mut commands = CommandRecorder::from_encoder(&mut encoder);
    draws.encode(device, &mut commands, &volumes, places.buffer());
    drop(commands);
    let attach = |view| {
        Some(wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(helio_core::depth::CLEAR),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        })
    };
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[],
            depth_stencil_attachment: attach(&scene_depth),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&solid_pipeline);
        pass.set_bind_group(0, &solid_group, &[]);
        pass.set_vertex_buffer(0, scene_vertices.slice(..));
        pass.draw(0..scene.len() as u32, 0..1);
    }
    {
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: attach(&water_depth),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let mut pass = RenderCmds::from_wgpu(pass);
        pass.set_pipeline(&water_pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.set_vertex_buffer(0, vertices.slice(..));
        pass.set_vertex_buffer(1, draws.rows.slice(..));
        pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
        draws.draw(&mut pass);
    }
    encoder.copy_texture_to_buffer(
        color.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &pixels,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIZE * 16),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit([encoder.finish()]);
    let image: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&read(gpu, &pixels));
    image.iter().map(|pixel| pixel[0] != 0.0).collect()
}

/// A sea bed that slopes up out of the water (the terrain) and a post that
/// stands in it (a mesh): the water ends at each where it is nearer, and
/// covers what of them is under it.
#[test]
fn water_ends_at_the_ground_and_at_a_mesh_that_stand_out_of_it() {
    let Some(gpu) = gpu() else { return };
    // 4 m down at 10 m away, 3 m up at 45 m: the shore is at 30 m.
    let ground = |x: f32, z: f32| Vec3::new(x, -4.0 + (-z - 10.0) * 0.2, z);
    let mut scene = quad([
        ground(-30.0, -10.0),
        ground(30.0, -10.0),
        ground(30.0, -45.0),
        ground(-30.0, -45.0),
    ])
    .to_vec();
    // A post 2 m wide, its front face 18 m away, from the bed to 3 m up.
    scene.extend(quad([
        Vec3::new(-1.0, -4.0, -18.0),
        Vec3::new(1.0, -4.0, -18.0),
        Vec3::new(1.0, 3.0, -18.0),
        Vec3::new(-1.0, 3.0, -18.0),
    ]));
    let water = water_over(&gpu, &scene, None);
    let at = |point: Vec3| water[pixel(point)];
    // Over the submerged ground, and over the post's foot.
    assert!(at(ground(6.0, -20.0)), "over the sea bed");
    assert!(at(Vec3::new(0.0, -1.0, -18.0)), "over the post under water");
    // Not over what stands out of it.
    assert!(!at(ground(6.0, -40.0)), "over the beach");
    assert!(!at(Vec3::new(0.0, 1.5, -18.0)), "over the post");
    // Nor behind the post: this is the water's own place there, seen through it.
    let behind = EYE + (Vec3::new(0.0, 1.0, -18.0) - EYE) * (EYE.y / (EYE.y - 1.0));
    assert!(behind.z < -18.0 && behind.y.abs() < 1e-4);
    assert!(!at(behind), "through the post");
}

/// Water behind a wall with a portal in it does not show inside the opening,
/// where the scene's depth is the other place's (here the sky); water in front
/// of the opening still does.
#[test]
fn water_behind_an_opening_does_not_show_in_it() {
    let Some(gpu) = gpu() else { return };
    // A window 8 m wide, 20 m away, reaching from under the water to 4 m up.
    let opening = [
        Vec3::new(-4.0, -3.0, -20.0),
        Vec3::new(4.0, -3.0, -20.0),
        Vec3::new(4.0, 4.0, -20.0),
        Vec3::new(-4.0, 4.0, -20.0),
    ];
    let open = water_over(&gpu, &[[0.0; 3]; 3], None);
    let cut = water_over(&gpu, &[[0.0; 3]; 3], Some(opening));
    let (behind, before, beside) = (
        pixel(Vec3::new(0.0, 0.0, -30.0)),
        pixel(Vec3::new(0.0, 0.0, -16.0)),
        pixel(Vec3::new(14.0, 0.0, -30.0)),
    );
    assert!(open[behind] && open[before] && open[beside]);
    assert!(!cut[behind], "through the opening");
    assert!(cut[before], "in front of the opening");
    assert!(cut[beside], "beside the opening");
}
