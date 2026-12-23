//! The flat surfaces of two volumes, drawn on a GPU by the real grid, draw
//! writer (`surface_draws.wgsl`) and vertex stage (`vs_main`), seen over one
//! another; a probe fragment stage writes which surface each pixel shows.

use bytemuck::Zeroable;
use glam::{DVec3, Mat4, Vec3, Vec4};
use helio_core::{CommandRecorder, GpuCameraUniforms, RenderCmds};
use wgpu::util::DeviceExt;

use super::SurfaceDraws;
use crate::places::{From, RoundWater, WaterPlaces};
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
    let whole = water_is_round() && !water.bounded;
    if !whole && (any(in.surface_xz < water.lo) || any(in.surface_xz > water.hi)) {
        discard;
    }
    return vec4f(f32(in.vol_index) + 1.0, in.world_pos.y, vol.water_color.x,
        select(0.0, 1.0, water_reflects_capture(vol)));
}
"#;

fn lake(x: [f32; 2], z: [f32; 2], rest: f32, color: f32) -> GpuWaterVolume {
    let mut row = GpuWaterVolume::zeroed();
    row.bounds_min = [x[0], rest - 2.0, z[0], 0.0];
    row.bounds_max = [x[1], rest + 2.0, z[1], rest];
    row.water_color[0] = color;
    row.world_phase[2] = 1.0;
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
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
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
    })
}

/// Renders the flat surfaces of `rows`, the capture mirrored about height
/// `plane`: by the written indirect draws, or (`whole_grid`) by every index of
/// the grid for each row. Returns the pixels and each row's index count.
fn render(
    gpu: &Gpu,
    rows: &[GpuWaterVolume],
    rounds: &[RoundWater],
    plane: f32,
    whole_grid: bool,
) -> (Vec<[f32; 4]>, Vec<u32>) {
    let device = &gpu.device;
    let source = format!("{}\n{PROBE}", include_str!("../shaders/surface.wgsl"));
    let shader = helio_core::shader::module_with(
        device,
        "Water surface probe",
        &source,
        &[
            helio_frame_api::gbuffer::SURFACE_SNIPPET,
            helio_frame_api::gbuffer::BSDF_SNIPPET,
            crate::WATER_VOLUME_SNIPPET,
            crate::WATER_PLACE_SNIPPET,
            helio_pass_hiz::HIZ_SNIPPET,
            crate::pipeline::WATER_SHORE_SNIPPET,
            helio_frame_api::lighting::sky::SKY_SNIPPET,
            crate::pipeline::WATER_SKY_SNIPPET,
            helio_light_api::LIGHT_LIST_SNIPPET,
            helio_light_api::LIGHT_ZBINS_SNIPPET,
            helio_light_api::SUN_OCCLUSION_SNIPPET,
        ],
    );
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(crate::vec4_vbl())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_probe"),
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
    places.prepare(&gpu.queue, rounds, from, |_| 0.0);
    let places = places.buffer();
    let shore_params = storage(&[0u8; 32]);
    let view_of = |layers| {
        texture(
            device,
            4,
            layers,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::TEXTURE_BINDING,
        )
        .create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        })
    };
    // A flat sea: zeroed spectrum, interaction and shore fields.
    let displacement = view_of(4);
    let slopes = view_of(4);
    let interaction = view_of(3 * MAX_SIM_VOLUMES);
    let shore = view_of(2);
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
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            buffer(0, &cameras),
            buffer(1, &volumes),
            view(2, &displacement),
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            view(12, &slopes),
            view(13, &interaction),
            buffer(14, places),
            view(15, &shore),
            buffer(16, &shore_params),
            buffer(19, &reflection),
        ],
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
    draws.encode(
        device,
        &mut CommandRecorder::from_encoder(&mut encoder),
        &volumes,
        places,
    );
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
        pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
        if whole_grid {
            for row in 0..rows.len() as u32 {
                pass.draw_indexed(0..index_count, 0, row..row + 1);
            }
        } else {
            draws.draw(&mut pass);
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
            let (image, _) = render(&gpu, &rows, &[], plane, false);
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
    let (clipped, counts) = render(&gpu, &rows, &[], 0.0, false);
    // The reference: the same boxes as oceans, so no vertex moves.
    let reference = rows.map(|mut row| {
        row.world_phase[2] = 0.0;
        row
    });
    let (whole, _) = render(&gpu, &reference, &[], 0.0, true);
    assert!(whole.iter().any(|p| p[0] == 1.0) && whole.iter().any(|p| p[0] == 2.0));
    let differing = clipped.iter().zip(&whole).filter(|(a, b)| a != b).count();
    assert_eq!(differing, 0);
    assert!(counts[0] > 0 && counts[1] > 0);
}

#[test]
fn a_surface_costs_the_rings_it_covers() {
    let Some(gpu) = gpu() else { return };
    let mut ocean = low();
    ocean.world_phase[2] = 0.0;
    let far = lake([-10.0, 10.0], [-510.0, -490.0], 0.0, 0.0);
    let behind = lake([-10.0, 10.0], [190.0, 210.0], 0.0, 0.0);
    let mut river = low();
    river.world_phase[3] = 1.0;
    let (_, counts) = render(&gpu, &[ocean, far, behind, river], &[], 0.0, false);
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
        lake: None,
        waves: 0.0,
        caustics: false,
    };
    let mut row = lake([-300.0, 300.0], [-300.0, 300.0], 0.0, 0.5);
    row.world_phase[2] = 0.0;
    row.sim_dynamics[3] = 7.0;
    let (image, _) = render(&gpu, &[row], &[sea], 0.0, false);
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
        lake: Some(crate::Lake {
            rotation: turn,
            half: glam::DVec2::new(4.0, 3.0),
        }),
        waves: 0.0,
        caustics: false,
    };
    let mut row = lake([-9.0, 9.0], [-40.0, -20.0], 0.0, 0.5);
    row.sim_dynamics[3] = 3.0;
    let (image, counts) = render(&gpu, &[row], &[lake_there], 0.0, false);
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
