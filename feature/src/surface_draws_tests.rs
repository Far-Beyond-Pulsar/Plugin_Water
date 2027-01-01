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
use crate::debug_views::{
    legend, WATER_BOUNDS_VIEW, WATER_DEPTH_VIEW, WATER_FLOW_VIEW, WATER_WAVES_VIEW,
};
use crate::places::{Extent, From, RoundWater, Shores, WaterPlaces};
use crate::shoreline::{ShoreTexture, WaterShoreMap, AUTHORED_LAYERS};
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
fn fs_probe_under(in: VertexOutput) -> @location(0) vec4f {
    water_take(volumes[in.vol_index]);
    water_up_here = water_up(in.world_pos);
    // (`water_face` is the upper side.)
    let face = -water_face(in.world_pos);
    let wave = water_sea(in.surface_xz).wave;
    let told = shore_curl_slope(wave, in.cell_size, wave.slope);
    if told.z >= 0.0 { discard; }
    let normal = water_turn(in.surface_xz) * normalize(vec3f(-told.x, told.z, -told.y));
    return vec4f(f32(in.vol_index) + 1.0, in.world_pos.y, dot(face, normal), dot(normal, water_up_here));
}

@fragment
fn fs_probe_mesh(in: VertexOutput) -> @location(0) vec4f {
    water_take(volumes[in.vol_index]);
    water_up_here = water_up(in.world_pos);
    let face = water_face(in.world_pos);
    let told = water_turn(in.surface_xz) * normalize(vec3f(-in.slope.x, 1.0, -in.slope.y));
    return vec4f(f32(in.vol_index) + 1.0, in.world_pos.y, distance(face, told), water_falling(face));
}

@fragment
fn fs_probe_beach(in: VertexOutput) -> @location(0) vec4f {
    let vol = volumes[in.vol_index];
    water_take(vol);
    let sea = water_sea(in.surface_xz);
    // The water stands level: all of its depth is under the pixel.
    let foam = water_foam(max(sea.depth, 0.0), 0.01, in.surface_xz, sea, vol);
    return vec4f(in.surface_xz, foam, water_shore_factor(max(sea.depth, 0.0), vol));
}

@fragment
fn fs_probe_slope(in: VertexOutput) -> @location(0) vec4f {
    water_take(volumes[in.vol_index]);
    let normal = water_total_normal_fragment(in.surface_xz, water_sea(in.surface_xz), in.cell_size);
    return vec4f(in.surface_xz, -normal.xz / normal.y);
}

/// The fragments `fs_main` keeps.
@fragment
fn fs_probe_cut(in: VertexOutput, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    _ = water_shows(in, front);
    return vec4f(1.0);
}
"#;

/// The middles of the spray's droplets: how near its very middle a pixel is (1 on
/// it), how far each is before the eye, how white it is, and by which light.
const SPRAY_PROBE: &str = r#"
@fragment
fn fs_probe_spray(in: VertexOutput) -> @location(0) vec4f {
    let off = length(in.uv);
    if in.alpha <= 0.02 || off > 0.2 { discard; }
    return vec4f(1.0 - off, in.view_z, in.alpha, in.light.y);
}
"#;

/// How much of each pixel the spray hides.
const SPRAY_COVER_PROBE: &str = r#"
@fragment
fn fs_probe_cover(in: VertexOutput) -> @location(0) vec4f {
    return vec4f(spray_covers(in));
}
"#;

/// The ground of `waves_break` from above, four pixels a metre,
/// as [`crate::wet`] wets it: its film, foam, damp and shine. The first row of
/// pixels is 56 m ahead of the eye.
const WET_PROBE: &str = r#"
@fragment
fn fs_probe_wet(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let xz = vec2f((pixel.x - 128.0) * 0.25, -56.0 - pixel.y * 0.25);
    water_take(volumes[0]);
    let rest = -0.5 * water.curve * dot(xz, xz);
    let wet = wet_at(vec3f(xz.x, rest - (xz.y + 60.0) / 20.0, xz.y), 1.0);
    return vec4f(wet.film, wet.foam, wet.damp, wet.shine);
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
    /// As [`Draw::Written`], but only what faces down: water under a lip. A
    /// pixel shows the row + 1, the height, how near the triangle's normal is to
    /// the one that is told (the cosine), and how far up that points.
    Under,
    /// The spray of the breakers, by [`SPRAY_PROBE`].
    Spray,
    /// That of the authored map of `Told::shore`, by [`SPRAY_COVER_PROBE`].
    SprayCover,
    /// The wet ground, by [`WET_PROBE`].
    Wet,
    /// Flat surfaces in a debug view (`debug_views.rs`), over ground that is
    /// `GROUND` metres ahead of the camera everywhere.
    View(u32),
    /// Flat surfaces. A pixel shows the place on the map and then the shore's foam
    /// and how much the water has softened into the shore.
    Beach,
    /// Flat surfaces. A pixel shows the place on the map and the surface's slope.
    Slope,
    /// Flat surfaces over the depth of an opaque scene (triangles). A pixel
    /// shows 1 where there is water.
    Over(&'a [[f32; 3]]),
}
const GROUND: f32 = 130.0;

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
    camera_from(EYE)
}

fn camera_from(eye: Vec3) -> GpuCameraUniforms {
    let ahead = eye + Vec3::new(0.0, -10.0, -40.0);
    let view = glam::camera::rh::view::look_at_mat4(eye, ahead, Vec3::Y);
    let proj = helio_core::depth::perspective(1.0, 1.0, 0.1);
    GpuCameraUniforms::new(view, proj, eye, 0.1, 1000.0, 0, [0.0; 2], proj * view)
}

fn pixel(point: Vec3) -> usize {
    pixel_from(EYE, point)
}

fn pixel_from(eye: Vec3, point: Vec3) -> usize {
    let clip = Mat4::from_cols_array(&camera_from(eye).view_proj) * Vec4::from((point, 1.0));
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
    /// How that patch slopes everywhere.
    slope: [f32; 2],
    /// The time of their breakers.
    clock: GpuClock,
    /// Every patch of the spectrum has waves up to `high`, not one height.
    rough: bool,
    /// Where they are seen from, if not from `EYE`.
    eye: Option<Vec3>,
    /// The authored shore, and the time of its waves.
    shore: Option<(&'a WaterShoreMap, f32)>,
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
    let seen_from = told.eye.unwrap_or(EYE);
    let (surface, mut snippets) =
        crate::sun_reach::SunReach::maps(device).surface_shader(device, false);
    snippets.push(crate::WATER_PICK_SNIPPET);
    snippets.push(helio_frame_api::media::SNIPPET);
    if matches!(what, Draw::Wet) {
        snippets = crate::wet::SNIPPETS.to_vec();
    }
    let source = match what {
        Draw::Wet => format!("{}\n{WET_PROBE}", include_str!("../shaders/wet_shore.wgsl")),
        Draw::Spray => format!("{}\n{SPRAY_PROBE}", include_str!("../shaders/spray.wgsl")),
        Draw::SprayCover => format!(
            "{}\n{SPRAY_COVER_PROBE}",
            include_str!("../shaders/spray.wgsl")
        ),
        _ => format!("{surface}\n{PROBE}"),
    };
    let shader = helio_core::shader::module_with(device, "Water surface probe", &source, &snippets);
    let (grid, mesh) = (super::vertex_buffers(), super::mesh_vertex_buffers());
    let (vertex_stage, probe, buffers) = match what {
        Draw::Mesh(..) => ("vs_mesh", "fs_probe_mesh", &mesh[..]),
        Draw::View(_) => ("vs_main", "fs_view", &grid[..]),
        Draw::Beach => ("vs_main", "fs_probe_beach", &grid[..]),
        Draw::Slope => ("vs_main", "fs_probe_slope", &grid[..]),
        Draw::Under => ("vs_main", "fs_probe_under", &grid[..]),
        Draw::Over(_) => ("vs_main", "fs_probe_cut", &grid[..]),
        Draw::Spray => ("vs_breaker", "fs_probe_spray", &[][..]),
        Draw::SprayCover => ("vs_breaker", "fs_probe_cover", &[][..]),
        Draw::Wet => ("vs_main", "fs_probe_wet", &[][..]),
        _ => ("vs_main", "fs_probe", &grid[..]),
    };
    let constants = match what {
        Draw::View(mode) => vec![("WATER_VIEW", f64::from(mode - WATER_DEPTH_VIEW))],
        _ => Vec::new(),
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
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            targets: &[Some(wgpu::TextureFormat::Rgba32Float.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(match what {
                Draw::Wet => wgpu::CompareFunction::Always,
                _ => helio_core::depth::NEARER,
            }),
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
    let camera = camera_from(seen_from);
    let cameras = storage(bytemuck::cast_slice(&[camera, camera]));
    let mut mirrored = camera;
    mirrored.position_near[1] = 2.0 * plane - seen_from.y;
    let reflection = storage(bytemuck::cast_slice(&[mirrored, mirrored]));
    let origin = DVec3::ZERO;
    let mut places = WaterPlaces::new(device);
    let from = From {
        origin,
        eye: origin + seen_from.as_dvec3(),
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
    let mut shore_words = [0.0f32; 8];
    if let Some((map, seconds)) = told.shore {
        shore.send(&gpu.queue, 0, &map.shore);
        shore.send(&gpu.queue, 1, &map.travel);
        // Its middle and size, then full breakers and their time.
        let [x, z] = map.center_xz.map(|at| at as f32);
        let [wide, deep] = map.extent_xz;
        shore_words = [x, z, wide, deep, 1.0, seconds, 0.0, 0.0];
    }
    let shore_params = storage(bytemuck::cast_slice(&shore_words));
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
    for layer in 0..if told.rough { 4 } else { 1 } {
        // (Any numbers that go up and down from one texel to the next.)
        let texels: [_; 16] = std::array::from_fn(|texel| {
            let high = match (told.rough, (texel * 7 + layer * 5) % 16) {
                (true, step) => told.high * (step as f32 / 7.5 - 1.0),
                (false, _) => told.high,
            };
            [0.0, high, 0.0, 0.0].map(|value| half::f16::from_f32(value).to_bits())
        });
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer as u32,
                },
                ..waves.as_image_copy()
            },
            bytemuck::cast_slice(&texels),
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
    }
    let (slope_moments, slopes) = view_of(4);
    let slope = [told.slope[0], told.slope[1], 0.0, 0.0];
    gpu.queue.write_texture(
        slope_moments.as_image_copy(),
        bytemuck::cast_slice(&[slope.map(|value| half::f16::from_f32(value).to_bits()); 16]),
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
    // The spray of the first water, all that is within 350 m of the eye.
    let spray = surf.spray(eye, 350.0).next();
    let (droplets, near) = spray.map_or((vec![[0.0; 4]], Vec::new()), |(its, near)| {
        (its.places.clone(), near)
    });
    let authored = told
        .shore
        .map(|(map, _)| crate::pack_shore_spray_emitters(map, crate::MAX_WATER_SPRAY_EMITTERS));
    let (droplets, near, size_of, first) = match authored {
        Some(droplets) => {
            let near = vec![0..droplets.len() as u32];
            (droplets, near, 1.0, u32::MAX)
        }
        None => (droplets, near, 0.2, 0),
    };
    let params = crate::GpuWaterSprayParams {
        amount: 1.0,
        size: size_of,
        max_distance: 350.0,
        emitter_count: droplets.len() as u32,
        waters: [first, u32::MAX, u32::MAX, u32::MAX],
        share: [1.0; 4],
    };
    let droplets = storage(bytemuck::cast_slice(&droplets));
    let params = storage(bytemuck::bytes_of(&params));
    let no_sky = storage(&[0; 4096]);
    let sky_view = texture(
        device,
        4,
        1,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let sky_view = sky_view.create_view(&Default::default());
    let no_medium = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d::default(),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let no_medium = no_medium.create_view(&Default::default());
    let size = SIZE as f32;
    let viewport = storage(bytemuck::cast_slice(&[size, size, 1.0 / size, 1.0 / size]));
    let ground = texture(
        device,
        SIZE,
        1,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    )
    .create_view(&Default::default());
    let nearest = device.create_sampler(&Default::default());
    let air = storage(&[0u8; helio_frame_api::wind::FRAME_BYTES as usize]);
    let of_view = match what {
        Draw::View(_) => vec![
            buffer(7, &viewport),
            view(8, &ground),
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::Sampler(&nearest),
            },
            buffer(37, &air),
        ],
        Draw::Over(_) => vec![buffer(7, &viewport), view(8, &ground), buffer(37, &air)],
        _ => Vec::new(),
    };
    let its_own: Vec<_> = its_own
        .into_iter()
        // (Only these ask for the capture.)
        .filter(|entry| entry.binding != 19 || matches!(what, Draw::Written | Draw::WholeGrid))
        .collect();
    let mut draws = SurfaceDraws::new(device, &crate::top_grid_radii());
    let entries = match what {
        Draw::Spray | Draw::SprayCover => vec![
            buffer(0, &cameras),
            buffer(1, &droplets),
            buffer(2, &draws.eye_surfaces),
            buffer(5, &volumes),
            view(6, &displacement),
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            buffer(8, places),
            buffer(9, &params),
            view(11, maps.view()),
            view(13, &no_medium),
            buffer(14, &no_sky),
            view(15, shore.view()),
            buffer(16, &shore_params),
            buffer(20, &no_sky),
            view(21, &sky_view),
            view(26, beds.view()),
        ]
        .into_iter()
        // What the spray softens into: the ground, `GROUND` metres ahead.
        .chain(match what {
            Draw::SprayCover => vec![view(10, &ground), view(12, &ground)],
            _ => Vec::new(),
        })
        .collect(),
        Draw::Wet => vec![
            buffer(1, &volumes),
            buffer(2, places),
            view(15, shore.view()),
            buffer(16, &shore_params),
        ],
        _ => [&both[..], &its_own, &of_view].concat(),
    };
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });

    let (vertices, indices, index_count) = crate::make_top_grid(device);
    let planes = helio_core::depth::frustum_planes(camera.view_proj);
    let view = SurfaceDraws::view_of(0, &planes, seen_from.to_array(), 0.0);
    gpu.queue.write_buffer(
        draws.set_views(device, &[view]),
        0,
        bytemuck::bytes_of(&view),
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
    use wgpu::BindingResource::{Sampler, TextureView};
    let asked = [
        (5, TextureView(&displacement)),
        (6, Sampler(&sampler)),
        (7, TextureView(maps.view())),
        (15, TextureView(shore.view())),
        (16, shore_params.as_entire_binding()),
        (26, TextureView(beds.view())),
    ];
    draws.encode(device, &mut commands, &volumes, places, asked);
    drop(commands);
    encoder.copy_buffer_to_buffer(&draws.draws, 0, &written, 0, written.size());
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &ground,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(camera.proj[14] / GROUND),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    if let Draw::Over(scene) = what {
        draw_scene(device, &mut encoder, &ground, &camera, scene);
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
        pass.set_vertex_buffer(2, draws.eye_surfaces.slice(..));
        pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
        match what {
            Draw::Written
            | Draw::Under
            | Draw::View(_)
            | Draw::Beach
            | Draw::Slope
            | Draw::Over(_) => draws.draw(&mut pass),
            Draw::WholeGrid => {
                for row in 0..rows.len() as u32 {
                    pass.draw_indexed(0..index_count, 0, row..row + 1);
                }
            }
            Draw::Wet => pass.draw(0..3, 0..1),
            Draw::Mesh(_, indices) => draws.draw_meshes(&mut pass, indices.len() as u32),
            Draw::Spray | Draw::SprayCover => {
                near.iter().for_each(|near| pass.draw(0..6, near.clone()))
            }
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

/// Draws the depth of the opaque `scene` into `depth`, over nothing (sky).
fn draw_scene(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    depth: &wgpu::TextureView,
    camera: &GpuCameraUniforms,
    scene: &[[f32; 3]],
) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            "@group(0) @binding(0) var<uniform> view_proj: mat4x4f;
             @vertex fn vs(@location(0) at: vec3f) -> @builtin(position) vec4f {
                 return view_proj * vec4f(at, 1.0);
             }"
            .into(),
        ),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 12,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3],
            })],
            compilation_options: Default::default(),
        },
        fragment: None,
        primitive: Default::default(),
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
    let init = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let view_proj = init(
        bytemuck::cast_slice(&camera.view_proj),
        wgpu::BufferUsages::UNIFORM,
    );
    let vertices = init(bytemuck::cast_slice(scene), wgpu::BufferUsages::VERTEX);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: view_proj.as_entire_binding(),
        }],
    });
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(helio_core::depth::CLEAR),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.set_vertex_buffer(0, vertices.slice(..));
    pass.draw(0..scene.len() as u32, 0..1);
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

/// The grid's rings, each coarser than the one inside it, share their vertices:
/// no edge of a triangle ends in the middle of another's, where a wave would
/// open a crack. The same holds where `vs_main` takes every other column.
#[test]
fn the_rings_of_the_grid_meet_without_a_gap() {
    let columns = crate::TOP_GRID_ANGULAR;
    let rings = crate::top_grid_radii().len() as u32;
    let all = crate::top_grid_indices(rings);
    for halved in [false, true] {
        let place = |vertex: u32| match vertex {
            0 => 0,
            _ if halved => {
                let column = (vertex - 1) % columns;
                vertex - column + (column & !1)
            }
            _ => vertex,
        };
        // How often each way along each edge is gone.
        let mut edges = std::collections::HashMap::new();
        for corners in all.chunks_exact(3) {
            let [a, b, c] = [corners[0], corners[1], corners[2]].map(place);
            if a == b || b == c || c == a {
                continue;
            }
            for way in [(a, b), (b, c), (c, a)] {
                *edges.entry(way).or_insert(0u32) += 1;
            }
        }
        let rim = 1 + (rings - 1) * columns;
        let mut around = 0;
        for (&(from, to), &times) in &edges {
            assert_eq!(times, 1, "{from} to {to} is drawn over itself");
            if !edges.contains_key(&(to, from)) {
                assert!(from >= rim && to >= rim, "a gap from {from} to {to}");
                around += 1;
            }
        }
        assert_eq!(around, if halved { columns / 2 } else { columns });
    }
}

/// A rough sea has no hole in it from any height, and the grid's step to half
/// its columns, 60 metres up, moves it by less than a tenth of its waves.
#[test]
fn a_rough_sea_is_whole_as_the_grid_changes_with_height() {
    let Some(gpu) = gpu() else { return };
    // (The probe keeps to the box, so that has to hold what is seen.)
    let mut sea = lake([-9000.0, 9000.0], [-9000.0, 9000.0], 0.0, 0.5);
    sea.shape[2] = 0.0;
    sea.wave_params[0] = 1.0;
    let seen = |height: f32| {
        let told = Told {
            high: 0.8,
            rough: true,
            eye: Some(Vec3::new(3.0, height, -2.0)),
            ..Told::default()
        };
        render_told(&gpu, &[sea], &[], told, 0.0, Draw::Written).0
    };
    // The horizon is a quarter of the slope 10 in 40 above the middle.
    let horizon = (SIZE / 2 - SIZE / 8) as usize;
    let under = |image: &[[f32; 4]]| image[(horizon + 6) * SIZE as usize..].to_vec();
    for height in [4.0, 25.0, 59.9, 60.1, 400.0] {
        let image = under(&seen(height));
        let holes = image.iter().filter(|pixel| pixel[0] != 1.0).count();
        assert_eq!(holes, 0, "from {height} m");
        let (low, high) = image.iter().fold((0.0f32, 0.0f32), |(low, high), pixel| {
            (low.min(pixel[1]), high.max(pixel[1]))
        });
        println!("from {height} m: {low} to {high}");
        assert!(low < -0.1 && high > 0.1, "it is rough");
    }
    let (before, after) = (under(&seen(59.99)), under(&seen(60.01)));
    let moved = before.iter().zip(&after).map(|(a, b)| (a[1] - b[1]).abs());
    let most = moved.clone().fold(0.0, f32::max);
    let mean = moved.sum::<f32>() / before.len() as f32;
    println!("the step moves it by {mean} m, {most} at most");
    assert!(mean < 0.1 * 3.3, "{mean} m");
}

/// Where a pixel's colour is on a debug view's scale: 0 is its first stop.
fn on_the_scale(mode: u32, pixel: [f32; 4]) -> f32 {
    let colour = Vec3::from_slice(&pixel);
    assert!(colour.length() > 0.0, "nothing is drawn there");
    let stops = legend(mode).expect("a scale").stops;
    let stop = |index: usize| {
        let linear = |byte: u8| ((f32::from(byte) / 255.0 + 0.055) / 1.055).powf(2.4);
        Vec3::from(stops[index].color.map(linear))
    };
    let off = |at: &f32| {
        let first = (*at as usize).min(stops.len() - 2);
        let told = stop(first).lerp(stop(first + 1), at - first as f32);
        // (The surface's shape darkens a colour as a whole.)
        told.normalize().distance(colour.normalize()) + 0.01 * told.distance(colour)
    };
    let places = (0..=400).map(|step| step as f32 / 100.0);
    let place = places.min_by(|a, b| off(a).total_cmp(&off(b))).unwrap();
    assert!(off(&place) < 0.02, "{pixel:?} is no colour of {mode}");
    place
}

/// Near the water the waves over the eye say which side of them it is on, and
/// the faces of that side are drawn. Level with a sea at rest that is raised or
/// lowered past it, the side is the other one.
#[test]
fn the_waves_over_the_eye_say_which_side_it_is_on() {
    let Some(gpu) = gpu() else { return };
    let mut ocean = low();
    ocean.shape[2] = 0.0;
    ocean.wave_params[0] = 1.0;
    for (height, high) in [(2.0, 0.0), (2.0, 4.0), (-2.0, 0.0), (-2.0, -4.0)] {
        let told = Told {
            high,
            eye: Some(Vec3::new(0.0, height, 0.0)),
            ..Told::default()
        };
        let view = Draw::View(WATER_WAVES_VIEW);
        let (image, _) = render_told(&gpu, &[ocean], &[], told, 0.0, view);
        let drawn = image.iter().filter(|pixel| pixel[3] > 0.0).count();
        assert!(drawn > 0, "eye at {height} m, sea at {high} m");
    }
}

/// The debug views tell what the water is, in the colours of their legends.
#[test]
fn the_debug_views_show_depth_flow_waves_and_bounds() {
    let Some(gpu) = gpu() else { return };
    // (Higher than 24 m, where the shader does not ask how high the waves are at
    // the eye: Mesa's lavapipe crashes on that lookup in a fragment stage.)
    let eye = Vec3::new(0.0, 26.0, 60.0);
    let mut row = low();
    row.wave_params[0] = 1.0;
    let told = |high| Told {
        high,
        eye: Some(eye),
        ..Told::default()
    };
    let view = |mode, high| render_told(&gpu, &[row], &[], told(high), 0.0, Draw::View(mode)).0;
    let middle = Vec3::new(2.0, 0.0, -30.0);

    // The ground is a wall across the view: the ray through a place meets it as
    // much farther on as the wall is farther off than the place.
    let camera = Mat4::from_cols_array(&camera_from(eye).view);
    let depth = view(WATER_DEPTH_VIEW, 0.0);
    for place in [
        middle,
        Vec3::new(-8.0, 0.0, -20.0),
        Vec3::new(5.0, 0.0, -52.0),
    ] {
        let ahead = -camera.transform_point3(place).z;
        let under = eye.y * (GROUND / ahead - 1.0);
        let told = if under < 1.0 {
            under
        } else {
            1.0 + under.log(4.0)
        };
        let shown = on_the_scale(WATER_DEPTH_VIEW, depth[pixel_from(eye, place)]);
        println!("{under} m of water at {place}: {shown} of {told}");
        assert!((shown - told).abs() < 0.05);
    }

    let flow = view(WATER_FLOW_VIEW, 0.0);
    assert_eq!(
        on_the_scale(WATER_FLOW_VIEW, flow[pixel_from(eye, middle)]),
        0.0
    );

    // Raised by its waves as high as the surface is drawn.
    let drawn = render_told(&gpu, &[row], &[], told(0.4), 0.0, Draw::Written).0;
    let raised = drawn[pixel_from(eye, middle)][1];
    assert!(raised > 0.2);
    for (high, stands) in [(0.0, 0.0), (0.4, raised), (-0.4, -raised)] {
        let waves = view(WATER_WAVES_VIEW, high);
        let shown = on_the_scale(WATER_WAVES_VIEW, waves[pixel_from(eye, middle)]) - 2.0;
        println!("waves of {stands} m: {shown}");
        assert!((shown - stands).abs() < 0.05);
    }

    let bounds = view(WATER_BOUNDS_VIEW, 0.0);
    assert_eq!(
        on_the_scale(WATER_BOUNDS_VIEW, bounds[pixel_from(eye, middle)]),
        0.0
    );
    let edge = Vec3::new(2.0, 0.0, -10.1);
    assert_eq!(
        on_the_scale(WATER_BOUNDS_VIEW, bounds[pixel_from(eye, edge)]),
        4.0
    );
    // Where something changes the water its surface may change around it.
    let mut row = row;
    row.glow_source[3] = 7.0;
    let changed = [ChangedWater {
        row: 6,
        position: DVec3::new(0.0, 0.0, -25.0),
        rotation: glam::DQuat::IDENTITY,
        squares: [a_bank(|x, z, height| DVec3::new(x, height, z))].into(),
        behind: 0.0,
    }];
    let view = Draw::View(WATER_BOUNDS_VIEW);
    let told = Told {
        changed: &changed,
        ..told(0.0)
    };
    let bounds = render_told(&gpu, &[row], &[], told, 0.0, view).0;
    for (place, is) in [([0.0, 1.0, -25.0], 3.0), ([-12.0, 0.0, -25.0], 2.0)] {
        let shown = bounds[pixel_from(eye, Vec3::from(place))];
        assert_eq!(on_the_scale(WATER_BOUNDS_VIEW, shown), is, "{place:?}");
    }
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
            maps: [None, None, None],
        },
        WaterBed {
            row: 6,
            maps: [None, None, Some(map.clone())],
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

/// On a beach of a known slope the foam is a line at the water's edge, the water
/// softens into the sand, and its surface lies as flat as its waves have calmed
/// down there.
#[test]
fn foam_and_slopes_follow_a_beach() {
    use helio_water_api::shallow::{kept, Waves};
    let Some(gpu) = gpu() else { return };
    const WAVES: f32 = 0.5;
    let mut row = low();
    row.shape[2] = 0.0;
    row.glow_source[3] = 5.0;
    row.wave_params[0] = WAVES;
    (row.bounds_min[1], row.bounds_max[1]) = (-5.0, 5.0);
    let swell = Waves {
        height: 2.0,
        period: 12.0,
    };
    let peak = (std::f64::consts::TAU / swell.period) as f32;
    // It falls a quarter of a metre for each one, across the picture.
    let (sin, cos) = 0.3f64.sin_cos();
    let out = DVec3::new(cos, 0.0, sin);
    let middle = DVec3::new(0.0, 0.0, -25.0);
    let map = BedMap {
        anchor: middle,
        at: [40.0, 64.0],
        ways: [out, DVec3::new(-sin, 0.0, cos)].map(|way| way / 2.0),
        depths: (0..SIDE * SIDE)
            .map(|index| 0.5 * ((index % SIDE) as f32 - 40.0))
            .collect(),
        breakers: None,
    };
    let beds = [WaterBed {
        row: 4,
        maps: [Some(map), None, None],
    }];
    let slope = [0.2, -0.1];
    let draw = |what| {
        let told = Told {
            beds: &beds,
            sea: [[1.0, peak, 0.0, swell.height as f32], [1.0; 4]],
            slope,
            ..Told::default()
        };
        render_told(&gpu, &[row], &[], told, 0.0, what).0
    };
    // Each pixel of the water, with the depth there.
    let depths = |image: Vec<[f32; 4]>| -> Vec<(f64, [f32; 2])> {
        // (The grid goes on past the lake's box.)
        let its = |pixel: &[f32; 4]| pixel[0].abs() < 20.0 && (-60.0..-10.0).contains(&pixel[1]);
        let seen = image.into_iter().filter(its);
        seen.map(|[x, z, a, b]| {
            let place = DVec3::new(x.into(), 0.0, z.into());
            (0.25 * out.dot(place - middle), [a, b])
        })
        .collect()
    };
    let smooth = |x: f64| {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };

    let (mut line, mut land, mut deep) = (0, 0, 0);
    for (depth, [foam, softened]) in depths(draw(Draw::Beach)) {
        let (foam, softened) = (f64::from(foam), f64::from(softened));
        // White over 35 cm of water, so 1.4 m wide on this beach.
        if depth > 0.01 {
            let told = 0.9 * (1.0 - smooth(depth / 0.35));
            assert!(
                (foam - told).abs() < 0.02,
                "{depth}: foam {foam}, not {told}"
            );
        }
        // Whole again where it is three times as deep as the waves are high.
        let told = smooth(depth / (3.0 * f64::from(WAVES)));
        assert!(
            (softened - told).abs() < 0.01,
            "{depth}: {softened}, not {told}"
        );
        line += usize::from(foam > 0.45);
        land += usize::from(depth < 0.0);
        deep += usize::from(depth > 1.5);
    }
    println!("{line} pixels of foam, {land} of land, {deep} deep");
    assert!(line > 100 && land > 100 && deep > 100);

    let mut steepest = 0.0f64;
    for (depth, seen) in depths(draw(Draw::Slope)) {
        let [share] = kept([swell], depth);
        for (seen, whole) in seen.into_iter().zip(slope) {
            let told = share * f64::from(whole);
            let off = (f64::from(seen) - told).abs();
            assert!(off < 0.004, "{depth}: a slope of {seen}, not {told}");
            steepest = steepest.max(told);
        }
    }
    println!("the steepest is {steepest}");
    assert!(steepest > 0.02);
}

/// Waves break on a planet's shore: they stand up where it gets shallow, run to
/// the land and not onto it, and stay where they are as the map goes on.
#[test]
fn waves_break_on_a_round_shore() {
    waves_break(true);
}

/// And on that of flat water that nobody gave a shore map.
#[test]
fn waves_break_on_a_flat_shore() {
    waves_break(false);
}

fn waves_break(is_round: bool) {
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
    let map = |cell: f64, first: [i64; 2]| {
        let depths: Vec<f32> = (0..SIDE * SIDE)
            .map(|index| (((index / SIDE) as i64 + first[1]) as f64 + 0.5) * cell)
            .map(|z| ((z + 60.0) / 20.0) as f32)
            .collect();
        BedMap {
            anchor: DVec3::ZERO,
            at: first.map(|first| -first as f64 - 0.5),
            ways: [DVec3::X, DVec3::Z].map(|way| way / cell),
            breakers: Breakers::of(&depths, cell, first.map(|first| first as f64 * cell), 0),
            depths: depths.into(),
        }
    };
    // The narrow one leaves the breakers by the coast to the wide.
    let is_narrow = std::cell::Cell::new(true);
    let bed = |first: [i64; 2]| {
        [WaterBed {
            row: 6,
            maps: [
                is_narrow.get().then(|| map(CELL, first)),
                Some(map(2.0 * CELL, first)),
                None,
            ],
        }]
    };
    let waves = |often: f32, first: [i64; 2], seconds: f32, high: f32, what: Draw| {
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
        let rounds = if is_round { &[round][..] } else { &[] };
        render_told(&gpu, &[row], rounds, told, 0.0, what).0
    };
    let drawn = |first, seconds, high, what| waves(1.43, first, seconds, high, what);
    let image = |first, seconds, high| drawn(first, seconds, high, Draw::Written);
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
    let curve = if is_round { 1.0 / RADIUS as f32 } else { 0.0 };
    let rest = |z: f32| -0.5 * curve * z * z;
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
    // (What is less than 60 m from the eye, and in the middle of both maps.)
    let ground = Vec3::new(0.0, rest(60.0), -60.0);
    let below = pixel(ground) / SIZE as usize;
    let near = |index: usize, shown: &[f32; 4]| shown[0] > 0.0 && index / SIZE as usize >= below;
    let seen = was
        .iter()
        .enumerate()
        .filter(|(index, was)| near(*index, was));
    let seen: Vec<_> = seen.collect();
    assert!(seen.len() > 10_000, "{}", seen.len());
    for (index, was) in seen {
        // (Or between it and the next pixels: where a lip ends or a front stands
        // steep, the surface is another half a pixel on, and which one a pixel shows
        // goes by the last bit of a place.)
        let row = SIZE as usize;
        let beside = [index, index - 1, index + 1, index - row, index + row];
        let beside = beside.iter().filter_map(|index| is.get(*index));
        let (low, high) = beside.fold((f32::MAX, f32::MIN), |(low, high), is| {
            (low.min(is[1]), high.max(is[1]))
        });
        assert!(
            (low - 0.02..high + 0.02).contains(&was[1]),
            "{was:?} {:?}",
            is[index]
        );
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
    // Past the narrow map the wide one has them alone.
    is_narrow.set(false);
    let far = heights(&image([-64, -64], 20.0, 0.6));
    assert!(highest(&far, -55.0, -20.0) > 0.25, "{far:?}");
    assert!(highest(&far, -90.0, -61.5) < 0.02, "{far:?}");
    is_narrow.set(true);
    // Without a sea there is nothing to break.
    let calm = heights(&image([-64, -64], 20.0, 0.0));
    assert!(highest(&calm, -90.0, -15.0) < 0.02, "{calm:?}");

    // A high crest throws its lip forward on its way in: water over water. A low
    // one never does.
    let under = |high: f32| -> Vec<[f32; 4]> {
        (0..4)
            .flat_map(|step| waves(0.8, [-64, -64], 20.0 + 2.0 * step as f32, high, Draw::Under))
            .filter(|pixel| pixel[0] > 0.0)
            .collect()
    };
    assert!(under(0.15).is_empty());
    let lips = under(0.7);
    assert!(lips.len() > 1000, "{}", lips.len());
    // It is shaded as it is bent, but where a triangle goes round the lip's end.
    let told = lips.iter().filter(|pixel| pixel[2] > 0.9).count();
    assert!(told * 5 > lips.len() * 4, "{told} of {}", lips.len());

    // Spray leaves the crests, and falls where they break.
    let camera = camera();
    let [view, proj] = [camera.view, camera.proj].map(|m| Mat4::from_cols_array(&m));
    let seen = |first: [i64; 2], high: f32, middle: f32| -> Vec<Vec3> {
        let image = drawn(first, 20.0, high, Draw::Spray);
        let seen = image.iter().enumerate();
        let seen = seen.filter(|(_, pixel)| pixel[0] > middle);
        seen.map(|(index, pixel)| {
            let [x, y] = [index as u32 % SIZE, index as u32 / SIZE];
            let at = [x, y].map(|at| (at as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0);
            let far = pixel[1];
            assert!(pixel[3] > 0.5, "unlit: {pixel:?}");
            let place = Vec3::new(
                at[0] * far / proj.x_axis.x,
                -at[1] * far / proj.y_axis.y,
                -far,
            );
            view.inverse().transform_point3(place)
        })
        .collect()
    };
    let spray = |first, high| seen(first, high, 0.0);
    let droplets = spray([-64, -64], 0.7);
    assert!(droplets.len() > 40, "{}", droplets.len());
    for at in &droplets {
        let over = at.y - rest(at.truncate().extend(0.0).x.hypot(at.z));
        // (A droplet goes 0.3 m under the water that it left, which can be a trough.)
        assert!((-0.6..4.0).contains(&over), "{at} is {over} above the sea");
        assert!(
            (-62.0..0.0).contains(&at.z),
            "{at} is not where waves break"
        );
    }
    // Its places are the land's too.
    // (What a pixel hardly touches it may miss by the last bit of a place: only
    // what is about its middle is looked for.)
    let droplets = seen([-64, -64], 0.6, 0.9);
    let moved = spray([-48, -72], 0.6);
    let near = |at: &&Vec3| at.z < -20.0 && at.x.abs() < 10.0;
    let far: Vec<_> = droplets
        .iter()
        .filter(near)
        .map(|at| {
            let far = moved.iter().map(|is| is.distance(*at));
            (at, far.fold(f32::MAX, f32::min))
        })
        .collect();
    let stay = far.iter().filter(|(_, far)| *far < 0.2).count();
    // (Two droplets in one pixel are one, or not, by the last bit of a place.)
    assert!(stay > 10 && stay + 2 >= far.len(), "{far:?}");
    assert!(spray([-64, -64], 0.0).is_empty());

    // The waves run up the sand, which rises 1 in 20, and leave it wet: a few metres
    // in the 2 s that they have.
    let wet = |first, seconds: f32, high| drawn(first, seconds, high, Draw::Wet);
    let height = |index: usize| ((index as u32 / SIZE) as f32 * 0.25 - 4.0 + 0.125) / 20.0;
    let times: Vec<_> = (0..12)
        .map(|step| wet([-64, -64], 20.0 + 0.4 * step as f32, 0.6))
        .collect();
    let reach = |image: &[[f32; 4]]| {
        let film = image.iter().enumerate().filter(|(_, wet)| wet[0] > 0.0);
        film.map(|(index, _)| height(index)).fold(-1.0, f32::max)
    };
    let highest = times.iter().map(|image| reach(image)).fold(-1.0, f32::max);
    assert!((0.05..0.15).contains(&highest), "{highest}");
    let at = |index: usize| times.iter().map(move |image| image[index]);
    let sand: Vec<_> = (0..(SIZE * SIZE) as usize)
        .filter(|index| (0.01..0.04).contains(&height(*index)))
        .collect();
    let comes_and_goes = sand.iter().filter(|index| {
        at(**index).any(|wet| wet[0] > 0.3) && at(**index).any(|wet| wet[0] == 0.0 && wet[3] < 1.0)
    });
    let comes_and_goes = comes_and_goes.count();
    assert!(
        comes_and_goes * 10 > sand.len() * 9,
        "{comes_and_goes} of {}",
        sand.len()
    );
    assert!(times.iter().flatten().any(|wet| wet[1] > 0.5), "no foam");
    for (index, wet) in times.iter().flat_map(|image| image.iter().enumerate()) {
        let height = height(index);
        assert!(
            wet[2] > 0.0 || wet == &[0.0; 4],
            "{wet:?} {height} m up is not damp"
        );
        assert!(height < 0.25 || wet[2] == 0.0, "{wet:?} {height} m up");
        assert!(
            !(0.0..0.05).contains(&height) || wet[2] > 0.9,
            "{wet:?} at {height}"
        );
    }
    let moved = wet([-48, -72], 20.0, 0.6);
    for (index, (was, is)) in times[0].iter().zip(&moved).enumerate() {
        let near = was.iter().zip(is).all(|(was, is)| (was - is).abs() < 0.05);
        assert!(near, "{was:?} {is:?} {} m up, pixel {index}", height(index));
    }
    // A lake's waves run up no more than a hand's breadth: the film they leave
    // is thin, while the sea's covers the sand.
    let film = |images: &[Vec<[f32; 4]>]| {
        let wet = images.iter().flatten();
        wet.map(|wet| wet[0]).fold(0.0, f32::max)
    };
    let lake: Vec<_> = (0..12)
        .map(|step| wet([-64, -64], 20.0 + 0.4 * step as f32, 0.04))
        .collect();
    assert!(film(&times) > 0.99, "{}", film(&times));
    assert!((0.05..0.26).contains(&film(&lake)), "{}", film(&lake));
    let calm = wet([-64, -64], 20.0, 0.0);
    assert!(calm.iter().all(|wet| wet == &[0.0; 4]));
}

#[test]
fn the_wet_shore_pass_builds() {
    let Some(gpu) = gpu() else { return };
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _pass = crate::WetShorePass::new(&gpu.device);
    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "{error:?}");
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

/// The waves of an authored shore are low, and its sprites are mostly empty:
/// its spray still has to hide enough of what is behind it to be seen.
#[test]
fn an_authored_shores_spray_can_be_seen() {
    let Some(gpu) = gpu() else { return };
    let mut row = lake([-1.0e4, 1.0e4], [-1.0e4, 1.0e4], 0.0, 0.5);
    row.wave_params[0] = 0.55;
    // The land begins 60 m ahead, and the water gets a metre deeper every 20 m
    // from there.
    let shore = WaterShoreMap::from_terrain([0.0, -60.0], [256.0, 256.0], 0.0, |_, z| {
        Some(-(z + 60.0) / 20.0)
    })
    .expect("a flat beach");
    let (mut hidden, mut most) = (0.0, 0.0f32);
    for step in 0..8 {
        let told = Told {
            shore: Some((&shore, 20.0 + 0.55 * step as f32)),
            ..Told::default()
        };
        let image = render_told(&gpu, &[row], &[], told, 0.0, Draw::SprayCover).0;
        for [covers, ..] in image {
            most = most.max(covers);
            if covers > 0.1 {
                hidden += covers;
            }
        }
    }
    println!("pixels' worth hidden: {hidden}, the most of one: {most}");
    assert!(hidden > 100.0 && most > 0.3, "{hidden} {most}");
}

/// A flat quad of the scene from four corners.
fn quad(corners: [Vec3; 4]) -> [[f32; 3]; 6] {
    let [a, b, c, d] = corners.map(|corner| corner.to_array());
    [a, b, c, a, c, d]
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
    let rows = [lake([-30.0, 30.0], [-60.0, -5.0], 0.0, 0.5)];
    let (image, _) = render(&gpu, &rows, &[], 0.0, Draw::Over(&scene));
    let at = |point: Vec3| image[pixel(point)][0] != 0.0;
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
