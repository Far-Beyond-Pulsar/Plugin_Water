//! What the wind does to the water that the surface shader draws: the share of
//! it that is white, and the gusts on it, by the shader's own functions over the
//! real waves.

use helio_core::CommandRecorder;
use wgpu::util::DeviceExt;

use crate::ocean_fft::{OceanFft, OceanSpectrum, WaveTrain};
use crate::places::WAVES_AT;
use crate::PLACES_BYTES;

const SIZE: u32 = 512;
/// Words of a `FrameWind`.
const WIND_WORDS: usize = helio_frame_api::wind::FRAME_BYTES as usize / 4;

/// A pixel is `told.x` metres wide on the water, and the wind `told.y` m/s or,
/// where that is 0, the frame's. Where `told.z` is not 0, it asks for the contact
/// foam of a thin film instead: over ground from half a metre above the water at
/// rest to so many metres under it, from left to right.
const PROBE: &str = r#"
@group(1) @binding(0) var<uniform> told: vec4f;
@vertex
fn vs_probe(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, 1.0 - f32(i & 2u) * 2.0, 0.0, 1.0);
}
fn vol_of_nothing() -> WaterVolume {
    var vol: WaterVolume;
    return vol;
}
@fragment
fn fs_probe(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let xz = at.xy * told.x;
    if told.z > 0.0 {
        water_calm = told.w;
        var sea: WaterSea;
        sea.depth = mix(-0.5, told.z, at.x / 512.0);
        sea.damp = vec4f(1.0);
        return vec4f(water_foam(0.02, 0.01, xz, sea, vol_of_nothing()));
    }
    var vol: WaterVolume;
    vol.wind_params = vec4f(0.0, 0.0, told.y, f32(told.y > 0.0));
    water_blow(vol, vec3f(xz.x, 0.0, xz.y), told.x);
    let breaks = water_breaking(xz, vec4f(1.0));
    return vec4f(breaks, water_wind.here, water_ripple);
}
"#;

struct Probe {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    ocean: OceanFft,
    leans: f32,
}

impl Probe {
    /// The waves that a wind of `speed` raises on the open sea.
    fn new(speed: f32) -> Self {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("GPU adapter required");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: adapter.features() & wgpu::Features::FLOAT32_FILTERABLE,
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .expect("GPU device");
        let (surface, snippets) =
            crate::sun_reach::SunReach::maps(&device).surface_shader(&device, false);
        let source = format!("{surface}\n{PROBE}");
        let shader =
            helio_core::shader::module_with(&device, "Wind on water probe", &source, &snippets);
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_probe"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_probe"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba32Float.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let mut ocean = OceanFft::new(&device);
        let spectrum = OceanSpectrum {
            trains: Some([
                WaveTrain {
                    height: 0.0246 * speed * speed,
                    period: 0.73 * speed,
                    toward_degrees: 20.0,
                },
                WaveTrain {
                    height: 0.0,
                    period: 1.0,
                    toward_degrees: 0.0,
                },
            ]),
            ..Default::default()
        };
        ocean.set_spectrum(spectrum);
        for _ in 0..4 {
            ocean.prepare(&queue, 0.1, true);
            let mut encoder = device.create_command_encoder(&Default::default());
            ocean.execute(&mut CommandRecorder::from_encoder(&mut encoder));
            queue.submit([encoder.finish()]);
        }
        Self {
            device,
            queue,
            pipeline,
            ocean,
            leans: spectrum.choppiness,
        }
    }

    /// The probe's pixels, each `wide` metres, in a wind of `own` m/s or the
    /// frame's `wind`.
    fn look(&self, wide: f32, own: f32, wind: [u32; WIND_WORDS]) -> Vec<[f32; 4]> {
        self.ask([wide, own, 0.0, 0.0], wind)
    }

    fn ask(&self, told: [f32; 4], wind: [u32; WIND_WORDS]) -> Vec<[f32; 4]> {
        let device = &self.device;
        let uniform = |contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let mut places = vec![0u8; PLACES_BYTES as usize];
        // (The waves run up two metres.)
        let waves = [self.leans, 2.0];
        places[WAVES_AT..WAVES_AT + 8].copy_from_slice(bytemuck::cast_slice(&waves));
        let places = uniform(&places);
        let wind = uniform(bytemuck::cast_slice(&wind));
        let told = uniform(bytemuck::cast_slice(&told));
        let no_shore = uniform(&[0; 256]);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let view = wgpu::BindingResource::TextureView;
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = |index, entries: &[wgpu::BindGroupEntry<'_>]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.pipeline.get_bind_group_layout(index),
                entries,
            })
        };
        let waves = group(
            0,
            &[
                entry(2, view(self.ocean.displacement_view())),
                entry(3, wgpu::BindingResource::Sampler(&sampler)),
                entry(12, view(self.ocean.slopes_view())),
                entry(14, places.as_entire_binding()),
                entry(16, no_shore.as_entire_binding()),
                entry(37, wind.as_entire_binding()),
            ],
        );
        let told = group(1, &[entry(0, told.as_entire_binding())]);
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let back = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(SIZE * SIZE) * 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.create_view(&Default::default()),
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &waves, &[]);
            pass.set_bind_group(1, &told, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &back,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(SIZE * 16),
                    rows_per_image: None,
                },
            },
            target.size(),
        );
        self.queue.submit([encoder.finish()]);
        back.slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.expect("mapped"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the readback");
        let bytes = back.slice(..).get_mapped_range().expect("mapped").to_vec();
        bytemuck::pod_collect_to_vec(&bytes)
    }
}

fn mean(all: &[[f32; 4]], of: usize) -> f32 {
    all.iter().map(|at| at[of]).sum::<f32>() / all.len() as f32
}

/// A sea is as white as such a wind makes it, from as near as from as far as it
/// is seen.
#[test]
fn the_sea_is_as_white_as_the_wind_makes_it() {
    for speed in [9.0f32, 16.0, 25.0] {
        let probe = Probe::new(speed);
        let told = 3.84e-6 * speed.powf(3.41);
        for wide in [1.0, 5.0, 60.0] {
            let all = probe.look(wide, speed, [0; WIND_WORDS]);
            let (white, far) = (mean(&all, 0), mean(&all, 1));
            println!("{speed} m/s, {wide} m a pixel: {white:.4} of {told:.4}, {far:.2} far");
            // (Waves fold deeply a third more often than a normal value would. The
            // share itself is measured to within a factor of some.)
            assert!((0.75..1.5).contains(&(white / told)), "{white}, not {told}");
        }
    }
    // A breeze that makes ripples makes no foam.
    let calm = Probe::new(3.0).look(1.0, 3.0, [0; WIND_WORDS]);
    assert!(mean(&calm, 0) < 1.0e-3, "{}", mean(&calm, 0));
}

/// The gusts are patches of the water where the short waves stand higher and
/// more of it is white, and a pixel wider than they are has their mean.
#[test]
fn gusts_cross_the_water() {
    let probe = Probe::new(12.0);
    let (speed, gusts, size) = (12.0f32, 0.8f32, 40.0f32);
    let mut wind = [0u32; WIND_WORDS];
    wind[0] = speed.to_bits();
    wind[3] = gusts.to_bits();
    for (scale, size) in [(4, size), (16, 4.0 * size)] {
        wind[scale + 3] = size.to_bits();
    }
    let near = probe.look(4.0, 0.0, wind);
    let blows = mean(&near, 2);
    let most = near.iter().map(|at| at[2]).fold(0.0, f32::max);
    println!("{blows} m/s, {most} at most");
    assert!((speed..speed * (1.0 + gusts) * 1.2).contains(&most));
    assert!(most > 1.4 * speed);
    let (gust, between): (Vec<_>, Vec<_>) = near.iter().copied().partition(|at| at[2] > blows);
    assert!(mean(&gust, 3) > 1.05 && mean(&between, 3) < 1.0);
    assert!(mean(&gust, 0) > 1.5 * mean(&between, 0));
    let far = mean(&probe.look(100.0, 0.0, wind), 2);
    assert!((far / blows - 1.0).abs() < 0.04, "{far}, not {blows}");
}

/// Sand that waves ran up has lace on its film of water, not a white sheet. The
/// line round what stands in deeper water is whole, and so is a calm water's edge.
#[test]
fn a_film_on_a_beach_is_not_a_white_sheet() {
    let probe = Probe::new(12.0);
    let foam = |calm: f32| {
        let all = probe.ask([1.0, 0.0, 2.0, calm], [0; WIND_WORDS]);
        move |depth: f32| all[((depth + 0.5) / 2.5 * SIZE as f32) as usize][0]
    };
    let rough = foam(1.0);
    for depth in [-0.3, 0.0, 0.25, 0.45] {
        assert!(
            (0.2..0.4).contains(&rough(depth)),
            "{depth}: {}",
            rough(depth)
        );
    }
    assert!(rough(1.1) > 0.85, "{}", rough(1.1));
    let calm = foam(0.0);
    assert!(calm(0.05) > 0.85, "{}", calm(0.05));
}
