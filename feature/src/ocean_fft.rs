//! GPU Tessendorf ocean simulation ported from Ultra-Water's `OceanSim.js`.
//!
//! Four 256² cascades share one 256×1024 atlas during the packed Stockham IFFT.
//! The finished displacement and slope-moment fields live in repeat sampled
//! texture arrays with a complete manually generated mip chain. Keeping this
//! stage independent from volume geometry is intentional: Ultra-Water models
//! one continuous ocean; Helio's authored volume bounds are consumed later by
//! the surface renderer and must not distort the spectrum or its world scale.

use helio_water_api::spectrum::{spectrum_uniform, LOOP_SECONDS};
pub use helio_water_api::spectrum::{OceanSpectrum, WaveTrain, CASCADE_COUNT, CASCADE_LENGTHS};
use wgpu::util::DeviceExt;

pub const FFT_SIZE: u32 = 256;
const LOG_N: u32 = 8;
const ATLAS_HEIGHT: u32 = FFT_SIZE * CASCADE_COUNT as u32;
const MIP_LEVELS: u32 = LOG_N + 1;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct EvolveUniform {
    lengths: [f32; 4],
    time: f32,
    _pad: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FftUniform {
    sub: u32,
    vertical: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AssembleUniform {
    lambda: f32,
    dt: f32,
    foam_recovery: f32,
    previous_valid: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MipUniform {
    /// The source mip's width and height. The destination is half this size.
    source_size: [u32; 2],
    _pad: [u32; 2],
}

struct FftAtlases {
    _texture0: wgpu::Texture,
    _texture1: wgpu::Texture,
    view0: wgpu::TextureView,
    view1: wgpu::TextureView,
}

struct OceanOutputs {
    _displacement: wgpu::Texture,
    _slopes: wgpu::Texture,
    pub(crate) displacement_array: wgpu::TextureView,
    pub(crate) slopes_array: wgpu::TextureView,
    displacement_layers: Vec<Vec<wgpu::TextureView>>,
    slope_layers: Vec<Vec<wgpu::TextureView>>,
}

struct FoamHistory {
    _texture: wgpu::Texture,
    pub(crate) array: wgpu::TextureView,
    layers: Vec<wgpu::TextureView>,
}

/// Stateful GPU implementation of Ultra-Water's Fourier ocean.
pub struct OceanFft {
    spectrum: OceanSpectrum,
    spectrum_uniform: wgpu::Buffer,
    evolve_uniform: wgpu::Buffer,
    evolve_bg: wgpu::BindGroup,
    evolve_pipeline: helio_core::shader::DeferredRender,
    init_pipeline: helio_core::shader::DeferredRender,
    init_bg: wgpu::BindGroup,
    fft_uniforms: Vec<wgpu::Buffer>,
    fft_bgs: [Vec<wgpu::BindGroup>; 2],
    fft_pipeline: helio_core::shader::DeferredRender,
    assemble_uniforms: [wgpu::Buffer; CASCADE_COUNT],
    assemble_bgs: Vec<[[wgpu::BindGroup; 2]; 2]>,
    assemble_pipeline: helio_core::shader::DeferredRender,
    mip_bgs: Vec<Vec<wgpu::BindGroup>>,
    mip_pipeline: helio_core::shader::DeferredRender,
    _h0: wgpu::Texture,
    h0_view: wgpu::TextureView,
    ping: FftAtlases,
    pong: FftAtlases,
    outputs: OceanOutputs,
    foam_history: [FoamHistory; 2],
    foam_parity: usize,
    initialized: bool,
    time: f32,
    outputs_valid: bool,
    spectrum_dirty: bool,
    prepared_dt: f32,
    /// Phase the frames since the last update that were not run advanced: the
    /// foam history recovers over all of it at the next one.
    skipped_dt: f32,
    /// What the host's clock said last, and for how long it has ([`Self::follow`]).
    host: Option<f64>,
    host_stands: f32,
    /// Whether this frame updates the fields ([`Self::prepare`]).
    run_this_frame: bool,
}

/// The phase before a frame of `step` seconds that goes on by `own_step`, so that it
/// comes nearer to the host's clock, which has `stood` still for so long.
fn followed((time, own_step): (f32, f32), seconds: f64, (step, stood): (f32, f32)) -> f32 {
    /// How far off it is another time, s, and over how long it comes near.
    const ANOTHER: f32 = 0.5;
    const COMES_NEAR: f32 = 0.5;
    /// A clock that stands for longer than this is that of a game that is paused, s.
    const PAUSED: f32 = 0.25;
    let there = seconds.rem_euclid(f64::from(LOOP_SECONDS)) as f32;
    // The waves of a paused game do not go on by themselves.
    let time = if stood > PAUSED {
        time - own_step
    } else {
        time
    };
    let half = 0.5 * LOOP_SECONDS;
    let off = (there - time - own_step + half).rem_euclid(LOOP_SECONDS) - half;
    let goes = if off.abs() > ANOTHER {
        1.0
    } else {
        1.0 - (-step / COMES_NEAR).exp()
    };
    (time + off * goes).rem_euclid(LOOP_SECONDS)
}

impl OceanFft {
    pub fn new(device: &wgpu::Device) -> Self {
        let h0 = make_atlas(device, "Ultra Water H0", wgpu::TextureFormat::Rgba32Float);
        let h0_view = h0.create_view(&wgpu::TextureViewDescriptor::default());
        let ping = make_fft_atlases(device, "Ultra Water FFT Ping");
        let pong = make_fft_atlases(device, "Ultra Water FFT Pong");
        let outputs = make_ocean_outputs(device);
        let foam_history = [
            make_foam_history(device, "Ultra Water Foam History A"),
            make_foam_history(device, "Ultra Water Foam History B"),
        ];

        let spectrum = OceanSpectrum::default().sanitized();
        let spectrum_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Ultra Water Spectrum Uniform"),
            contents: bytemuck::bytes_of(&spectrum_uniform(spectrum)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let evolve_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Ultra Water Evolve Uniform"),
            contents: bytemuck::bytes_of(&EvolveUniform {
                lengths: CASCADE_LENGTHS,
                time: 0.0,
                _pad: [0.0; 3],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let fullscreen = helio_core::shader::module(
            device,
            "Ultra Water FFT Fullscreen VS",
            helio_core::include_wgsl!("../shaders/fullscreen.vert.wgsl"),
        );
        let init_shader = helio_core::shader::module_with(
            device,
            "Ultra Water Spectrum Init FS",
            helio_core::include_wgsl!("../shaders/ocean_init.wgsl"),
            &[helio_frame_api::sampling::HASH_SNIPPET],
        );
        let evolve_shader = helio_core::shader::module(
            device,
            "Ultra Water Spectrum Evolution FS",
            helio_core::include_wgsl!("../shaders/ocean_evolve.wgsl"),
        );
        let fft_shader = helio_core::shader::module(
            device,
            "Ultra Water Stockham FFT FS",
            helio_core::include_wgsl!("../shaders/ocean_fft.wgsl"),
        );
        let assemble_shader = helio_core::shader::module(
            device,
            "Ultra Water Field Assembly FS",
            helio_core::include_wgsl!("../shaders/ocean_assemble.wgsl"),
        );
        let mip_shader = helio_core::shader::module(
            device,
            "Ultra Water Field Mip FS",
            helio_core::include_wgsl!("../shaders/ocean_mip.wgsl"),
        );

        let texture_entry = |binding, dimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: dimension,
                multisampled: false,
            },
            count: None,
        };
        let uniform_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let init_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Ultra Water Init BGL"),
            entries: &[uniform_entry(0)],
        });
        let evolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Ultra Water Evolve BGL"),
            entries: &[
                texture_entry(0, wgpu::TextureViewDimension::D2),
                uniform_entry(1),
            ],
        });
        let fft_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Ultra Water FFT BGL"),
            entries: &[
                texture_entry(0, wgpu::TextureViewDimension::D2),
                texture_entry(1, wgpu::TextureViewDimension::D2),
                uniform_entry(2),
            ],
        });
        let assemble_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Ultra Water Assemble BGL"),
            entries: &[
                texture_entry(0, wgpu::TextureViewDimension::D2),
                texture_entry(1, wgpu::TextureViewDimension::D2),
                texture_entry(2, wgpu::TextureViewDimension::D2Array),
                uniform_entry(3),
            ],
        });
        let mip_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Ultra Water Mip BGL"),
            entries: &[
                texture_entry(0, wgpu::TextureViewDimension::D2),
                texture_entry(1, wgpu::TextureViewDimension::D2),
                uniform_entry(2),
            ],
        });

        let make_pipeline = |label: &'static str,
                             bgl: &wgpu::BindGroupLayout,
                             shader: &wgpu::ShaderModule,
                             target_count: usize| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            let targets = (0..target_count)
                .map(|_| {
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })
                })
                .collect::<Vec<_>>();
            helio_core::shader::create_render_pipeline_deferred(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &fullscreen,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &targets,
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };

        let init_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Ultra Water Init PL"),
            bind_group_layouts: &[Some(&init_bgl)],
            immediate_size: 0,
        });
        let init_pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Ultra Water Spectrum Init"),
                layout: Some(&init_layout),
                vertex: wgpu::VertexState {
                    module: &fullscreen,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &init_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba32Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let init_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Ultra Water Init BG"),
            layout: &init_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: spectrum_uniform.as_entire_binding(),
            }],
        });
        let evolve_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Ultra Water Evolve BG"),
            layout: &evolve_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&h0_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: evolve_uniform.as_entire_binding(),
                },
            ],
        });

        let fft_uniforms = (0..2)
            .flat_map(|vertical| (1..=LOG_N).map(move |stage| (vertical, 1 << stage)))
            .map(|(vertical, sub)| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Ultra Water FFT Stage Uniform"),
                    contents: bytemuck::bytes_of(&FftUniform {
                        sub,
                        vertical,
                        _pad: [0; 2],
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            })
            .collect::<Vec<_>>();
        let fft_bg = |src: &FftAtlases, uniform: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Ultra Water FFT Stage BG"),
                layout: &fft_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src.view0),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&src.view1),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: uniform.as_entire_binding(),
                    },
                ],
            })
        };
        let fft_bgs = [
            fft_uniforms
                .iter()
                .map(|uniform| fft_bg(&ping, uniform))
                .collect(),
            fft_uniforms
                .iter()
                .map(|uniform| fft_bg(&pong, uniform))
                .collect(),
        ];

        let assemble_uniforms = std::array::from_fn(|_| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Ultra Water Assemble Uniform"),
                contents: bytemuck::bytes_of(&AssembleUniform {
                    lambda: spectrum.choppiness,
                    dt: 0.0,
                    foam_recovery: spectrum.foam_recovery,
                    previous_valid: 0.0,
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let mip_uniforms = (1..MIP_LEVELS)
            .map(|mip| {
                let size = (FFT_SIZE >> (mip - 1)).max(1);
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Ultra Water Mip Uniform"),
                    contents: bytemuck::bytes_of(&MipUniform {
                        source_size: [size, size],
                        _pad: [0; 2],
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            })
            .collect::<Vec<_>>();

        let assemble_bg = |cascade: usize, previous_foam: &FoamHistory, src: &FftAtlases| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Ultra Water Assemble BG"),
                layout: &assemble_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src.view0),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&src.view1),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&previous_foam.array),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: assemble_uniforms[cascade].as_entire_binding(),
                    },
                ],
            })
        };
        let assemble_bgs = (0..CASCADE_COUNT)
            .map(|cascade| {
                [
                    [
                        assemble_bg(cascade, &foam_history[0], &ping),
                        assemble_bg(cascade, &foam_history[0], &pong),
                    ],
                    [
                        assemble_bg(cascade, &foam_history[1], &ping),
                        assemble_bg(cascade, &foam_history[1], &pong),
                    ],
                ]
            })
            .collect::<Vec<_>>();
        let mip_bgs = (0..CASCADE_COUNT)
            .map(|cascade| {
                (1..MIP_LEVELS as usize)
                    .map(|mip| {
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("Ultra Water Mip BG"),
                            layout: &mip_bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: wgpu::BindingResource::TextureView(
                                        &outputs.displacement_layers[cascade][mip - 1],
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::TextureView(
                                        &outputs.slope_layers[cascade][mip - 1],
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: mip_uniforms[mip - 1].as_entire_binding(),
                                },
                            ],
                        })
                    })
                    .collect()
            })
            .collect();

        let evolve_pipeline =
            make_pipeline("Ultra Water Evolve PL", &evolve_bgl, &evolve_shader, 2);
        let fft_pipeline = make_pipeline("Ultra Water FFT PL", &fft_bgl, &fft_shader, 2);
        let assemble_pipeline = make_pipeline(
            "Ultra Water Assemble PL",
            &assemble_bgl,
            &assemble_shader,
            3,
        );
        let mip_pipeline = make_pipeline("Ultra Water Mip PL", &mip_bgl, &mip_shader, 2);
        Self {
            spectrum,
            spectrum_uniform,
            evolve_uniform,
            evolve_bg,
            evolve_pipeline,
            init_pipeline,
            init_bg,
            fft_uniforms,
            fft_bgs,
            fft_pipeline,
            assemble_uniforms,
            assemble_bgs,
            assemble_pipeline,
            mip_bgs,
            mip_pipeline,
            _h0: h0,
            h0_view,
            ping,
            pong,
            outputs,
            foam_history,
            foam_parity: 0,
            initialized: false,
            time: 0.0,
            outputs_valid: false,
            spectrum_dirty: true,
            prepared_dt: 0.0,
            skipped_dt: 0.0,
            host: None,
            host_stands: 0.0,
            run_this_frame: true,
        }
    }

    /// Update the authored spectrum. A change rebuilds H0 once on the next
    /// execute; the fixed random seed makes a rebuild reproducible.
    pub fn set_spectrum(&mut self, spectrum: OceanSpectrum) {
        self.spectrum = spectrum.sanitized();
        self.initialized = false;
        self.spectrum_dirty = true;
    }

    pub fn spectrum(&self) -> OceanSpectrum {
        self.spectrum
    }

    /// Current phase, wrapped to the reference's 300 second loop.
    pub fn time(&self) -> f32 {
        self.time
    }

    /// The four finished, mipmapped fields used by the surface renderer.
    /// Displacement channels are `(lambda*Dx, Dy, lambda*Dz, Jacobian)`;
    /// slope channels are `(sx, sz, sx², sz²)`.
    pub fn displacement_view(&self) -> &wgpu::TextureView {
        &self.outputs.displacement_array
    }

    pub fn slopes_view(&self) -> &wgpu::TextureView {
        &self.outputs.slopes_array
    }

    /// Goes by the host's clock, on which it is `seconds` now: a little off it, the
    /// phase comes nearer over the next `time_delta`, so that no wave jumps. (The
    /// host's clock goes on once a tick, and this one every frame.)
    pub fn follow(&mut self, seconds: f64, time_delta: f32) {
        if !seconds.is_finite() {
            return;
        }
        let step = time_delta.max(0.0);
        self.host_stands = if self.host == Some(seconds) {
            self.host_stands + step
        } else {
            0.0
        };
        self.host = Some(seconds);
        let own_step = step * self.spectrum.time_scale.max(0.0);
        self.time = followed((self.time, own_step), seconds, (step, self.host_stands));
    }

    /// Advance the loop-stable phase and upload the small frame controls before
    /// the graph records this pass's render work.
    ///
    /// `run` false: nothing reads the fields this frame (`crate::reach`). The
    /// phase still advances, so the fields are the same function of time when
    /// they are next updated (every cascade is evaluated at the absolute
    /// phase); the recovery of the foam history, which is the one state they
    /// carry, is given the phase of every frame that was skipped.
    pub fn prepare(&mut self, queue: &wgpu::Queue, time_delta: f32, run: bool) {
        let step = time_delta.max(0.0) * self.spectrum.time_scale.max(0.0);
        self.time = (self.time + step) % LOOP_SECONDS;
        self.run_this_frame = run;
        if !run {
            self.skipped_dt += step;
            return;
        }
        self.prepared_dt = step + std::mem::take(&mut self.skipped_dt);
        if self.spectrum_dirty {
            queue.write_buffer(
                &self.spectrum_uniform,
                0,
                bytemuck::bytes_of(&spectrum_uniform(self.spectrum)),
            );
            self.spectrum_dirty = false;
        }
        queue.write_buffer(
            &self.evolve_uniform,
            0,
            bytemuck::bytes_of(&EvolveUniform {
                lengths: CASCADE_LENGTHS,
                time: self.time,
                _pad: [0.0; 3],
            }),
        );
        for buffer in &self.assemble_uniforms {
            queue.write_buffer(
                buffer,
                0,
                bytemuck::bytes_of(&AssembleUniform {
                    lambda: self.spectrum.choppiness,
                    dt: self.prepared_dt,
                    foam_recovery: self.spectrum.foam_recovery,
                    previous_valid: if self.outputs_valid { 1.0 } else { 0.0 },
                }),
            );
        }
    }

    /// Whether the fields must be written before they are read, however
    /// recently they were updated: never written, or the spectrum changed.
    pub fn needs_update(&self) -> bool {
        !self.outputs_valid || self.spectrum_dirty
    }

    /// Whether [`Self::execute`] updates the fields this frame.
    pub fn runs_this_frame(&self) -> bool {
        self.run_this_frame
    }

    /// Encode one complete spectrum/evolution/IFFT/assembly/mip update (none
    /// on a frame [`Self::prepare`] was told not to run).
    pub fn execute(&mut self, encoder: &mut helio_core::CommandRecorder<'_>) {
        if !self.run_this_frame {
            return;
        }
        if !self.initialized {
            let attachments = [Some(color_attachment(&self.h0_view))];
            let mut pass =
                encoder.begin_render_pass(&render_desc("Ultra Water Spectrum Init", &attachments));
            pass.set_pipeline(&self.init_pipeline);
            pass.set_bind_group(0, &self.init_bg, &[]);
            pass.draw(0..6, 0..1);
            self.initialized = true;
        }

        {
            let attachments = [
                Some(color_attachment(&self.ping.view0)),
                Some(color_attachment(&self.ping.view1)),
            ];
            let mut pass =
                encoder.begin_render_pass(&render_desc("Ultra Water Evolve", &attachments));
            pass.set_pipeline(&self.evolve_pipeline);
            pass.set_bind_group(0, &self.evolve_bg, &[]);
            pass.draw(0..6, 0..1);
        }

        let mut src_is_ping = true;
        for (stage_index, _) in self.fft_uniforms.iter().enumerate() {
            let dst = if src_is_ping { &self.pong } else { &self.ping };
            let attachments = [
                Some(color_attachment(&dst.view0)),
                Some(color_attachment(&dst.view1)),
            ];
            let mut pass =
                encoder.begin_render_pass(&render_desc("Ultra Water Stockham Stage", &attachments));
            pass.set_pipeline(&self.fft_pipeline);
            pass.set_bind_group(
                0,
                &self.fft_bgs[if src_is_ping { 0 } else { 1 }][stage_index],
                &[],
            );
            pass.draw(0..6, 0..1);
            src_is_ping = !src_is_ping;
        }

        // Assemble each cascade from the atlas. The previous Jacobian channel
        // supplies the dt-based foam recovery term, matching Ultra-Water.
        for cascade in 0..CASCADE_COUNT {
            let next_foam = self.foam_parity ^ 1;
            let attachments = [
                Some(color_attachment(
                    &self.outputs.displacement_layers[cascade][0],
                )),
                Some(color_attachment(&self.outputs.slope_layers[cascade][0])),
                Some(color_attachment(
                    &self.foam_history[next_foam].layers[cascade],
                )),
            ];
            let mut pass =
                encoder.begin_render_pass(&render_desc("Ultra Water Assemble", &attachments));
            pass.set_pipeline(&self.assemble_pipeline);
            pass.set_bind_group(
                0,
                &self.assemble_bgs[cascade][self.foam_parity][if src_is_ping { 0 } else { 1 }],
                &[],
            );
            // The cascade selector is taken from instance_index.
            pass.draw(0..6, cascade as u32..cascade as u32 + 1);
            drop(pass);
        }
        self.foam_parity ^= 1;
        self.outputs_valid = true;

        self.generate_mips(encoder);
    }

    fn generate_mips(&self, encoder: &mut helio_core::CommandRecorder<'_>) {
        for cascade in 0..CASCADE_COUNT {
            for mip in 1..MIP_LEVELS as usize {
                let attachments = [
                    Some(color_attachment(
                        &self.outputs.displacement_layers[cascade][mip],
                    )),
                    Some(color_attachment(&self.outputs.slope_layers[cascade][mip])),
                ];
                let mut pass =
                    encoder.begin_render_pass(&render_desc("Ultra Water Mip", &attachments));
                pass.set_pipeline(&self.mip_pipeline);
                pass.set_bind_group(0, &self.mip_bgs[cascade][mip - 1], &[]);
                pass.draw(0..6, 0..1);
            }
        }
    }
}

fn make_atlas(device: &wgpu::Device, label: &str, format: wgpu::TextureFormat) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: FFT_SIZE,
            height: ATLAS_HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn make_fft_atlases(device: &wgpu::Device, label: &str) -> FftAtlases {
    let make = |suffix| {
        let texture = make_atlas(
            device,
            &format!("{label} {suffix}"),
            wgpu::TextureFormat::Rgba16Float,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    };
    let (texture0, view0) = make("A");
    let (texture1, view1) = make("B");
    FftAtlases {
        _texture0: texture0,
        _texture1: texture1,
        view0,
        view1,
    }
}

fn make_ocean_outputs(device: &wgpu::Device) -> OceanOutputs {
    let make = |label| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: FFT_SIZE,
                height: FFT_SIZE,
                depth_or_array_layers: CASCADE_COUNT as u32,
            },
            mip_level_count: MIP_LEVELS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let displacement = make("Ultra Water Displacement");
    let slopes = make("Ultra Water Slope Moments");
    let array_view = |texture: &wgpu::Texture, label| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(CASCADE_COUNT as u32),
            mip_level_count: Some(MIP_LEVELS),
            ..Default::default()
        })
    };
    let layers = |texture: &wgpu::Texture| {
        (0..CASCADE_COUNT)
            .map(|layer| {
                (0..MIP_LEVELS)
                    .map(|mip| {
                        texture.create_view(&wgpu::TextureViewDescriptor {
                            dimension: Some(wgpu::TextureViewDimension::D2),
                            base_mip_level: mip,
                            mip_level_count: Some(1),
                            base_array_layer: layer as u32,
                            array_layer_count: Some(1),
                            ..Default::default()
                        })
                    })
                    .collect()
            })
            .collect()
    };
    let displacement_layers = layers(&displacement);
    let slope_layers = layers(&slopes);
    OceanOutputs {
        displacement_array: array_view(&displacement, "Ultra Water Displacement Array"),
        slopes_array: array_view(&slopes, "Ultra Water Slopes Array"),
        displacement_layers,
        slope_layers,
        _displacement: displacement,
        _slopes: slopes,
    }
}

fn make_foam_history(device: &wgpu::Device, label: &str) -> FoamHistory {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: FFT_SIZE,
            height: FFT_SIZE,
            depth_or_array_layers: CASCADE_COUNT as u32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let array = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("Ultra Water Foam History Array"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        array_layer_count: Some(CASCADE_COUNT as u32),
        ..Default::default()
    });
    let layers = (0..CASCADE_COUNT)
        .map(|layer| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("Ultra Water Foam History Layer"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        })
        .collect();
    FoamHistory {
        _texture: texture,
        array,
        layers,
    }
}

fn color_attachment(view: &wgpu::TextureView) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment {
        view,
        resolve_target: None,
        depth_slice: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            store: wgpu::StoreOp::Store,
        },
    }
}

fn render_desc<'a>(
    label: &'a str,
    color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>],
) -> wgpu::RenderPassDescriptor<'a> {
    wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments,
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    }
}

/// The ocean's GPU state, held only while the scene has water.
///
/// [`OceanFft`] is about 27 MiB of textures (the spectrum, two FFT atlas
/// pairs, the displacement and slope outputs with mips, the foam history), so a
/// scene with no water must not pay for it. The pass allocates it when it first
/// joins the frame ([`Self::ensure`]) and drops it on leaving
/// ([`Self::release`]); the authored spectrum is kept meanwhile and applied to
/// the next one. Dereferencing while released is a bug: only a member pass
/// uses it.
pub struct LazyOcean {
    spectrum: OceanSpectrum,
    fft: Option<OceanFft>,
}

impl Default for LazyOcean {
    fn default() -> Self {
        Self {
            spectrum: OceanSpectrum::default().sanitized(),
            fft: None,
        }
    }
}

impl LazyOcean {
    /// Allocate the ocean if it is not (with the kept spectrum).
    pub fn ensure(&mut self, device: &wgpu::Device) {
        if self.fft.is_none() {
            let mut fft = OceanFft::new(device);
            fft.set_spectrum(self.spectrum);
            self.fft = Some(fft);
        }
    }

    /// Free its textures; the spectrum stays.
    pub fn release(&mut self) {
        self.fft = None;
    }

    pub fn is_allocated(&self) -> bool {
        self.fft.is_some()
    }

    pub fn set_spectrum(&mut self, spectrum: OceanSpectrum) {
        self.spectrum = spectrum.sanitized();
        if let Some(fft) = self.fft.as_mut() {
            fft.set_spectrum(spectrum);
        }
    }

    /// The waves are these from now on, or those of the authored spectrum's
    /// winds. Waves that changed by less than shows are the same: a sea that
    /// grows is made again some times a second, not every frame.
    pub fn set_trains(&mut self, trains: Option<[WaveTrain; 2]>) {
        let same = match (&self.spectrum.trains, &trains) {
            (Some(was), Some(is)) => was.iter().zip(is).all(|(was, is)| was.looks_like(is)),
            (was, is) => was.is_none() && is.is_none(),
        };
        if !same {
            self.set_spectrum(OceanSpectrum {
                trains,
                ..self.spectrum
            });
        }
    }

    pub fn spectrum(&self) -> OceanSpectrum {
        self.spectrum
    }
}

impl std::ops::Deref for LazyOcean {
    type Target = OceanFft;

    fn deref(&self) -> &OceanFft {
        self.fft
            .as_ref()
            .expect("the ocean is allocated while the water pass is a member of the frame")
    }
}

impl std::ops::DerefMut for LazyOcean {
    fn deref_mut(&mut self) -> &mut OceanFft {
        self.fft
            .as_mut()
            .expect("the ocean is allocated while the water pass is a member of the frame")
    }
}

#[cfg(test)]
mod lazy_tests {
    use super::*;

    #[test]
    fn a_released_ocean_keeps_its_authored_spectrum_without_gpu_state() {
        let mut ocean = LazyOcean::default();
        assert!(
            !ocean.is_allocated(),
            "nothing is allocated before water joins"
        );
        let mut spectrum = OceanSpectrum::default();
        spectrum.wind_speed = 17.5;
        ocean.set_spectrum(spectrum);
        assert_eq!(ocean.spectrum().wind_speed, spectrum.sanitized().wind_speed);
        ocean.release();
        assert!(!ocean.is_allocated());
        assert_eq!(ocean.spectrum().wind_speed, spectrum.sanitized().wind_speed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A second of frames, each `step` long, of a game whose clock is `clock` after so
    /// many seconds: how far off the phase is at the end, and the most that it went
    /// in a frame.
    fn off_after(mut time: f32, step: f32, clock: impl Fn(f32) -> f64) -> (f32, f32) {
        let (mut stood, mut said, mut most) = (0.0, clock(0.0), 0.0f32);
        let mut now = 0.0;
        while now < 4.0 {
            now += step;
            let seconds = clock(now);
            stood = if seconds == said { stood + step } else { 0.0 };
            said = seconds;
            let next = (followed((time, step), seconds, (step, stood)) + step) % LOOP_SECONDS;
            most = most.max((next - time).abs());
            time = next;
        }
        (time - said as f32, most)
    }

    #[test]
    fn it_goes_by_the_hosts_clock_without_a_jump() {
        // Ticks of 1/60 s under frames of 1/144 s, from a third of a second off.
        let ticks = |now: f32| 20.0 + f64::from((now * 60.0).floor() / 60.0);
        let (off, most) = off_after(20.3, 1.0 / 144.0, ticks);
        assert!(off.abs() < 0.02, "{off}");
        assert!(most < 0.02, "{most} s in a frame");
        // A game that is paused has the waves of that moment.
        let (off, most) = off_after(20.0, 1.0 / 60.0, |_| 20.0);
        assert!(off.abs() < 0.001 && most < 0.02, "{off}, {most}");
        // Another time is taken at once.
        let step = 0.01;
        let next = followed((3.0, step), 250.0, (step, 0.0)) + step;
        assert!((next - 250.0).abs() < 1e-3, "{next}");
    }
}
