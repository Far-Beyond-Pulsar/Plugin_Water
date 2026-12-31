//! Draws the spray of breakers and impacts (`shaders/spray.wgsl`).
//!
//! Droplets stand before the water and the sky at a distance of their own, so
//! they are drawn with what is transparent, after the frame's media: over the sky
//! they would otherwise be behind all the air up to it. What throws them is
//! [`crate::WaterSimPass`]'s, which hands it on as [`WATER_SPRAY`].

use std::ops::Range;

use helio_core::graph::ports::{
    Access, Buffer, Contract, Io, Opt, Port, PortDecl, Ports, Texture, Value,
};
use helio_core::{PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::lighting::sky::{SKY_FRAME, SKY_VIEW};
use helio_frame_api::{color, gbuffer, media};

/// A frame's spray, and what tells where it goes.
#[derive(Clone, Debug)]
pub(crate) struct WaterSpray {
    /// Those of `emitter_rows` that breakers throw it from.
    pub breakers: Vec<Range<u32>>,
    /// How many of `impact_rows` are live.
    pub impacts: u32,
    pub emitter_rows: wgpu::Buffer,
    /// The surface over the eye by the volume's row (`surface_draws`).
    pub eye_surfaces: wgpu::Buffer,
    pub impact_rows: wgpu::Buffer,
    pub params: wgpu::Buffer,
    pub shore_params: wgpu::Buffer,
    pub shore: wgpu::TextureView,
    pub beds: wgpu::TextureView,
    pub displacement: wgpu::TextureView,
    /// For a frame without a sky.
    pub no_sky_frame: wgpu::Buffer,
    pub no_sky_view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
}

pub(crate) const WATER_SPRAY: Contract<Value<WaterSpray>> =
    Contract::<Value<WaterSpray>>::value("water_spray", "helio.water_spray");

/// Droplets of an impact.
const BY_AN_IMPACT: u32 = 64;

#[derive(Clone, Copy)]
pub(crate) struct WaterSprayPorts {
    spray: Opt<Value<WaterSpray>>,
    volumes: Port<Buffer>,
    places: Port<Buffer>,
    changes: Port<Texture>,
    depth: Port<Texture>,
    surface: Port<Texture>,
    sky_frame: Opt<Buffer>,
    sky_view: Opt<Texture>,
    medium: Opt<Value<media::MediaGrid>>,
    color: Port<Texture>,
    mask: Option<Port<Texture>>,
}

impl WaterSprayPorts {
    /// The ports of a pass that also raises the temporal resolve's mask (`reactive`).
    fn declare_for(io: &mut Io, reactive: bool) -> Self {
        Self {
            spray: io.maybe("spray", WATER_SPRAY),
            volumes: io.scene(crate::WATER_VOLUMES),
            places: io.read("places", crate::places::PLACES),
            changes: io.read("changes", crate::changes::CHANGES),
            depth: io.read("depth", gbuffer::DEPTH),
            surface: io.read("surface_depth", media::SURFACE),
            sky_frame: io.maybe("sky_frame", SKY_FRAME),
            sky_view: io.maybe("sky_view", SKY_VIEW),
            medium: io.maybe("media_grid", media::GRID),
            color: io.draw("color", color::SCENE_COLOR),
            mask: reactive.then(|| {
                io.contribute(
                    "reactive_mask",
                    color::REACTIVE_MASK,
                    Access::ColorAttachment,
                )
            }),
        }
    }
}

impl Ports for WaterSprayPorts {
    fn declare(io: &mut Io) -> Self {
        Self::declare_for(io, true)
    }
}

/// Draws a frame's spray (see the module).
pub struct WaterSprayPass {
    decls: Vec<PortDecl>,
    io: WaterSprayPorts,
    layout: wgpu::BindGroupLayout,
    breakers: helio_core::shader::DeferredRender,
    impacts: helio_core::shader::DeferredRender,
    /// A medium that is nowhere.
    no_medium: (wgpu::TextureView, wgpu::Buffer),
    group: helio_core::CachedBindGroup,
}

/// What the shader takes from others.
pub(crate) const SNIPPETS: [helio_core::shader::ShaderSnippet; 9] = [
    crate::WATER_VOLUME_SNIPPET,
    crate::WATER_PLACE_SNIPPET,
    crate::WATER_CHANGE_SNIPPET,
    crate::WATER_PICK_SNIPPET,
    crate::pipeline::WATER_SURF_SNIPPET,
    crate::pipeline::WATER_SHORE_SNIPPET,
    helio_frame_api::lighting::sky::SKY_SNIPPET,
    crate::pipeline::WATER_SKY_SNIPPET,
    media::SNIPPET,
];

/// Bytes of the medium's parameters that the shader reads.
const MEDIUM_BYTES: u64 = 32;

impl WaterSprayPass {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, reactive: bool) -> Self {
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let vertex = wgpu::ShaderStages::VERTEX;
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let buffer = |ty, size| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        };
        let rows = wgpu::BufferBindingType::Storage { read_only: true };
        let uniform = wgpu::BufferBindingType::Uniform;
        let texture = |sample_type, view_dimension| wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        };
        let loaded = wgpu::TextureSampleType::Float { filterable: false };
        let sampled = wgpu::TextureSampleType::Float { filterable: true };
        let depth = texture(
            wgpu::TextureSampleType::Depth,
            wgpu::TextureViewDimension::D2,
        );
        let layers = wgpu::TextureViewDimension::D2Array;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Water Spray"),
            entries: &[
                entry(0, both, buffer(rows, 0)),
                entry(1, vertex, buffer(rows, 0)),
                entry(2, vertex, buffer(rows, 0)),
                entry(4, vertex, buffer(rows, 0)),
                entry(5, vertex, buffer(rows, 0)),
                entry(6, vertex, texture(sampled, layers)),
                entry(
                    7,
                    vertex,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                entry(8, vertex, buffer(uniform, crate::places::PLACES_BYTES)),
                entry(9, vertex, buffer(uniform, 48)),
                entry(10, fragment, depth),
                entry(11, vertex, texture(sampled, layers)),
                entry(12, fragment, depth),
                entry(13, vertex, texture(sampled, wgpu::TextureViewDimension::D3)),
                entry(14, vertex, buffer(uniform, MEDIUM_BYTES)),
                entry(15, vertex, texture(loaded, layers)),
                entry(16, vertex, buffer(uniform, 32)),
                entry(20, vertex, buffer(uniform, 0)),
                entry(21, vertex, texture(sampled, wgpu::TextureViewDimension::D2)),
                entry(26, vertex, texture(sampled, layers)),
            ],
        });
        let shader = helio_core::shader::module_with(
            device,
            "Water Spray",
            helio_core::include_wgsl!("../shaders/spray.wgsl"),
            &SNIPPETS,
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Water Spray"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        let kept = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        // Coverage gathers: a pixel is as reactive as all its droplets hide.
        let gathers = wgpu::BlendComponent {
            dst_factor: wgpu::BlendFactor::OneMinusSrc,
            ..over
        };
        let targets = [
            Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState {
                    color: over,
                    alpha: kept,
                }),
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::R8Unorm,
                blend: Some(wgpu::BlendState {
                    color: gathers,
                    alpha: gathers,
                }),
                write_mask: wgpu::ColorWrites::RED,
            }),
        ];
        let pipeline = |label, entry_point| {
            helio_core::shader::create_render_pipeline_deferred(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(entry_point),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(if reactive { "fs_reactive" } else { "fs_main" }),
                        compilation_options: Default::default(),
                        targets: &targets[..1 + usize::from(reactive)],
                    }),
                    primitive: Default::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(helio_core::depth::NEARER_EQUAL),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let breakers = pipeline("Water Spray: breakers", "vs_breaker");
        let impacts = pipeline("Water Spray: impacts", "vs_impact");
        let no_medium = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Water Spray: no medium"),
            size: wgpu::Extent3d::default(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let no_parameters = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Water Spray: no medium"),
            size: MEDIUM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let mut io = Io::default();
        let ports = WaterSprayPorts::declare_for(&mut io, reactive);
        Self {
            decls: io.into_ports(),
            io: ports,
            layout,
            breakers,
            impacts,
            no_medium: (no_medium.create_view(&Default::default()), no_parameters),
            group: Default::default(),
        }
    }
}

impl RenderPass for WaterSprayPass {
    fn name(&self) -> &'static str {
        "WaterSpray"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    /// A member while the scene has water, like the simulation.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        scene.holds_rows(crate::WATER_VOLUMES.name())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let volumes = ctx.rows(self.io.volumes).map(|rows| rows.buffer);
        let spray = ctx
            .try_value(self.io.spray)
            .filter(|spray| !spray.breakers.is_empty() || spray.impacts > 0);
        let drawn = volumes.zip(spray);
        let mask = self
            .io
            .mask
            .map(|mask| (ctx.view(mask), ctx.load_op(mask, wgpu::Color::TRANSPARENT)));
        // The first pass to draw a frame's mask clears it, spray or none.
        let clears = matches!(mask, Some((_, wgpu::LoadOp::Clear(_))));
        if drawn.is_none() && !clears {
            return Ok(());
        }

        let color = ctx.view(self.io.color);
        let surface = ctx.view(self.io.surface);
        let group = drawn.as_ref().map(|(volumes, spray)| {
            let places = ctx.buffer(self.io.places);
            let changes = ctx.view(self.io.changes);
            let depth = ctx.view(self.io.depth);
            let sky_frame = ctx.try_buffer(self.io.sky_frame);
            let sky_view = ctx.try_view(self.io.sky_view);
            let medium = ctx.try_value(self.io.medium);
            let (grid, parameters) = medium
                .as_ref()
                .map_or((&self.no_medium.0, &self.no_medium.1), |medium| {
                    (&medium.grid, &medium.parameters)
                });
            let buffers = [
                (0, ctx.camera),
                (1, &spray.emitter_rows),
                (2, &spray.eye_surfaces),
                (4, &spray.impact_rows),
                (5, volumes),
                (8, &places),
                (9, &spray.params),
                (14, parameters),
                (16, &spray.shore_params),
                (20, sky_frame.as_ref().unwrap_or(&spray.no_sky_frame)),
            ];
            let views = [
                (6, &spray.displacement),
                (10, &depth),
                (11, &changes),
                (12, &surface),
                (13, grid),
                (15, &spray.shore),
                (21, sky_view.as_ref().unwrap_or(&spray.no_sky_view)),
                (26, &spray.beds),
            ];
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::Sampler(&spray.sampler),
            }];
            entries.extend(buffers.map(|(binding, buffer): (u32, &wgpu::Buffer)| {
                wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }
            }));
            entries.extend(views.map(|(binding, view)| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            }));
            self.group
                .get_or_create(
                    ctx.device,
                    &wgpu::BindGroupDescriptor {
                        label: Some("Water Spray"),
                        layout: &self.layout,
                        entries: &entries,
                    },
                )
                .clone()
        });

        let attachment = |view, load| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })
        };
        let attachments = [
            attachment(&color, wgpu::LoadOp::Load),
            mask.as_ref()
                .and_then(|(view, load)| attachment(view, *load)),
        ];
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Water Spray"),
            color_attachments: &attachments[..1 + usize::from(mask.is_some())],
            // The water's own surface hides what is behind a wave. Read-only: the
            // droplets are softened against it too.
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &surface,
                depth_ops: None,
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let (Some((_, spray)), Some(group)) = (&drawn, &group) else {
            return Ok(());
        };
        pass.set_bind_group(0, group, &[]);
        if !spray.breakers.is_empty() {
            pass.set_pipeline(&self.breakers);
            for some in &spray.breakers {
                pass.draw(0..6, some.clone());
            }
        }
        if spray.impacts > 0 {
            pass.set_pipeline(&self.impacts);
            pass.draw(0..6, 0..spray.impacts * BY_AN_IMPACT);
        }
        Ok(())
    }
}
