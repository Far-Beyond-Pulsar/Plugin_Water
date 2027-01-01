//! The wet ground by the water: where waves run up a shore they leave a film of
//! water, foam and damp sand (`shaders/wet_shore.wgsl`).
//!
//! It is drawn over the G-buffer, after every surface and the decals, so any
//! ground gets wet, whoever drew it, and the frame's lighting shows it like the
//! rest. How the waves come there is what the surface's own breakers go by
//! (`water_surf.wgsl`), from what [`crate::WaterSimPass`] publishes: it writes
//! that before any pass of the frame draws, so it is this frame's.

use helio_core::graph::ports::{Access, Buffer, Io, Opt, Port, PortDecl, Ports, Texture};
use helio_core::graph::{AttachmentSlot, ColorAttachmentIntent};
use helio_core::{
    DescriptorContext, PassContext, PortReads, RenderFrameStorage, RenderPass,
    Result as HelioResult,
};
use helio_frame_api::gbuffer;
use helio_frame_api::lighting::{VIEW_REMAPS, VIEW_REMAPS_BYTES};

#[derive(Clone, Copy)]
pub(crate) struct WetShorePorts {
    albedo: Port<Texture>,
    orm: Port<Texture>,
    depth: Port<Texture>,
    surface: Port<Texture>,
    specular: Port<Texture>,
    volumes: Port<Buffer>,
    places: Port<Buffer>,
    shore_fields: Port<Texture>,
    shore_params: Port<Buffer>,
    remaps: Opt<Buffer>,
}

impl Ports for WetShorePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            albedo: io.modify("albedo", gbuffer::ALBEDO, Access::ColorAttachment),
            orm: io.modify("orm", gbuffer::ORM, Access::ColorAttachment),
            depth: io.read("depth", gbuffer::DEPTH),
            surface: io.read("surface", gbuffer::SURFACE),
            specular: io.read("specular", gbuffer::SPECULAR),
            volumes: io.scene(crate::WATER_VOLUMES),
            places: io.previous("places", crate::places::PLACES),
            shore_fields: io.previous("shore_fields", crate::shoreline::SHORE_FIELDS),
            shore_params: io.previous("shore_params", crate::shoreline::SHORE_PARAMS),
            remaps: io.maybe("view_remaps", VIEW_REMAPS),
        }
    }
}

/// Wets the ground by the water while the scene has some.
pub struct WetShorePass {
    decls: Vec<PortDecl>,
    io: WetShorePorts,
    pipeline: helio_core::shader::DeferredRender,
    layout: wgpu::BindGroupLayout,
    /// Bound until a view remap is published; only remapped pixels index it.
    no_remaps: wgpu::Buffer,
    group: Option<(([wgpu::Buffer; 5], [wgpu::TextureView; 4]), wgpu::BindGroup)>,
}

/// Where the buffers and the textures are bound.
const BUFFERS: [u32; 5] = [0, 1, 2, 3, 16];
const TEXTURES: [u32; 4] = [4, 5, 6, 15];

/// What the shader takes from others.
pub(crate) const SNIPPETS: [helio_core::shader::ShaderSnippet; 4] = [
    gbuffer::SURFACE_SNIPPET,
    crate::WATER_VOLUME_SNIPPET,
    crate::WATER_PLACE_SNIPPET,
    crate::pipeline::WATER_SURF_SNIPPET,
];

impl WetShorePass {
    pub fn new(device: &wgpu::Device) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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
        let flat = wgpu::TextureViewDimension::D2;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Wet shore"),
            entries: &[
                entry(0, buffer(rows, 0)),
                entry(1, buffer(rows, 0)),
                entry(2, buffer(uniform, crate::PLACES_BYTES)),
                entry(3, buffer(uniform, VIEW_REMAPS_BYTES)),
                entry(4, texture(wgpu::TextureSampleType::Depth, flat)),
                entry(5, texture(loaded, flat)),
                entry(6, texture(wgpu::TextureSampleType::Uint, flat)),
                entry(15, texture(loaded, wgpu::TextureViewDimension::D2Array)),
                entry(16, buffer(uniform, 32)),
            ],
        });
        let shader = helio_core::shader::module_with(
            device,
            "Wet shore",
            helio_core::include_wgsl!("../shaders/wet_shore.wgsl"),
            &SNIPPETS,
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Wet shore"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        // The shader's alpha is what the target keeps of itself.
        let over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::SrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        let target = |format, write_mask| {
            Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState {
                    color: over,
                    alpha: over,
                }),
                write_mask,
            })
        };
        let pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Wet shore"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[
                        target(gbuffer::ALBEDO_FORMAT, wgpu::ColorWrites::COLOR),
                        // The roughness.
                        target(gbuffer::ORM_FORMAT, wgpu::ColorWrites::GREEN),
                    ],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let no_remaps = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Wet shore: no view remaps"),
            size: VIEW_REMAPS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let (decls, io) = WetShorePorts::declared(Vec::new());
        Self {
            decls,
            io,
            pipeline,
            layout,
            no_remaps,
            group: None,
        }
    }
}

impl RenderPass for WetShorePass {
    fn name(&self) -> &'static str {
        "WetShore"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    /// A member while the scene has water, like the simulation.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        scene.holds_rows(crate::WATER_VOLUMES.name())
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        storage: &'a mut RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let over = |port| {
            ColorAttachmentIntent::new(
                AttachmentSlot::Port(port),
                wgpu::LoadOp::Load,
                wgpu::StoreOp::Store,
            )
            .resolve(ctx)
        };
        let attachments = [Some(over(self.io.albedo)?), Some(over(self.io.orm)?)];
        let color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] =
            storage.retain_boxed_slice(Box::new(attachments));
        Some(wgpu::RenderPassDescriptor {
            label: Some("WetShore"),
            color_attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(volumes) = ctx.rows(self.io.volumes).map(|handle| handle.buffer) else {
            return Ok(());
        };
        let remaps = ctx.try_buffer(self.io.remaps);
        let key = (
            [
                ctx.camera.clone(),
                volumes,
                ctx.buffer(self.io.places),
                remaps.unwrap_or_else(|| self.no_remaps.clone()),
                ctx.buffer(self.io.shore_params),
            ],
            [
                ctx.view(self.io.depth),
                ctx.view(self.io.surface),
                ctx.view(self.io.specular),
                ctx.view(self.io.shore_fields),
            ],
        );
        if self.group.as_ref().is_none_or(|(bound, _)| bound != &key) {
            let buffers = BUFFERS.iter().zip(&key.0);
            let buffers = buffers.map(|(&binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            });
            let textures = TEXTURES.iter().zip(&key.1);
            let textures = textures.map(|(&binding, view)| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            });
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Wet shore"),
                layout: &self.layout,
                entries: &buffers.chain(textures).collect::<Vec<_>>(),
            });
            self.group = Some((key, group));
        }
        let Some((_, group)) = &self.group else {
            return Ok(());
        };
        let mut pass = ctx
            .render_cmds()
            .expect("the graph opened this pass's render pass");
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }
}
