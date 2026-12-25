//! Water's contribution to TSR's `transparency_reactivity` mask.
//!
//! The water surface is composited into `pre_aa` by [`crate::WaterSimPass`]
//! with animated shading and no motion vectors of its own, so the temporal
//! resolve cannot reproject it: it would blend last frame's waves (carried
//! along the velocity of the opaque floor beneath) into this frame's. This
//! pass tells the resolve where the water is so it drops that history, the
//! same hint transparent meshes give for their coverage.
//!
//! Reads the surface depth `WaterSimPass` publishes (`media::SURFACE`); a
//! pixel the surface draw wrote is water.
//!
//! A member only while the scene holds water, so a frame without water has
//! no mask from it (the resolve then does no coverage work). The mask is
//! cleared for its first writer by the graph.

use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Texture};
use helio_core::graph::{AttachmentSlot, ColorAttachmentIntent};
use helio_core::{
    DescriptorContext, PassContext, PortReads, RenderFrameStorage, RenderPass,
    Result as HelioResult,
};
use helio_frame_api::{color, media};

#[derive(Clone, Copy)]
pub(crate) struct WaterReactivityPorts {
    surface: Port<Texture>,
    mask: Port<Texture>,
}

impl Ports for WaterReactivityPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            surface: io.read("surface_depth", media::SURFACE),
            mask: io.draw("reactive_mask", color::REACTIVE_MASK),
        }
    }
}

/// Raises `transparency_reactivity` where the water surface is.
pub struct WaterReactivityPass {
    decls: Vec<PortDecl>,
    io: WaterReactivityPorts,
    pipeline: helio_core::shader::DeferredRender,
    layout: wgpu::BindGroupLayout,
    group: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

impl WaterReactivityPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Water reactivity"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let shader = helio_core::shader::module_with(
            device,
            "Water reactivity",
            helio_core::include_wgsl!("../shaders/reactivity.wgsl"),
            &[],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Water reactivity"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        // Max, so a transparent mesh's higher coverage is never lowered.
        let max = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Max,
        };
        let pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Water reactivity"),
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
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R8Unorm,
                        blend: Some(wgpu::BlendState {
                            color: max,
                            alpha: max,
                        }),
                        write_mask: wgpu::ColorWrites::RED,
                    })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let (decls, io) = WaterReactivityPorts::declared(Vec::new());
        Self {
            decls,
            io,
            pipeline,
            layout,
            group: None,
        }
    }
}

impl RenderPass for WaterReactivityPass {
    fn name(&self) -> &'static str {
        "WaterReactivity"
    }

    /// A member while the scene has water, like the simulation.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        scene.holds_rows(crate::WATER_VOLUMES.name())
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        storage: &'a mut RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let attachment = ColorAttachmentIntent::new(
            AttachmentSlot::Port(self.io.mask),
            ctx.load_op(self.io.mask, wgpu::Color::TRANSPARENT),
            wgpu::StoreOp::Store,
        )
        .resolve(ctx)?;
        let color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] =
            storage.retain_boxed_slice(Box::new([Some(attachment)]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("WaterReactivity"),
            color_attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let depth = &ctx.view(self.io.surface);
        if self.group.as_ref().is_none_or(|(key, _)| key != depth) {
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Water reactivity"),
                layout: &self.layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(depth),
                }],
            });
            self.group = Some((depth.clone(), group));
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
