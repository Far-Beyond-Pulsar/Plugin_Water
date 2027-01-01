use bytemuck::Zeroable;
use helio_core::graph::ports::{Access, Io, Port, PortDecl, Ports, Texture};
use helio_core::{
    DescriptorContext, GpuCameraUniforms, PassContext, PortReads, PrepareContext,
    RenderFrameStorage, RenderGraph, RenderPass, Result as HelioResult, SceneBufferProjection,
    SceneInput,
};
use helio_frame_api::{color, gbuffer};
use helio_pass_water_sim::WaterSettings;
use helio_pass_water_sim::{GpuWaterVolume, WaterSimPass, WaterSprayPass, WATER_VOLUMES};
use std::sync::Arc;
use wgpu::util::DeviceExt;

#[derive(Clone, Copy)]
struct ProducerPorts(Port<Texture>);

impl Ports for ProducerPorts {
    fn declare(io: &mut Io) -> Self {
        Self(io.write("color", color::SCENE_COLOR, Access::ColorAttachment))
    }
}

/// Makes the scene colour water draws over.
struct PreAaProducer {
    decls: Vec<PortDecl>,
    io: ProducerPorts,
    color: Option<wgpu::TextureView>,
}

impl PreAaProducer {
    fn new() -> Self {
        let (decls, io) = ProducerPorts::declared(Vec::new());
        Self {
            decls,
            io,
            color: None,
        }
    }
}

impl RenderPass for PreAaProducer {
    fn name(&self) -> &'static str {
        "PreAaProducer"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.color = Some(ctx.view(self.io.0));
        Ok(())
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _ctx: &DescriptorContext<'a>,
        storage: &'a mut RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let color_attachments =
            storage.retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: self.color.as_ref()?,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("Pre-AA Producer"),
            color_attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct ConsumerPorts {
    color: Port<Texture>,
    depth: Port<Texture>,
}

impl Ports for ConsumerPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            color: io.modify("color", color::SCENE_COLOR, Access::ColorAttachment),
            depth: io.modify("depth", gbuffer::DEPTH, Access::DepthAttachment),
        }
    }
}

/// Draws over what water left, against the frame's depth: both must be of the
/// same size after a resize.
struct PreAaDepthConsumer {
    decls: Vec<PortDecl>,
    io: ConsumerPorts,
    views: Option<[wgpu::TextureView; 2]>,
}

impl PreAaDepthConsumer {
    fn new() -> Self {
        let (decls, io) = ConsumerPorts::declared(Vec::new());
        Self {
            decls,
            io,
            views: None,
        }
    }
}

impl RenderPass for PreAaDepthConsumer {
    fn name(&self) -> &'static str {
        "PreAaDepthConsumer"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.views = Some([ctx.view(self.io.color), ctx.view(self.io.depth)]);
        Ok(())
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _ctx: &DescriptorContext<'a>,
        storage: &'a mut RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let [color, depth] = self.views.as_ref()?;
        let color_attachments =
            storage.retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: color,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("Pre-AA Depth Consumer"),
            color_attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(helio_core::depth::CLEAR),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(())
    }
}

#[test]
fn the_water_graph_runs_across_a_resize() {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let Some(adapter) = request_test_adapter(&instance).await else {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: water resize contract");
            return;
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Water Resize Contract Device"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .expect("available adapter must create a water resize-contract device");
        device.on_uncaptured_error(Arc::new(|error| {
            panic!("water resize validation error: {error:?}");
        }));

        let device = Arc::new(device);
        let queue = Arc::new(queue);
        let scene = TestSceneInput::new(Arc::clone(&device), Arc::clone(&queue));
        let camera = scene.camera.clone();
        // The default settings, and each end of the caustic size and the
        // shafts: every texture, mip chain and shader constant a host can pick.
        for settings in [
            WaterSettings::default(),
            WaterSettings {
                caustics_resolution: 256,
                shaft_steps: 0,
                ..WaterSettings::default()
            },
            WaterSettings {
                caustics_resolution: 1024,
                shaft_steps: 48,
                shaft_distance: 100.0,
                ..WaterSettings::default()
            },
        ] {
            let mut graph = RenderGraph::new(&device, &queue);
            graph.set_scene_color_format(wgpu::TextureFormat::Rgba8Unorm);
            graph.add_pass(Box::new(PreAaProducer::new()));
            let mut water = WaterSimPass::new_for(
                &device,
                &camera,
                32,
                24,
                wgpu::TextureFormat::Rgba8Unorm,
                &settings,
                helio_frame_api::lighting::InputsOrder::default(),
            );
            // Something for the spray's pass to draw.
            water
                .add_spray_impact(glam::DVec3::new(0.0, 0.0, -5.0), 1.0, 1.0)
                .expect("a good impact");
            graph.add_pass(Box::new(water));
            graph.add_pass(Box::new(WaterSprayPass::new(
                &device,
                wgpu::TextureFormat::Rgba8Unorm,
                false,
            )));
            graph.add_pass(Box::new(PreAaDepthConsumer::new()));
            graph.lock(32, 24);

            let (target, depth) = frame_views(&device, 32, 24);
            graph
                .execute(&scene, &target, &depth)
                .expect("initial water graph frame must execute");

            graph.set_render_size(64, 48);
            let (target, depth) = frame_views(&device, 64, 48);
            graph
                .execute(&scene, &target, &depth)
                .expect("water output and resized depth must have matching extents");
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("water resize validation work must complete");
        }
    });
}

fn frame_views(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::TextureView, wgpu::TextureView) {
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Water Resize Contract Target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Water Resize Contract Depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    (
        target.create_view(&wgpu::TextureViewDescriptor::default()),
        depth.create_view(&wgpu::TextureViewDescriptor::default()),
    )
}

async fn request_test_adapter(instance: &wgpu::Instance) -> Option<wgpu::Adapter> {
    for force_fallback_adapter in [false, true] {
        if let Ok(adapter) = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter,
                apply_limit_buckets: false,
            })
            .await
        {
            return Some(adapter);
        }
    }
    None
}

/// The camera and the one water that the graph needs, without a renderer.
struct TestSceneInput {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera: wgpu::Buffer,
    camera_data: GpuCameraUniforms,
    buffers: SceneBufferProjection,
}

impl TestSceneInput {
    fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        // Two rows: shaders declare `cameras: array<Camera, 2>`.
        let camera = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Water Resize Contract Camera"),
            size: 2 * std::mem::size_of::<GpuCameraUniforms>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view = glam::Mat4::IDENTITY;
        let proj = helio_core::depth::perspective(1.0, 1.0, 0.1);
        let camera_data = GpuCameraUniforms::new(
            view,
            proj,
            glam::Vec3::ZERO,
            0.1,
            1000.0,
            0,
            [0.0; 2],
            proj * view,
        );
        queue.write_buffer(
            &camera,
            0,
            bytemuck::cast_slice(&[camera_data, camera_data]),
        );
        let mut volume = GpuWaterVolume::zeroed();
        volume.bounds_min = [-50.0, -5.0, -50.0, 0.0];
        volume.bounds_max = [50.0, 2.0, 50.0, -1.0];
        volume.shape[2] = 1.0;
        let volumes = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Water Resize Contract Volumes"),
            contents: bytemuck::bytes_of(&volume),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let handle = helio_core::BufferHandle {
            buffer: volumes,
            epoch: 0,
            row_bytes: std::mem::size_of::<GpuWaterVolume>() as u64,
            content_generation: 1,
        };
        Self {
            device,
            queue,
            camera,
            camera_data,
            buffers: SceneBufferProjection::from_handles([(WATER_VOLUMES.key(), handle)]),
        }
    }
}

impl SceneInput for TestSceneInput {
    fn world_origin(&self) -> glam::DVec3 {
        glam::DVec3::ZERO
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }
    fn frame_count(&self) -> u64 {
        0
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.camera_data
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.buffers
    }
}
