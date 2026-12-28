//! The flat surfaces' draws: the camera-centred grid (`make_top_grid`) once
//! per flat volume, written on the GPU (`surface_draws.wgsl`) as one indirect
//! draw a volume row. Each takes the grid's rings that reach its volume's box,
//! and `vs_main` pulls the vertices outside the box in to it, so a lake costs
//! the area it covers. Where surfaces overlap on screen the surface pass's
//! depth keeps the nearer.
//!
//! What the volumes share: the ocean spectrum (each scales it by its own wave
//! amplitude), the foam material, the shore map, the caustics field and the one
//! planar capture (`capture_schedule`).

use bytemuck::{Pod, Zeroable};
use helio_mesh_api::draw_slots::{identity_buffer, DRAW_SLOT_LAYOUT};
use wgpu::util::DeviceExt;

use crate::MAX_SIM_VOLUMES;

/// `DrawIndexedIndirect`'s five words.
const DRAW_BYTES: u64 = 20;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SurfaceView {
    planes: [[f32; 4]; 6],
    eye: [f32; 4],
}

/// What `vs_main` reads: the grid, and the draw's row. Not its
/// `instance_index`, which is 0 for each of these draws on DX12
/// (`helio_mesh_api::draw_slots`): every water was drawn as the first row's.
pub(crate) fn vertex_buffers() -> [Option<wgpu::VertexBufferLayout<'static>>; 2] {
    [Some(crate::vec4_vbl()), Some(DRAW_SLOT_LAYOUT)]
}

pub(crate) struct SurfaceDraws {
    pipeline: helio_core::shader::DeferredCompute,
    layout: wgpu::BindGroupLayout,
    radii: wgpu::Buffer,
    view: wgpu::Buffer,
    draws: wgpu::Buffer,
    rows: wgpu::Buffer,
    bindings: Option<(wgpu::Buffer, wgpu::BindGroup)>,
}

impl SurfaceDraws {
    /// `radii`: the grid's rings ([`crate::top_grid_radii`]).
    pub(crate) fn new(device: &wgpu::Device, radii: &[f32]) -> Self {
        let shader = helio_core::shader::module_with(
            device,
            "Water Surface Draws",
            helio_core::include_wgsl!("../shaders/surface_draws.wgsl"),
            &[crate::WATER_VOLUME_SNIPPET, crate::WATER_PLACE_SNIPPET],
        );
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Water Surface Draws BGL"),
            entries: &[
                entry(0, storage(true)),
                entry(1, storage(true)),
                entry(2, wgpu::BufferBindingType::Uniform),
                entry(3, storage(false)),
                entry(4, wgpu::BufferBindingType::Uniform),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Water Surface Draws PL"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Water Surface Draws"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("cs_surface_draws"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let radii = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Water Surface Grid Radii"),
            contents: bytemuck::cast_slice(radii),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let view = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Water Surface Draws View"),
            size: std::mem::size_of::<SurfaceView>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draws = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Water Surface Indirect Draws"),
            size: u64::from(MAX_SIM_VOLUMES) * DRAW_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rows = identity_buffer(device, "Water Surface Rows", MAX_SIM_VOLUMES);
        Self {
            pipeline,
            layout,
            radii,
            view,
            draws,
            rows,
            bindings: None,
        }
    }

    /// The view the next [`Self::encode`] culls for: its frustum planes and
    /// eye (frame space), and how far the spectrum moves a surface.
    pub(crate) fn view_of(
        planes: &[[f32; 4]; 6],
        eye: [f32; 3],
        spectrum_reach: f32,
    ) -> SurfaceView {
        SurfaceView {
            planes: *planes,
            eye: [eye[0], eye[1], eye[2], spectrum_reach],
        }
    }

    pub(crate) fn view_buffer(&self) -> &wgpu::Buffer {
        &self.view
    }

    /// Writes the draws of the rows in `volumes`, whose waters lie at `places`
    /// (one buffer as long as these draws live).
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut helio_core::CommandRecorder<'_>,
        volumes: &wgpu::Buffer,
        places: &wgpu::Buffer,
    ) {
        if self.bindings.as_ref().is_none_or(|(key, _)| key != volumes) {
            fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
                wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }
            }
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Water Surface Draws BG"),
                layout: &self.layout,
                entries: &[
                    entry(0, volumes),
                    entry(1, &self.radii),
                    entry(2, &self.view),
                    entry(3, &self.draws),
                    entry(4, places),
                ],
            });
            self.bindings = Some((volumes.clone(), group));
        }
        let Some((_, group)) = &self.bindings else {
            return;
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Water Surface Draws"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Draws every flat surface with the pipeline, bind group and grid
    /// buffers already set on `pass`.
    pub(crate) fn draw(&self, pass: &mut helio_core::RenderCmds<'_>) {
        pass.set_vertex_buffer(1, self.rows.slice(..));
        for row in 0..u64::from(MAX_SIM_VOLUMES) {
            pass.draw_indexed_indirect(&self.draws, row * DRAW_BYTES);
        }
    }
}

#[cfg(test)]
#[path = "surface_draws_tests.rs"]
mod tests;
