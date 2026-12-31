//! The flat surfaces' draws: the camera-centred grid (`make_top_grid`) once
//! per flat volume, written on the GPU (`surface_draws.wgsl`) as one indirect
//! draw a volume row. Each takes the grid's rings that reach its volume's box,
//! and `vs_main` pulls the vertices outside the box in to it, so a lake costs
//! the area it covers. Where surfaces overlap on screen the surface pass's
//! depth keeps the nearer. What portals show of them is drawn the same way,
//! once more for each chain of portals that may show any
//! (`helio_portal_api::PORTAL_VIEWS`).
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
    index: u32,
    _pad: [u32; 3],
}

/// The most views water is drawn in: the frame's own, and portals' after it, the
/// ones looked through directly first.
pub(crate) const MOST_VIEWS: usize = 33;

/// What `vs_mesh` reads: the draw's row alone.
pub(crate) fn mesh_vertex_buffers() -> [Option<wgpu::VertexBufferLayout<'static>>; 1] {
    [Some(DRAW_SLOT_LAYOUT)]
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
    /// [`Self::set_views`]'s.
    views: wgpu::Buffer,
    draws: wgpu::Buffer,
    rows: wgpu::Buffer,
    /// Which views those are.
    drawn: Vec<u32>,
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
                entry(2, storage(true)),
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
        let [views, draws] = room_for(device, 1);
        let rows = identity_buffer(device, "Water Surface Rows", MAX_SIM_VOLUMES);
        Self {
            pipeline,
            layout,
            radii,
            views,
            draws,
            rows,
            drawn: Vec::new(),
            bindings: None,
        }
    }

    /// A view the next [`Self::encode`] culls for: its row of the shader's
    /// cameras, its frustum planes and eye (frame space), and how far the
    /// spectrum moves a surface.
    pub(crate) fn view_of(
        index: u32,
        planes: &[[f32; 4]; 6],
        eye: [f32; 3],
        spectrum_reach: f32,
    ) -> SurfaceView {
        SurfaceView {
            planes: *planes,
            eye: [eye[0], eye[1], eye[2], spectrum_reach],
            index,
            _pad: [0; 3],
        }
    }

    /// Makes `views` the ones drawn, and gives the buffer they are to be
    /// written to.
    pub(crate) fn set_views(
        &mut self,
        device: &wgpu::Device,
        views: &[SurfaceView],
    ) -> &wgpu::Buffer {
        self.drawn = views.iter().map(|view| view.index).collect();
        if self.views.size() < std::mem::size_of_val(views) as u64 {
            [self.views, self.draws] = room_for(device, views.len());
            self.bindings = None;
        }
        let rows = (self.drawn.iter().max().map_or(0, |last| *last) + 1) * MAX_SIM_VOLUMES;
        if self.rows.size() < u64::from(rows) * 4 {
            self.rows = identity_buffer(device, "Water Surface Rows", rows);
        }
        &self.views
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
                    entry(2, &self.views),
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
        pass.dispatch_workgroups(self.drawn.len() as u32, 1, 1);
    }

    /// Draws every flat surface with the pipeline, bind group and grid
    /// buffers already set on `pass`.
    pub(crate) fn draw(&self, pass: &mut helio_core::RenderCmds<'_>) {
        pass.set_vertex_buffer(1, self.rows.slice(..));
        for row in 0..self.drawn.len() as u64 * u64::from(MAX_SIM_VOLUMES) {
            pass.draw_indexed_indirect(&self.draws, row * DRAW_BYTES);
        }
    }

    /// Draws every volume whose surface is a mesh, with the pipeline and bind
    /// group already set on `pass`: a vertex an index of the pool (`indices` of
    /// them), each finding its volume by range.
    pub(crate) fn draw_meshes(&self, pass: &mut helio_core::RenderCmds<'_>, indices: u32) {
        pass.set_vertex_buffer(0, self.rows.slice(..));
        for view in &self.drawn {
            let row = view * MAX_SIM_VOLUMES;
            pass.draw(0..indices, row..row + 1);
        }
    }
}

/// Buffers for `views` views, and their draws.
fn room_for(device: &wgpu::Device, views: usize) -> [wgpu::Buffer; 2] {
    let views = views as u64;
    let buffer = |label, size, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE | usage,
            mapped_at_creation: false,
        })
    };
    [
        buffer(
            "Water Surface Draws Views",
            views * std::mem::size_of::<SurfaceView>() as u64,
            wgpu::BufferUsages::COPY_DST,
        ),
        buffer(
            "Water Surface Indirect Draws",
            views * u64::from(MAX_SIM_VOLUMES) * DRAW_BYTES,
            wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC,
        ),
    ]
}

#[cfg(test)]
#[path = "surface_draws_tests.rs"]
mod tests;
