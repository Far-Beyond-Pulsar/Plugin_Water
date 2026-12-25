//! What was done to the waters, as every shader that asks for their surface
//! reads it (`shaders/water_change.wgsl`): how much higher or lower one stands,
//! and where there is none of it.
//!
//! Whoever simulates a water tells it in squares of points
//! ([`helio_water_api::SurfaceChange`]), which the host hands over as
//! [`CHANGED_WATERS`]. Each frame they are drawn from above into maps about the
//! eye: [`LEVELS`] for each water, each four times as wide as the one before.
//! A water nothing was done to has none, and a scene without such a water has
//! no maps at all.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use bytemuck::Zeroable;
use glam::{DQuat, DVec2, DVec3, Vec3};
use helio_core::graph::ports::{Contract, Extent, Texture, TextureType};
use helio_core::CommandRecorder;
use helio_water_api::{ChangePoint, ChangedSquare};
use wgpu::util::DeviceExt;

use crate::places::From;

/// The snippet that reads the maps (`//!use water_change`).
pub const WATER_CHANGE_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use water_change", "../shaders/water_change.wgsl");

/// What was done to the frame's waters, published by the host.
pub const CHANGED_WATERS: helio_core::PayloadContract<Vec<ChangedWater>> =
    helio_core::PayloadContract::new("helio.water.changes");

/// Squares of one water in one place.
#[derive(Clone, Debug)]
pub struct ChangedWater {
    /// The volume's source row: its component's entity index.
    pub row: u32,
    /// Where the squares' own space is in the world.
    pub position: DVec3,
    pub rotation: DQuat,
    pub squares: Arc<[ChangedSquare]>,
    /// How many seconds ago it is drawn.
    pub behind: f32,
}

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The maps, for the passes that light what is under the water.
pub(crate) const CHANGES: Contract<Texture> = {
    let mut ty = TextureType::internal(FORMAT);
    ty.extent = Extent::Owned("water_changes");
    ty.dim = wgpu::TextureViewDimension::D2Array;
    Contract::texture("water_changes", ty)
};

/// Waters with maps at once: the first that something was done to
/// (`WaterPlaces::changes`).
pub(crate) const MOST_WATERS: usize = 4;
/// `WATER_CHANGE_LEVELS`, `WATER_CHANGE_TEXEL` and `WATER_CHANGE_COARSER`.
pub(crate) const LEVELS: usize = 3;
const TEXEL: f64 = 0.5;
const COARSER: f64 = 4.0;
/// Texels a side of a map: the first is 256 m wide, the last 4 km.
const SIZE: u32 = 512;

/// Points and indices of a square.
const POINTS: usize = ChangedSquare::SIDE * ChangedSquare::SIDE;
const INDICES: usize = 6 * (ChangedSquare::SIDE - 1) * (ChangedSquare::SIDE - 1);
/// Squares there is room for at first.
const ROOM: usize = 64;

fn texel(level: usize) -> f64 {
    TEXEL * COARSER.powi(level as i32)
}

/// A water's maps this frame: `WaterPlaces::changes`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Mapped {
    pub row: u32,
    pub layer: u32,
}

/// Where maps are laid about an eye above `eye` of the water's map, so that
/// their texels stay where they are. `origin` is where that map begins.
pub(crate) fn about(eye: DVec2, origin: DVec2) -> DVec2 {
    let coarsest = DVec2::splat(texel(LEVELS - 1));
    ((origin + eye) / coarsest).round() * coarsest - origin
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuSquare {
    x: [f32; 3],
    row: f32,
    up: [f32; 3],
    first: u32,
    z: [f32; 3],
    behind: f32,
    start: [f32; 3],
    unused: f32,
}

/// Where a square's points are, and a ball around them in their own space.
#[derive(Clone, Copy)]
struct Held {
    slot: u32,
    middle: Vec3,
    radius: f32,
    /// The frame it was last there.
    seen: u64,
}

fn ball_around(points: &[ChangePoint]) -> (Vec3, f32) {
    let places = || points.iter().map(|point| Vec3::from(point.place));
    let (low, high) = places().fold(
        (Vec3::INFINITY, Vec3::NEG_INFINITY),
        |(low, high), place| (low.min(place), high.max(place)),
    );
    ((low + high) / 2.0, (high - low).length() / 2.0)
}

/// The points that are on the GPU, by the slice they came in.
struct Points {
    buffer: wgpu::Buffer,
    held: HashMap<usize, (Held, Arc<[ChangePoint]>)>,
    free: Vec<u32>,
    frame: u64,
}

impl Points {
    fn new(device: &wgpu::Device, room: usize) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Water Change Points"),
                size: (room * POINTS * size_of::<ChangePoint>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            held: HashMap::new(),
            free: (0..room as u32).rev().collect(),
            frame: 0,
        }
    }

    /// Sends the squares that are not there yet. (A slice that is held cannot
    /// be another one at the same address.)
    fn hold(&mut self, gpu: (&wgpu::Device, &wgpu::Queue), waters: &[&ChangedWater]) {
        self.frame += 1;
        let squares = || waters.iter().flat_map(|water| water.squares.iter());
        for square in squares() {
            if let Some((held, _)) = self.held.get_mut(&key(square)) {
                held.seen = self.frame;
            }
        }
        let (frame, free) = (self.frame, &mut self.free);
        self.held.retain(|_, (held, _)| {
            let stays = held.seen == frame;
            if !stays {
                free.push(held.slot);
            }
            stays
        });
        let count = squares().count();
        if count > self.held.len() + self.free.len() {
            *self = Self {
                frame: self.frame,
                ..Self::new(gpu.0, count.next_power_of_two())
            };
        }
        for square in squares().filter(|square| square.points.len() == POINTS) {
            if self.held.contains_key(&key(square)) {
                continue;
            }
            let Some(slot) = self.free.pop() else { return };
            let bytes: &[u8] = bytemuck::cast_slice(&square.points);
            gpu.1
                .write_buffer(&self.buffer, u64::from(slot) * bytes.len() as u64, bytes);
            let (middle, radius) = ball_around(&square.points);
            let held = Held {
                slot,
                middle,
                radius,
                seen: self.frame,
            };
            self.held.insert(key(square), (held, square.points.clone()));
        }
    }
}

fn key(square: &ChangedSquare) -> usize {
    square.points.as_ptr() as usize
}

/// The squares of one layer.
struct Drawn {
    layer: u32,
    level: usize,
    squares: Range<u32>,
}

pub(crate) struct ChangeMaps {
    pipeline: helio_core::shader::DeferredRender,
    layout: wgpu::BindGroupLayout,
    indices: wgpu::Buffer,
    levels: [wgpu::BindGroup; LEVELS],
    points: Option<Points>,
    squares: Option<wgpu::Buffer>,
    /// Nothing was done to any water: what is bound then.
    none: wgpu::TextureView,
    maps: Option<(wgpu::TextureView, Vec<wgpu::TextureView>)>,
    drawn: Vec<Drawn>,
}

/// A map of each layer, and all of them.
fn maps(
    device: &wgpu::Device,
    size: u32,
    layers: u32,
) -> (wgpu::TextureView, Vec<wgpu::TextureView>) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Water Changes"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = |dimension, first, count| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("Water Changes"),
            dimension: Some(dimension),
            base_array_layer: first,
            array_layer_count: Some(count),
            ..Default::default()
        })
    };
    let each = (0..layers).map(|layer| view(wgpu::TextureViewDimension::D2, layer, 1));
    (
        view(wgpu::TextureViewDimension::D2Array, 0, layers),
        each.collect(),
    )
}

impl ChangeMaps {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = helio_core::shader::module_with(
            device,
            "Water Change Maps",
            helio_core::include_wgsl!("../shaders/change_maps.wgsl"),
            &[crate::WATER_VOLUME_SNIPPET, crate::WATER_PLACE_SNIPPET],
        );
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = wgpu::BufferBindingType::Storage { read_only: true };
        let uniform = wgpu::BufferBindingType::Uniform;
        let group = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let layout = group(
            "Water Change Maps BGL",
            &[
                entry(0, storage),
                entry(1, uniform),
                entry(2, storage),
                entry(3, storage),
            ],
        );
        let level_layout = group("Water Change Map Layer BGL", &[entry(0, uniform)]);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Water Change Maps PL"),
            bind_group_layouts: &[Some(&layout), Some(&level_layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Water Change Maps"),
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
                    targets: &[Some(FORMAT.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let side = ChangedSquare::SIDE as u32;
        let quads = (0..side - 1).flat_map(|j| (0..side - 1).map(move |i| j * side + i));
        let indices: Vec<u32> = quads
            .flat_map(|at| [at, at + 1, at + side, at + 1, at + side + 1, at + side])
            .collect();
        let levels = std::array::from_fn(|level| {
            let half = 0.5 * f64::from(SIZE) * texel(level);
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Water Change Map Layer"),
                contents: bytemuck::cast_slice(&[(1.0 / half) as f32, 0.0, 0.0, 0.0]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Water Change Map Layer"),
                layout: &level_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            })
        });
        Self {
            pipeline,
            layout,
            indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Water Change Map Indices"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
            levels,
            points: None,
            squares: None,
            none: maps(device, 1, 1).0,
            maps: None,
            drawn: Vec::new(),
        }
    }

    pub fn view(&self) -> &wgpu::TextureView {
        self.maps.as_ref().map_or(&self.none, |(all, _)| all)
    }

    /// Lets go of the maps and the points.
    pub fn release(&mut self) {
        (self.points, self.squares, self.maps) = (None, None, None);
        self.drawn.clear();
    }

    /// Sends what is new of `changed`, and says which waters have maps.
    pub fn prepare(
        &mut self,
        gpu: (&wgpu::Device, &wgpu::Queue),
        changed: &[ChangedWater],
        from: From,
    ) -> Vec<Mapped> {
        self.drawn.clear();
        let mut rows: Vec<u32> = Vec::new();
        for water in changed.iter().filter(|water| !water.squares.is_empty()) {
            if !rows.contains(&water.row) && rows.len() < MOST_WATERS {
                rows.push(water.row);
            }
        }
        if rows.is_empty() {
            self.release();
            return Vec::new();
        }
        let waters: Vec<&ChangedWater> = changed
            .iter()
            .filter(|water| rows.contains(&water.row))
            .collect();
        let points = self.points.get_or_insert_with(|| Points::new(gpu.0, ROOM));
        points.hold(gpu, &waters);

        let mut squares = Vec::new();
        for (index, row) in rows.iter().enumerate() {
            for level in 0..LEVELS {
                let first = squares.len() as u32;
                // Farther than this from the eye none of it is in the map: the
                // map's corner, and what it may be off its middle.
                let reach = (0.5 * f64::from(SIZE) * texel(level) + texel(LEVELS - 1))
                    * std::f64::consts::SQRT_2;
                for water in waters.iter().filter(|water| water.row == *row) {
                    let axis = |axis: DVec3| (water.rotation * axis).as_vec3().to_array();
                    for square in water.squares.iter() {
                        let Some((held, _)) = points.held.get(&key(square)) else {
                            continue;
                        };
                        let middle = water.position + water.rotation * held.middle.as_dvec3();
                        if middle.distance(from.eye) > reach + f64::from(held.radius) {
                            continue;
                        }
                        squares.push(GpuSquare {
                            x: axis(DVec3::X),
                            row: *row as f32 + 1.0,
                            up: axis(DVec3::Y),
                            first: held.slot * POINTS as u32,
                            z: axis(DVec3::Z),
                            behind: water.behind,
                            start: (water.position - from.origin).as_vec3().to_array(),
                            unused: 0.0,
                        });
                    }
                }
                self.drawn.push(Drawn {
                    layer: (index * LEVELS + level) as u32,
                    level,
                    squares: first..squares.len() as u32,
                });
            }
        }
        if squares.is_empty() {
            squares.push(GpuSquare::zeroed());
        }
        let bytes: &[u8] = bytemuck::cast_slice(&squares);
        if self
            .squares
            .as_ref()
            .is_none_or(|buffer| buffer.size() < bytes.len() as u64)
        {
            self.squares = Some(gpu.0.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Water Change Squares"),
                size: (bytes.len() as u64).next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        gpu.1
            .write_buffer(self.squares.as_ref().expect("made above"), 0, bytes);

        let layers = rows.len() * LEVELS;
        if self
            .maps
            .as_ref()
            .is_none_or(|(_, each)| each.len() < layers)
        {
            self.maps = Some(maps(gpu.0, SIZE, layers as u32));
        }
        let mapped = rows.iter().enumerate().map(|(index, row)| Mapped {
            row: *row,
            layer: (index * LEVELS) as u32,
        });
        mapped.collect()
    }

    /// Whether something was done to some water near the eye this frame.
    pub fn any(&self) -> bool {
        !self.drawn.is_empty()
    }

    pub fn draw(
        &self,
        device: &wgpu::Device,
        encoder: &mut CommandRecorder<'_>,
        volumes: &wgpu::Buffer,
        places: &wgpu::Buffer,
    ) {
        let (Some((_, layers)), Some(points), Some(squares)) =
            (&self.maps, &self.points, &self.squares)
        else {
            return;
        };
        fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Water Change Maps"),
            layout: &self.layout,
            entries: &[
                entry(0, volumes),
                entry(1, places),
                entry(2, &points.buffer),
                entry(3, squares),
            ],
        });
        // Nothing was done, and nobody is under anything.
        let as_it_was = wgpu::Color {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: f64::from(ChangePoint::NOT_DRY),
        };
        for drawn in &self.drawn {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Water Change Map"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &layers[drawn.layer as usize],
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(as_it_was),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if drawn.squares.is_empty() {
                continue;
            }
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.set_bind_group(1, &self.levels[drawn.level], &[]);
            pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..INDICES as u32, 0, drawn.squares.clone());
        }
    }
}
