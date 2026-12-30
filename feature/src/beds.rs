//! How deep the waters are round the eye, which their waves feel
//! (`water_waves_kept` in `shaders/water_surface_shared.wgsl`, [`helio_water_api::shallow`]).
//!
//! The host tells it in square maps ([`WATER_BEDS`]), up to [`LEVELS`] for a
//! water, each wider than the one before. They are the layers of one texture,
//! which is written when one of them is new; where they lie from the frame's
//! origin is in [`WaterPlaces`](crate::places). A water without any is deep
//! everywhere.

use std::sync::Arc;

use bytemuck::Zeroable;
use glam::DVec3;

use crate::ocean_fft::{OceanSpectrum, CASCADE_LENGTHS};
use crate::surf::Breakers;

/// Points along each side of a map (`WATER_BED_SIDE`).
pub const SIDE: usize = 128;
/// Maps of a water (`WATER_BED_LEVELS`).
pub const LEVELS: usize = 3;
/// Waters that can have maps at once.
pub const MOST_BEDS: usize = 4;

/// The depths of the frame's waters, published by the host.
pub const WATER_BEDS: helio_core::PayloadContract<Vec<WaterBed>> =
    helio_core::PayloadContract::new("helio.water.beds");

/// The maps of one water.
#[derive(Clone, Debug)]
pub struct WaterBed {
    /// The volume's source row: its component's entity index.
    pub row: u32,
    /// The narrowest first.
    pub maps: [Option<BedMap>; LEVELS],
}

/// How deep a water is at [`SIDE`] x [`SIDE`] points.
#[derive(Clone, Debug)]
pub struct BedMap {
    /// A place in the world, and where in the map it is, in points from the
    /// middle of the first.
    pub anchor: DVec3,
    pub at: [f64; 2],
    /// How many points further one is for each metre of the world.
    pub ways: [DVec3; 2],
    /// Metres, below 0 on land; those of a row along the first way.
    pub depths: Arc<[f32]>,
    /// The waves that break on its coasts. Those of the widest map are not drawn.
    pub breakers: Option<Breakers>,
}

impl BedMap {
    /// Where a place in the world is in the map.
    pub(crate) fn point(&self, place: DVec3) -> [f64; 2] {
        [0, 1].map(|k| self.at[k] + self.ways[k].dot(place - self.anchor))
    }

    /// From the frame's space to its points: `xyz` and what is added.
    pub(crate) fn rows(&self, origin: DVec3) -> [[f32; 4]; 2] {
        let begins = self.point(origin);
        [0, 1].map(|k| self.ways[k].as_vec3().extend(begins[k] as f32).to_array())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuBed {
    /// x = the volume's source row + 1 (0: no more), yzw = 1 for each map
    /// that there is.
    of: [f32; 4],
    levels: [[[f32; 4]; 2]; LEVELS],
}

/// What the waves feel of a depth: `WaterPlaces::sea` in the shader.
///
/// The longest patch of the spectrum has the waves of the wind and the swell
/// both, and all but the last of their height; the others have what is shorter
/// than their own longest wave.
pub(crate) fn sea(spectrum: &OceanSpectrum) -> [[f32; 4]; 2] {
    let [wind, swell] = spectrum.peaks();
    let shortest = |cascade: usize| {
        // The length that divides it from the one before (`ocean_init.wgsl`).
        let length = CASCADE_LENGTHS[cascade] / 6.0;
        let begins = (std::f32::consts::TAU / length * 9.81).sqrt();
        // Past its peak a wind's energy falls with the fifth power of the
        // frequency: half of what is over one is within 2^(1/4) of it.
        (2.0f32.powf(0.25) * begins).max(wind.0)
    };
    [
        [wind.0, swell.0, wind.1, swell.1],
        [shortest(1), shortest(2), shortest(3), 0.0],
    ]
}

/// The maps on the GPU.
pub(crate) struct Beds {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    /// What each layer has: the slice it came in, held so that another cannot
    /// be at its address.
    layers: Vec<Option<Arc<[f32]>>>,
}

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

impl Beds {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with(device, 1, 1)
    }

    fn with(device: &wgpu::Device, side: u32, layers: usize) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Water Beds"),
            size: wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: layers as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            // (Compatibility mode reads one layer as no array.)
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        Self {
            texture,
            view,
            layers: vec![None; layers],
        }
    }

    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Sends the maps that are new, and says where they all lie from `origin`.
    pub fn prepare(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        beds: &[WaterBed],
        origin: DVec3,
    ) -> [GpuBed; MOST_BEDS] {
        let beds = &beds[..beds.len().min(MOST_BEDS)];
        let room = self.layers.len() / LEVELS;
        if beds.len() > room {
            *self = Self::with(device, SIDE as u32, beds.len() * LEVELS);
        }
        let mut told = [GpuBed::zeroed(); MOST_BEDS];
        for (index, (bed, told)) in beds.iter().zip(&mut told).enumerate() {
            told.of[0] = bed.row as f32 + 1.0;
            for (level, map) in bed.maps.iter().enumerate() {
                let Some(map) = map.as_ref().filter(|map| map.depths.len() == SIDE * SIDE) else {
                    continue;
                };
                told.of[1 + level] = 1.0;
                told.levels[level] = map.rows(origin);
                let layer = index * LEVELS + level;
                let held = self.layers[layer].as_ref();
                if !held.is_some_and(|held| Arc::ptr_eq(held, &map.depths)) {
                    self.send(queue, layer as u32, &map.depths);
                    self.layers[layer] = Some(map.depths.clone());
                }
            }
        }
        told
    }

    fn send(&self, queue: &wgpu::Queue, layer: u32, depths: &[f32]) {
        let halves: Vec<u16> = depths
            .iter()
            .map(|depth| half::f16::from_f32(*depth).to_bits())
            .collect();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&halves),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(2 * SIDE as u32),
                rows_per_image: Some(SIDE as u32),
            },
            wgpu::Extent3d {
                width: SIDE as u32,
                height: SIDE as u32,
                depth_or_array_layers: 1,
            },
        );
    }
}
