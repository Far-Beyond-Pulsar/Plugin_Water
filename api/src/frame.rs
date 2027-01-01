//! What water gives the frame and the typed rows it reads its mesh surfaces
//! from.

use helio_core::graph::ports::{Contract, Extent, Texture, TextureType};
use helio_core::BufferContract;

use crate::surface::{
    SurfaceVertex, SURFACE_INDICES_BUFFER, SURFACE_INDICES_HANDLES, SURFACE_VERTICES_BUFFER,
    SURFACE_VERTICES_HANDLES,
};

pub const CAUSTICS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

const fn owned(name: &'static str, format: wgpu::TextureFormat) -> TextureType {
    let mut ty = TextureType::internal(format);
    ty.extent = Extent::Owned(name);
    ty
}

/// The light the surface focuses, near slice (the water pass's own mip chain).
pub const CAUSTICS: Contract<Texture> =
    Contract::texture("water_caustics", owned("water_caustics", CAUSTICS_FORMAT));
/// The deeper slices of [`CAUSTICS`].
pub const CAUSTICS_DEEP: Contract<Texture> = Contract::texture(
    "water_caustics_deep",
    owned("water_caustics_deep", CAUSTICS_FORMAT),
);
/// The mesh surfaces' pools and their `{offset, count}` tables.
pub const SURFACE_VERTICES: BufferContract<SurfaceVertex> =
    BufferContract::new(SURFACE_VERTICES_BUFFER);
pub const SURFACE_INDICES: BufferContract<u32> = BufferContract::new(SURFACE_INDICES_BUFFER);
pub const SURFACE_VERTEX_HANDLES: BufferContract<[u32; 2]> =
    BufferContract::new(SURFACE_VERTICES_HANDLES);
pub const SURFACE_INDEX_HANDLES: BufferContract<[u32; 2]> =
    BufferContract::new(SURFACE_INDICES_HANDLES);
