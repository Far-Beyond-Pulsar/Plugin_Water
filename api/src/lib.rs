//! The water feature's public contract.
//!
//! - A volume's surface may be a mesh ([`surface`]): a river or lake whose
//!   surface follows the land, from a `.watersurface` file.
//! - A simulation publishes a surface that moves as a [`LiveSurface`]
//!   ([`live`]), and what it did to a volume's own water, which is drawn
//!   already, as a [`SurfaceChange`].
//! - How high and long the sea's waves are ([`spectrum`]), where each of them is at a
//!   moment, without a graphics card ([`waves`]), and how they lie round a planet
//!   ([`chart`]).
//! - What shallow ground leaves of a sea's waves ([`shallow`]).

pub mod chart;
#[cfg(feature = "gpu")]
mod frame;
pub mod live;
pub mod shallow;
pub mod spectrum;
pub mod surface;
pub mod waves;
#[cfg(feature = "gpu")]
pub use frame::{
    CAUSTICS, CAUSTICS_DEEP, CAUSTICS_FORMAT, SHORE_FIELDS, SHORE_PARAMS, SURFACE_INDEX_HANDLES,
    SURFACE_INDICES, SURFACE_VERTEX_HANDLES, SURFACE_VERTICES,
};
pub use live::{ChangePoint, ChangedSquare, LiveSurface, SurfaceChange, SurfaceLook};
pub use surface::{
    SurfaceVertex, WaterSurfaceMesh, SURFACE_INDICES_BUFFER, SURFACE_INDICES_HANDLES,
    SURFACE_VERTICES_BUFFER, SURFACE_VERTICES_HANDLES,
};
