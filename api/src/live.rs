//! Water surfaces that move: whatever simulates a fluid publishes its surface
//! and names no renderer, and the water plugin draws it as it draws a river.

use std::sync::Arc;

/// The system that draws every [`LiveSurface`] there is, once a frame. Who
/// publishes them runs before it.
pub const LIVE_SURFACES_STEP: &str = "pulsar.water.live_surfaces";

/// A surface as triangles, drawn from above where it does not fall, a
/// component of the object that places it (its position only). Never saved.
/// Whoever makes it replaces the slices when the surface changes, and never
/// writes into them.
#[derive(Clone, Debug)]
pub struct LiveSurface {
    /// `[x, y, z, depth]` a vertex, as [`crate::WaterSurfaceMesh::vertices`].
    /// Steeper than about 56 degrees it is a falling sheet, seen from any
    /// height, and the depth is its thickness.
    pub vertices: Arc<[[f32; 4]]>,
    /// Three a triangle, into `vertices`.
    pub indices: Arc<[u32]>,
    pub look: SurfaceLook,
}

/// What the fluid under a surface looks like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceLook {
    /// The colour of deep fluid, linear.
    pub color: [f32; 3],
    /// Absorption per metre (Beer-Lambert).
    pub extinction: [f32; 3],
    /// How much foam its waves make; 0 for none.
    pub foam: f32,
    /// How much wind ripples it, as a peak height in metres.
    pub ripples: f32,
}
