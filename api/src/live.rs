//! Water surfaces that move: whatever simulates a fluid publishes its surface
//! and names no renderer, and the water plugin draws it as it draws a river.

use std::sync::Arc;

use crate::SurfaceVertex;

/// A surface as triangles, drawn from above where it does not fall, a
/// component of the object that places it: its position, and on a planet how it
/// is turned, for there it is upright. Never saved.
/// Whoever makes it replaces the slices when the surface changes, and never
/// writes into them.
#[derive(Clone, Debug)]
pub struct LiveSurface {
    /// Steeper than about 56 degrees the surface is a falling sheet, seen from
    /// any height, and the depth is its thickness.
    pub vertices: Arc<[SurfaceVertex]>,
    /// Three a triangle, into `vertices`.
    pub indices: Arc<[u32]>,
    pub look: SurfaceLook,
    /// How many seconds ago the surface is drawn: each vertex that much of its
    /// rise lower. A simulation that steps less often than frames are drawn
    /// counts it down to zero between steps, and the surface glides.
    pub behind: f32,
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
