//! Water surfaces that move: whatever simulates a fluid publishes its surface
//! and names no renderer, and the water plugin draws it as it draws a river.

use std::sync::Arc;

use pulsar_scenedb::Entity;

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
    /// The light it gives by itself in every metre of it: 0 but for lava and
    /// its like.
    pub glow: [f32; 3],
    /// How much of that light a crust keeps, 0 to 1: dark plates with bright
    /// cracks between them, which break up where it flows.
    pub crust: f32,
    /// How much foam its waves make; 0 for none.
    pub foam: f32,
    /// How much wind ripples it, as a peak height in metres.
    pub ripples: f32,
}

impl SurfaceLook {
    /// The part of a crusted surface that is cracks, by how bright they are.
    pub const CRACKS: f32 = 0.13;
    /// Metres a second at which most of a crust is broken up.
    pub const CRUST_BREAKS: f32 = 0.5;

    /// The light a level part of the surface gives, a square metre and
    /// straight up, where the fluid is `depth` metres deep and flows so.
    pub fn shines(&self, depth: f32, flow: [f32; 2]) -> [f32; 3] {
        let speed = flow[0].hypot(flow[1]);
        let crust = self.crust.clamp(0.0, 1.0) * (-speed / Self::CRUST_BREAKS).exp();
        let seen = 1.0 - crust * (1.0 - Self::CRACKS);
        std::array::from_fn(|part| {
            let extinction = self.extinction[part].max(1.0e-4);
            // What comes up through what is over it.
            seen * self.glow[part] / extinction * -(-extinction * depth).exp_m1()
        })
    }
}

/// What was done to water that a volume draws already: how much higher or
/// lower it stands, and where there is none. A component of an object of its
/// own that places it, as with a [`LiveSurface`]. Never saved.
/// A square that did not change keeps its slice, and is not sent again.
#[derive(Clone, Debug)]
pub struct SurfaceChange {
    /// The object whose volume it is.
    pub of: Entity,
    pub squares: Arc<[ChangedSquare]>,
    /// As of a [`LiveSurface`].
    pub behind: f32,
}

/// Places in rows, near enough to each other that the surface between them is
/// level: [`Self::SIDE`] a row and as many rows. Where the water goes on
/// unchanged, squares end with places that tell so.
#[derive(Clone, Debug)]
pub struct ChangedSquare {
    pub points: Arc<[ChangePoint]>,
}

impl ChangedSquare {
    pub const SIDE: usize = 34;
}

/// The water at a place (`Point` in `change_maps.wgsl`, field for field).
#[repr(C)]
#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, Default, PartialEq)]
pub struct ChangePoint {
    /// On its surface, in the owner's space, metres.
    pub place: [f32; 3],
    /// Metres a second that it rises here.
    pub rise: f32,
    /// White water, 0 to 1.
    pub foam: f32,
    /// 1 where none of the volume's water is, 0 where it is.
    pub hole: f32,
    /// Whoever is under this height, in metres over the water at rest, is not in
    /// the water: a room lies under it. [`Self::NOT_DRY`] where none does.
    pub dry_under: f32,
    pub unused: f32,
}

impl ChangePoint {
    pub const NOT_DRY: f32 = -1000.0;
}
