//! When the water's reflection capture renders, and about which plane: only
//! while a flat surface below the eye can be seen, mirrored about the first
//! such one, so a frame without one in view pays nothing for it. The capture
//! is a second view of the whole scene, so there is one: the surfaces at its
//! height sample it, those at other heights reflect the sky and the screen
//! (`water_reflects_capture`, `surface.wgsl`).
//!
//! The volumes are placed on the GPU (their owners' transforms, `scene_rows`),
//! so their bounds come back to the CPU by a non-blocking readback, two
//! frames late. Volumes rarely move; the test uses this frame's camera, so a
//! still volume is judged exactly the frame it enters the view. Until the
//! first rows come back the plane is unknown and nothing is captured.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use glam::{DVec3, Vec3};
use helio_core::gpu_cache::{PooledBuffer, ReadbackPool};

use crate::places::RoundWater;
use crate::reach::{self, Reach, ReachRow};
use crate::{GpuWaterVolume, MAX_SIM_VOLUMES};

const ROW_BYTES: u64 = std::mem::size_of::<GpuWaterVolume>() as u64;

/// A placed volume's world bounds.
#[derive(Clone, Copy, Debug)]
struct PlacedVolume {
    /// The source row it was placed from.
    source: u32,
    min: DVec3,
    max: DVec3,
    /// A lake or pool (clipped to its box); an ocean reaches the horizon.
    bounded: bool,
    /// The world height of its surface at rest.
    surface: f64,
}

impl PlacedVolume {
    /// Whether it may show inside `planes` (frame space, `origin` its world
    /// position).
    fn seen(&self, planes: &[[f32; 4]; 6], origin: DVec3) -> bool {
        if !self.bounded {
            return true;
        }
        let min = (self.min - origin).as_vec3();
        let max = (self.max - origin).as_vec3();
        reach::box_in_frustum(planes, min, max)
    }
}

/// A readback in flight: the buffer, whether it is mapped yet, whether it
/// was asked to map, and the frame origin its rows were placed at.
struct Pending {
    buffer: PooledBuffer,
    ready: Arc<AtomicBool>,
    mapping: bool,
    origin: DVec3,
}

/// The placed volumes' bounds, kept current by readback.
pub(super) struct WaterInView {
    readbacks: ReadbackPool,
    pending: Option<Pending>,
    volumes: Option<Vec<PlacedVolume>>,
    /// The same rows as what decides where the water can show
    /// ([`reach`]), and the frame origin they were placed at.
    reach_rows: Option<(DVec3, Vec<ReachRow>)>,
    /// Consecutive readbacks that agreed on `reach_rows`.
    reach_settled: u32,
}

impl WaterInView {
    pub(super) fn new() -> Self {
        Self {
            readbacks: ReadbackPool::new("Water Volume Bounds Readback"),
            pending: None,
            volumes: None,
            reach_rows: None,
            reach_settled: 0,
        }
    }

    /// The world height the capture mirrors about: a flat surface's,
    /// while one may be seen from the requesting view ([`mirrored_surface`]).
    /// `None` until the first rows come back: the plane is not known, and the
    /// surface reflects the sky for those frames. Records the next readback
    /// of the rows into `views`.
    pub(super) fn mirror_height(
        &mut self,
        views: &mut helio_core::ViewContext<'_>,
        rows: Option<helio_core::BufferHandle>,
        rounds: &[crate::RoundWater],
    ) -> Option<f64> {
        self.receive();
        let height = self.volumes.as_deref().and_then(|volumes| {
            let planes = helio_core::depth::frustum_planes(views.camera_data.view_proj);
            let eye = views.world_origin.y + f64::from(views.camera_data.position_near[1]);
            mirrored_surface(volumes, rounds, &planes, views.world_origin, eye)
        });
        self.request(views, rows);
        height
    }

    fn receive(&mut self) {
        let Some(pending) = self.pending.as_mut() else {
            return;
        };
        if !pending.mapping {
            // Its copy was submitted with the frame that recorded it.
            pending.buffer.map_read(Arc::clone(&pending.ready));
            pending.mapping = true;
            return;
        }
        if !pending.ready.load(Ordering::Acquire) {
            return;
        }
        let origin = pending.origin;
        let (volumes, reach_rows) = match pending.buffer.slice(..).get_mapped_range() {
            Ok(bytes) => {
                let whole = (bytes.len() as u64 / ROW_BYTES * ROW_BYTES) as usize;
                let rows = bytemuck::pod_collect_to_vec::<u8, GpuWaterVolume>(&bytes[..whole]);
                let rows = &rows[..rows.len().min(MAX_SIM_VOLUMES as usize)];
                (
                    rows.iter()
                        .filter_map(|row| placed(row, origin))
                        .collect::<Vec<_>>(),
                    rows.iter().filter_map(ReachRow::of).collect::<Vec<_>>(),
                )
            }
            // Unreadable: keep the last rows until a readback reads.
            Err(_) => {
                pending.buffer.unmap();
                self.pending = None;
                return;
            }
        };
        pending.buffer.unmap();
        self.pending = None;
        self.volumes = Some(volumes);
        let rows = Some((origin, reach_rows));
        self.reach_settled = if rows == self.reach_rows {
            self.reach_settled.saturating_add(1)
        } else {
            0
        };
        self.reach_rows = rows;
    }

    /// Whether every volume is known to read nothing of the spectrum
    /// ([`ReachRow::is_still`]).
    pub(super) fn still(&self) -> bool {
        matches!(&self.reach_rows, Some((_, rows)) if self.reach_settled >= 1
            && rows.iter().all(ReachRow::is_still))
    }

    /// What of the water can show in the view of `planes` at `origin`
    /// ([`reach::judge`]); everything until two readbacks of the volumes
    /// agree (nothing known yet, or a volume is moving). `margin_of` is the
    /// surface's displacement for a volume of the given wave amplitude.
    /// Without the round waters, `rounds`, but for the meshes: one reaches as
    /// far from its object whichever way is up.
    pub(super) fn reach(
        &self,
        rounds: &[RoundWater],
        planes: &[[f32; 4]; 6],
        origin: DVec3,
        eye: Vec3,
        margin_of: impl Fn(f32) -> f64,
    ) -> Reach {
        match &self.reach_rows {
            Some((row_origin, rows)) if self.reach_settled >= 1 => {
                let round = |row: &ReachRow| rounds.iter().any(|round| round.row == row.source);
                let judged = rows.iter().filter(|row| row.mesh || !round(row));
                let rows: Vec<ReachRow> = judged.copied().collect();
                reach::judge(&rows, *row_origin, planes, origin, eye, margin_of)
            }
            _ => Reach::ALL,
        }
    }

    fn request(
        &mut self,
        views: &mut helio_core::ViewContext<'_>,
        rows: Option<helio_core::BufferHandle>,
    ) {
        if self.pending.is_some() {
            return;
        }
        let Some(rows) = rows else {
            self.volumes = Some(Vec::new());
            // No rows yet: nothing is known when they appear (two frames on).
            self.reach_rows = None;
            self.reach_settled = 0;
            return;
        };
        let size = (ROW_BYTES * u64::from(MAX_SIM_VOLUMES)).min(rows.buffer.size());
        if size == 0 {
            return;
        }
        let buffer = self.readbacks.get(views.device, size);
        views
            .encoder()
            .copy_buffer_to_buffer(&rows.buffer, 0, &buffer, 0, size);
        self.pending = Some(Pending {
            buffer,
            ready: Arc::new(AtomicBool::new(false)),
            mapping: false,
            origin: views.world_origin,
        });
    }
}

/// The surface height of the first of `volumes` (in row order) that may be
/// seen from above: its rest height is below `eye_height` (both world).
/// Round water is no mirror: `rounds` says which it is.
fn mirrored_surface(
    volumes: &[PlacedVolume],
    rounds: &[RoundWater],
    planes: &[[f32; 4]; 6],
    origin: DVec3,
    eye_height: f64,
) -> Option<f64> {
    volumes
        .iter()
        .filter(|volume| !rounds.iter().any(|round| round.row == volume.source))
        .find(|volume| volume.surface < eye_height && volume.seen(planes, origin))
        .map(|volume| volume.surface)
}

/// A placed row's world bounds; `None` for an empty row (no extent) and for a
/// volume whose surface is a mesh (`world_phase.w`): the capture mirrors the
/// flat surface's plane, which a mesh surface does not reflect from.
fn placed(row: &GpuWaterVolume, origin: DVec3) -> Option<PlacedVolume> {
    if row.world_phase[3] > 0.5 {
        return None;
    }
    let min = DVec3::new(
        f64::from(row.bounds_min[0]),
        f64::from(row.bounds_min[1]),
        f64::from(row.bounds_min[2]),
    );
    let max = DVec3::new(
        f64::from(row.bounds_max[0]),
        f64::from(row.bounds_max[1]),
        f64::from(row.bounds_max[2]),
    );
    let extent = max - min;
    if !(extent.x > 1e-4 || extent.y > 1e-4 || extent.z > 1e-4) {
        return None;
    }
    Some(PlacedVolume {
        source: row.source_row(),
        min: min + origin,
        max: max + origin,
        bounded: row.world_phase[2] >= 0.5,
        surface: f64::from(row.bounds_max[3]) + origin.y,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn planes_looking_down_negative_z() -> [[f32; 4]; 6] {
        let view = glam::camera::rh::view::look_at_mat4(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let proj = helio_core::depth::perspective(1.0, 1.0, 0.1);
        helio_core::depth::frustum_planes((proj * view).to_cols_array())
    }

    fn pool(center: DVec3) -> PlacedVolume {
        PlacedVolume {
            min: center - DVec3::splat(5.0),
            max: center + DVec3::splat(5.0),
            bounded: true,
            surface: center.y,
            source: 0,
        }
    }

    #[test]
    fn the_capture_mirrors_about_the_drawn_volumes_own_surface() {
        let planes = planes_looking_down_negative_z();
        // A lake whose surface is far from the world's zero height, its row
        // placed at a rebased frame origin.
        let origin = DVec3::new(0.0, 1000.0, 0.0);
        let mut row = GpuWaterVolume::zeroed();
        row.bounds_min = [-5.0, -15.0, -55.0, 0.0];
        row.bounds_max = [5.0, -5.0, -45.0, -8.0];
        row.world_phase[2] = 1.0;
        let lake = placed(&row, origin).expect("placed");
        assert_eq!(
            mirrored_surface(&[lake], &[], &planes, origin, 1000.0),
            Some(992.0)
        );
    }

    #[test]
    fn the_first_flat_volume_seen_from_above_takes_the_capture() {
        let planes = planes_looking_down_negative_z();
        let ahead = pool(DVec3::new(0.0, -2.0, -50.0));
        let higher = pool(DVec3::new(0.0, 6.0, -50.0));
        let behind = pool(DVec3::new(0.0, -7.0, 50.0));
        let find =
            |volumes: &[PlacedVolume]| mirrored_surface(volumes, &[], &planes, DVec3::ZERO, 0.0);
        assert_eq!(find(&[ahead, behind]), Some(-2.0));
        // A volume out of view does not take the capture from one in view.
        assert_eq!(find(&[behind, ahead]), Some(-2.0));
        // Nor does one above the eye.
        assert_eq!(find(&[higher, ahead]), Some(-2.0));
        assert_eq!(find(&[behind]), None);
        assert_eq!(find(&[]), None);
    }

    #[test]
    fn a_pool_counts_only_inside_the_frustum_and_an_ocean_always() {
        let planes = planes_looking_down_negative_z();
        let origin = DVec3::new(1.0e7, 0.0, 0.0);
        let ahead = pool(origin + DVec3::new(0.0, 0.0, -50.0));
        let behind = pool(origin + DVec3::new(0.0, 0.0, 50.0));
        assert!(ahead.seen(&planes, origin));
        assert!(!behind.seen(&planes, origin));
        let ocean = PlacedVolume {
            bounded: false,
            ..behind
        };
        assert!(ocean.seen(&planes, origin));
    }

    #[test]
    fn empty_rows_are_no_volume() {
        assert!(placed(&GpuWaterVolume::zeroed(), DVec3::ZERO).is_none());
    }

    #[test]
    fn a_mesh_surface_asks_for_no_capture() {
        let mut row = GpuWaterVolume::zeroed();
        row.bounds_min = [-5.0, -5.0, -5.0, 0.0];
        row.bounds_max = [5.0, 5.0, 5.0, 0.0];
        assert!(placed(&row, DVec3::ZERO).is_some());
        row.world_phase[3] = 4.0;
        assert!(placed(&row, DVec3::ZERO).is_none());
    }

    use bytemuck::Zeroable;

    #[test]
    fn the_water_gate_opens_until_two_readbacks_agree_and_on_the_first_frame_back_in_view() {
        let planes = planes_looking_down_negative_z();
        let mut row = GpuWaterVolume::zeroed();
        row.bounds_min = [-5.0, -5.0, 45.0, 0.0];
        row.bounds_max = [5.0, 5.0, 55.0, 0.0];
        row.world_phase[2] = 1.0;
        let rows = vec![ReachRow::of(&row).unwrap()];
        let mut gate = WaterInView::new();
        let none = |_: f32| 0.0;
        // Nothing read back yet: everything runs.
        assert_eq!(
            gate.reach(&[], &planes, DVec3::ZERO, Vec3::ZERO, none),
            Reach::ALL
        );
        // One readback of a pool behind the camera: still unproven.
        gate.reach_rows = Some((DVec3::ZERO, rows.clone()));
        gate.reach_settled = 0;
        assert_eq!(
            gate.reach(&[], &planes, DVec3::ZERO, Vec3::ZERO, none),
            Reach::ALL
        );
        // Two agree: the pool is behind the view, nothing runs.
        gate.reach_settled = 1;
        assert!(
            !gate
                .reach(&[], &planes, DVec3::ZERO, Vec3::ZERO, none)
                .surface
        );
        // The camera turns to face it: the very next frame runs everything,
        // with the same rows (a still volume needs no new readback).
        let turned = glam::camera::rh::view::look_at_mat4(Vec3::ZERO, Vec3::Z, Vec3::Y);
        let proj = helio_core::depth::perspective(1.0, 1.0, 0.1);
        let facing = helio_core::depth::frustum_planes((proj * turned).to_cols_array());
        assert!(
            gate.reach(&[], &facing, DVec3::ZERO, Vec3::ZERO, none)
                .surface
        );
    }
}
