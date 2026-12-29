//! Where the water can show: whether the ocean spectrum, the surface draw, the
//! caustics and the underwater medium can reach this frame's image. With no
//! surface, medium or spray in reach, the pass records no screen-space work
//! at all (not even the copy of the scene it draws over).
//!
//! Each of them is output only: the spectrum is a pure function of the loop
//! phase (which advances on the CPU every frame, drawn or not), the caustics
//! tile is cleared and redrawn from it, and the surface draw adds pixels over
//! the frame. A frame whose view cannot see any water therefore changes
//! nothing by skipping them; the test is whether the view's frustum meets
//! the region each can reach, per placed volume:
//!
//! - a flat volume with no sides (an ocean) reaches everywhere;
//! - a flat volume clipped to its box reaches that box and the surface above
//!   and below it, by the most the waves can displace it ([`displacement_reach`]);
//!   its caustics reach only the receivers inside the box, below the surface;
//! - a volume whose surface is a mesh reaches a sphere about its owner, of the
//!   radius the component published in its row (`fog_params.z`, see
//!   [`MESH_REACH_WORD`]); the mesh is placed by where that is and is not
//!   displaced. A row that published none (a host that writes rows itself)
//!   reaches everywhere.
//!
//! Round water ([`crate::places`]) that is no mesh is judged by what its host
//! says of it, not by its row.
//!
//! The rows come back to the CPU by the non-blocking readback of
//! [`crate::capture_schedule::WaterInView`], so they are two frames old: the
//! gate only closes once two consecutive readbacks agree, and a volume that
//! is being moved keeps the water running until it rests.

use glam::{DVec3, Vec3};

use crate::ocean_fft::OceanSpectrum;
use crate::GpuWaterVolume;

/// The word of a volume row (`fog_params.z`, otherwise padding that no shader
/// reads) where a mesh surface's component publishes its reach: the farthest
/// any vertex lies from the owner, in metres. Zero: not published.
pub const MESH_REACH_WORD: usize = 2;

/// Metres added to every box and sphere: the frustum planes are in `f32`
/// and the camera jitters by a fraction of a pixel.
pub(crate) const SLACK: f64 = 1.0;

/// Pierson-Moskowitz significant wave height per square metre-per-second of
/// wind, for a fully developed sea (`Hs = 0.0246 U^2`).
const SIGNIFICANT_HEIGHT_PER_WIND_SQUARED: f32 = 0.0246;

/// The tallest crest of a sea in significant heights (2 covers the highest
/// of thousands of waves; the mean of the highest is 1.86).
const CREST_IN_SIGNIFICANT_HEIGHTS: f32 = 2.0;

/// Metres the shoreline swash and a wake or drop's ripples lift or sink the
/// surface beyond the spectrum: the interaction field is clamped to the
/// volume's own wave amplitude (added separately), and the swash to a few
/// metres.
const SWASH: f32 = 4.0;

/// The farthest, in metres, the spectrum and the volume's local fields can
/// move the surface from its rest plane, in any direction: the vertical
/// crest of the wind sea and the swell (each `2 * 0.0246 U^2` scaled by its
/// authored scale, or their own height where they are given as they are) and the choppy horizontal shift on top of it, the
/// volume's wave amplitude and the swash.
pub fn displacement_reach(spectrum: &OceanSpectrum, wave_amplitude: f32) -> f64 {
    let sea = |speed: f32, scale: f32| {
        CREST_IN_SIGNIFICANT_HEIGHTS * SIGNIFICANT_HEIGHT_PER_WIND_SQUARED * speed * speed * scale
    };
    let heights = match spectrum.trains {
        // Waves of two origins add up as their energies do.
        Some([wind, swell]) => CREST_IN_SIGNIFICANT_HEIGHTS * wind.height.hypot(swell.height),
        None => {
            sea(spectrum.wind_speed, spectrum.wave_scale)
                + sea(spectrum.swell_wind_speed, spectrum.swell_scale)
        }
    };
    f64::from(heights * (1.0 + spectrum.choppiness) + 2.0 * wave_amplitude.abs() + SWASH)
}

/// What the surface asks of the waves (`WaterPlaces::waves`): how far they lean
/// over where they are the wind's, or 0, and how high above its rest the water
/// runs up a shore: the highest of a few dozen waves.
pub fn waves(spectrum: &OceanSpectrum) -> [f32; 2] {
    /// The same of the authored sea.
    const AUTHORED: f32 = 1.5;
    match spectrum.trains {
        Some([wind, swell]) => [spectrum.choppiness, wind.height.hypot(swell.height)],
        None => [0.0, AUTHORED],
    }
}

/// What of a placed volume's row decides where it can show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReachRow {
    /// The source row it was placed from.
    pub source: u32,
    min: [f32; 3],
    max: [f32; 3],
    /// The surface's height, frame-relative.
    surface: f32,
    bounded: bool,
    pub(crate) mesh: bool,
    mesh_reach: f32,
    caustics: bool,
    wave_amplitude: f32,
}

impl ReachRow {
    /// The row's reach inputs; `None` for an unplaced row (no extent).
    pub fn of(row: &GpuWaterVolume) -> Option<Self> {
        let live = (0..3).any(|i| row.bounds_max[i] - row.bounds_min[i] > 1e-4);
        live.then(|| Self {
            source: row.source_row(),
            min: [row.bounds_min[0], row.bounds_min[1], row.bounds_min[2]],
            max: [row.bounds_max[0], row.bounds_max[1], row.bounds_max[2]],
            surface: row.bounds_max[3],
            bounded: row.shape[2] >= 0.5,
            mesh: row.shape[3] > 0.5,
            mesh_reach: row.fog_params[MESH_REACH_WORD],
            caustics: row.caustics_params[0] > 0.5,
            wave_amplitude: row.wave_params[0],
        })
    }
}

impl ReachRow {
    /// Whether this water reads nothing of the spectrum: no waves (every
    /// spectrum sample is scaled by the amplitude), no mesh surface (a river's
    /// ripples are not), no caustics (their slopes are not).
    pub fn is_still(&self) -> bool {
        self.wave_amplitude == 0.0 && !self.mesh && !self.caustics
    }
}

/// Which of the water's outputs can reach the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reach {
    /// The spectrum, and the surface draw.
    pub surface: bool,
    /// The caustics tiles.
    pub caustics: bool,
    /// The underwater medium and its shafts: the eye may be inside a volume
    /// (both are pass-throughs everywhere else).
    pub underwater: bool,
    /// Caustics may show on what is not seen through a surface: the floor of
    /// a tank, through its side.
    pub aside: bool,
}

impl Reach {
    /// Everything: nothing is known, or the water is everywhere.
    pub const ALL: Self = Self {
        surface: true,
        caustics: true,
        underwater: true,
        aside: true,
    };
    /// No water, or none that shows.
    pub const NONE: Self = Self {
        surface: false,
        caustics: false,
        underwater: false,
        aside: false,
    };

    pub fn or(self, other: Self) -> Self {
        Self {
            surface: self.surface || other.surface,
            caustics: self.caustics || other.caustics,
            underwater: self.underwater || other.underwater,
            aside: self.aside || other.aside,
        }
    }
}

/// Whether a box (frame space) may show inside `planes`.
pub fn box_in_frustum(planes: &[[f32; 4]; 6], min: Vec3, max: Vec3) -> bool {
    planes.iter().all(|plane| {
        let normal = Vec3::new(plane[0], plane[1], plane[2]);
        let farthest = Vec3::select(normal.cmpge(Vec3::ZERO), max, min);
        normal.dot(farthest) + plane[3] >= 0.0
    })
}

pub(crate) fn sphere_in_frustum(planes: &[[f32; 4]; 6], center: Vec3, radius: f32) -> bool {
    planes
        .iter()
        .all(|plane| Vec3::new(plane[0], plane[1], plane[2]).dot(center) + plane[3] >= -radius)
}

/// What of the water can show in a view of `planes` (frame space; `origin`
/// the frame's world position, which the rows were placed at: `row_origin`)
/// from `eye` (frame space). `margin_of` is the surface's displacement
/// ([`displacement_reach`], taken at the authored spectrum and the volume's
/// amplitude).
pub fn judge(
    rows: &[ReachRow],
    row_origin: DVec3,
    planes: &[[f32; 4]; 6],
    origin: DVec3,
    eye: Vec3,
    margin_of: impl Fn(f32) -> f64,
) -> Reach {
    // Rows are frame-relative to `row_origin`; the view is to `origin`.
    let shift = (row_origin - origin).as_vec3();
    let slack = SLACK as f32;
    let mut reach = Reach::NONE;
    for row in rows {
        let min = Vec3::from(row.min) + shift;
        let max = Vec3::from(row.max) + shift;
        let surface = row.surface + shift.y;
        if row.mesh {
            // A mesh surface holds no medium an eye can be in
            // (`water_volume_contains`), so it never makes `underwater`.
            if row.mesh_reach <= 0.0 {
                reach.surface = true;
                reach.caustics = true;
                reach.aside = true;
                continue;
            }
            let center = 0.5 * (min + max);
            if sphere_in_frustum(planes, center, row.mesh_reach + slack) {
                reach.surface = true;
                reach.caustics |= row.caustics;
                reach.aside |= row.caustics;
            }
            continue;
        }
        let m = margin_of(row.wave_amplitude) as f32 + slack;
        // The underwater shaders' containment test, with the displaced
        // surface bounded by the margin.
        let covered = !row.bounded
            || (eye.x >= min.x - slack
                && eye.x <= max.x + slack
                && eye.z >= min.z - slack
                && eye.z <= max.z + slack
                && eye.y >= min.y - slack);
        reach.underwater |= covered && eye.y <= surface + m;
        if !row.bounded {
            reach.surface = true;
            reach.caustics = true;
            continue;
        }
        let low = min.y.min(surface - m);
        let high = max.y.max(surface + m);
        let near = box_in_frustum(
            planes,
            Vec3::new(min.x - m, low, min.z - m),
            Vec3::new(max.x + m, high, max.z + m),
        );
        reach.surface |= near;
        if near && row.caustics {
            reach.aside = true;
            // Receivers are the points of the box under the surface.
            reach.caustics |= box_in_frustum(
                planes,
                Vec3::new(min.x - slack, min.y - slack, min.z - slack),
                Vec3::new(max.x + slack, surface + m, max.z + slack),
            );
        }
    }
    reach
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    /// A 90 degree frustum at the origin looking down -Z.
    fn planes() -> [[f32; 4]; 6] {
        let view = glam::camera::rh::view::look_at_mat4(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let proj = helio_core::depth::perspective(1.0, 1.0, 0.1);
        helio_core::depth::frustum_planes((proj * view).to_cols_array())
    }

    fn pool_row(center: Vec3, half: f32) -> GpuWaterVolume {
        let mut row = GpuWaterVolume::zeroed();
        row.bounds_min = [center.x - half, center.y - 2.0, center.z - half, 0.0];
        row.bounds_max = [center.x + half, center.y + 2.0, center.z + half, center.y];
        row.shape[2] = 1.0;
        row.caustics_params[0] = 1.0;
        row
    }

    fn river_row(center: Vec3, reach: f32) -> GpuWaterVolume {
        let mut row = pool_row(center, 1.0);
        row.shape[3] = 3.0;
        row.fog_params[MESH_REACH_WORD] = reach;
        row
    }

    fn judged(rows: &[GpuWaterVolume], margin: f64) -> Reach {
        let rows: Vec<ReachRow> = rows.iter().filter_map(ReachRow::of).collect();
        judge(
            &rows,
            DVec3::ZERO,
            &planes(),
            DVec3::ZERO,
            Vec3::ZERO,
            |_| margin,
        )
    }

    #[test]
    fn only_flat_water_without_caustics_or_a_mesh_reads_no_spectrum() {
        let still = |row: &GpuWaterVolume| ReachRow::of(row).expect("placed").is_still();
        let mut flat = pool_row(Vec3::ZERO, 1.0);
        flat.caustics_params[0] = 0.0;
        flat.wave_params[0] = 0.0;
        assert!(still(&flat));
        let mut waved = flat;
        waved.wave_params[0] = 0.1;
        assert!(!still(&waved));
        let mut lit = flat;
        lit.caustics_params[0] = 1.0;
        assert!(!still(&lit));
        let mut mesh = river_row(Vec3::ZERO, 1.0);
        mesh.caustics_params[0] = 0.0;
        mesh.wave_params[0] = 0.0;
        assert!(!still(&mesh));
    }

    const NONE: Reach = Reach::NONE;

    /// Seen from outside: surface and caustics, which its sides may show too,
    /// and no medium around the eye.
    const SEEN: Reach = Reach {
        surface: true,
        caustics: true,
        underwater: false,
        aside: true,
    };

    #[test]
    fn a_pool_in_view_reaches_both_and_one_behind_the_camera_neither() {
        let ahead = pool_row(Vec3::new(0.0, 0.0, -40.0), 5.0);
        let behind = pool_row(Vec3::new(0.0, 0.0, 40.0), 5.0);
        assert_eq!(judged(&[ahead], 0.0), SEEN);
        assert_eq!(judged(&[behind], 0.0), NONE);
        assert_eq!(judged(&[], 0.0), NONE, "no volume: nothing can show");
    }

    #[test]
    fn the_margin_keeps_a_pool_just_outside_the_view_whose_waves_reach_in() {
        // A pool 12 m beyond the left edge at 12 m ahead: the frustum's edge
        // there is 12 m left of the axis, the pool's near side 6 m beyond it.
        let beside = pool_row(Vec3::new(-18.0, 0.0, -12.0), 2.0);
        assert_eq!(judged(&[beside], 0.0), NONE);
        assert!(
            judged(&[beside], 8.0).surface,
            "its waves can displace into view"
        );
    }

    #[test]
    fn caustics_reach_only_receivers_inside_the_box() {
        // Above the box the surface can show (waves) but no receiver is
        // there, so the caustics are skipped while the surface is not.
        let high = pool_row(Vec3::new(0.0, 30.0, -20.0), 5.0);
        let reach = judged(&[high], 10.0);
        assert!(reach.surface);
        assert!(!reach.caustics, "the box lies above the view's top edge");
        let mut off = pool_row(Vec3::new(0.0, 0.0, -20.0), 5.0);
        off.caustics_params[0] = 0.0;
        let reach = judged(&[off], 10.0);
        assert!(
            reach.surface && !reach.caustics,
            "a volume without caustics casts none"
        );
    }

    #[test]
    fn an_ocean_reaches_everywhere_and_a_river_by_its_published_reach() {
        let mut ocean = pool_row(Vec3::new(0.0, 0.0, 400.0), 5.0);
        ocean.shape[2] = 0.0;
        // An ocean has no sides to look in through.
        let aside = false;
        let everywhere = Reach {
            aside,
            ..Reach::ALL
        };
        assert_eq!(judged(&[ocean], 0.0), everywhere);

        let behind = river_row(Vec3::new(0.0, 0.0, 100.0), 30.0);
        assert_eq!(judged(&[behind], 0.0), NONE);
        // The same river with a reach that spans back to the camera shows.
        let long = river_row(Vec3::new(0.0, 0.0, 100.0), 150.0);
        assert!(judged(&[long], 0.0).surface);
        // A river that published no reach is everywhere (nothing is known).
        let unknown = river_row(Vec3::new(0.0, 0.0, 100.0), 0.0);
        assert_eq!(judged(&[unknown], 0.0), SEEN);
    }

    #[test]
    fn the_medium_is_only_around_an_eye_under_a_volume() {
        // An ocean below the eye's margin: seen, but the eye is out of it.
        let mut below = pool_row(Vec3::new(0.0, -50.0, 0.0), 5.0);
        below.shape[2] = 0.0;
        let aside = false;
        assert_eq!(judged(&[below], 0.0), Reach { aside, ..SEEN });
        // A pool around the eye.
        let around = pool_row(Vec3::ZERO, 5.0);
        assert!(judged(&[around], 0.0).underwater);
        // A river's mesh never holds the eye.
        assert!(!judged(&[river_row(Vec3::ZERO, 30.0)], 0.0).underwater);
    }

    #[test]
    fn a_camera_inside_a_pool_sees_it_below_the_surface() {
        // The eye 20 m under the surface, looking at the pool's wall.
        let mut deep = pool_row(Vec3::ZERO, 50.0);
        deep.bounds_min[1] = -60.0;
        deep.bounds_max[1] = 10.0;
        deep.bounds_max[3] = 0.0;
        let reach = judged(&[deep], 0.0);
        assert!(reach.surface && reach.caustics);
    }

    #[test]
    fn one_volume_in_view_is_enough_and_the_rows_are_read_across_a_rebase() {
        let behind = pool_row(Vec3::new(0.0, 0.0, 40.0), 5.0);
        let ahead = pool_row(Vec3::new(0.0, 0.0, -40.0), 5.0);
        assert_eq!(judged(&[behind, ahead], 0.0), SEEN);
        // Rows placed at one origin, the view at another 1000 m on: the same
        // pool is 1000 m behind the camera's frame.
        let rows: Vec<ReachRow> = [ahead].iter().filter_map(ReachRow::of).collect();
        let moved = judge(
            &rows,
            DVec3::ZERO,
            &planes(),
            DVec3::new(0.0, 0.0, -1000.0),
            Vec3::ZERO,
            |_| 0.0,
        );
        assert_eq!(moved, NONE);
    }

    /// The eye's containment at each face of a bounded pool (10 m wide, 4 m
    /// deep, surface at its middle), with a 2 m wave margin and the slack on top.
    #[test]
    fn the_medium_ends_at_the_margin_on_every_side_of_a_pool() {
        let rows: Vec<ReachRow> = [pool_row(Vec3::ZERO, 5.0)]
            .iter()
            .filter_map(ReachRow::of)
            .collect();
        let under =
            |eye: Vec3| judge(&rows, DVec3::ZERO, &planes(), DVec3::ZERO, eye, |_| 2.0).underwater;
        // Above: surface 0, margin 2 + slack 1.
        assert!(under(Vec3::new(0.0, 2.9, 0.0)));
        assert!(!under(Vec3::new(0.0, 3.1, 0.0)));
        // Below the floor at -2, and past the sides at 5: the slack only.
        assert!(under(Vec3::new(0.0, -2.9, 0.0)));
        assert!(!under(Vec3::new(0.0, -3.1, 0.0)));
        for axis in [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z] {
            assert!(under(axis * 5.9), "inside the slack along {axis}");
            assert!(!under(axis * 6.1), "outside along {axis}");
        }
    }

    #[test]
    fn a_mesh_surface_shows_once_its_reach_crosses_into_the_view() {
        // 10 m behind the camera: the near plane is 10.1 m from the centre.
        let at = |reach: f32| judged(&[river_row(Vec3::new(0.0, 0.0, 10.0), reach)], 0.0).surface;
        assert!(!at(8.0), "8 m and the slack stop short");
        assert!(at(10.0), "10 m and the slack cross");
    }

    #[test]
    fn a_row_with_no_extent_reaches_nothing() {
        let row = GpuWaterVolume::zeroed();
        assert_eq!(ReachRow::of(&row), None);
        assert_eq!(judged(&[row], 8.0), NONE);
    }

    #[test]
    fn displacement_reach_grows_with_the_wind_and_the_choppiness() {
        let calm = OceanSpectrum {
            wind_speed: 5.0,
            ..OceanSpectrum::default()
        };
        let storm = OceanSpectrum {
            wind_speed: 25.0,
            ..OceanSpectrum::default()
        };
        assert!(displacement_reach(&storm, 0.0) > 4.0 * displacement_reach(&calm, 0.0));
        let flat = OceanSpectrum {
            choppiness: 0.0,
            ..OceanSpectrum::default()
        };
        assert!(
            displacement_reach(&OceanSpectrum::default(), 0.0) > displacement_reach(&flat, 0.0)
        );
    }
}
