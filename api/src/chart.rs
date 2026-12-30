//! How the sea's waves lie round a planet.
//!
//! The waves are one flat pattern that repeats, and a ball has no flat map. So the
//! sea of a planet has some fixed points, [`CELL`] apart, and at a place the pattern
//! lies as if it were rolled there from the nearest of them. Which one that is, and
//! so where each wave is, follows from the place alone: a server and all its players
//! find the same waves, wherever they came from.
//!
//! Halfway between two of the points the pattern is another from one step to the
//! next. And away from its point the pattern is a little wider than the water: over
//! 300 km of the Earth by less than a ten thousandth.

use glam::{DQuat, DVec2, DVec3};
use std::f64::consts::FRAC_PI_4;

/// About how far the points are from each other, m. A small planet has six.
pub const CELL: f64 = 300_000.0;
const MOST_ALONG: u32 = 63;

/// The map of the sea's waves round a place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chart {
    /// From the map's axes to the world's: y is up at the place.
    pub rotation: DQuat,
    /// Where on the waves the place is, m.
    pub waves: DVec2,
    /// Which of the fixed points the waves are rolled from. Two maps with the same
    /// one have each place at the same waves.
    pub of: u32,
}

/// The point whose waves the sea has toward `up`, and its number.
fn nearest_point(up: DVec3, radius: f64) -> (DVec3, u32) {
    // Squares on the sides of a cube, an odd number along each: +Y, where most
    // levels are, is in the middle of one.
    let along = (2.0 * FRAC_PI_4 * radius / CELL) as u32;
    let along = f64::from(along.min(MOST_ALONG - 1) | 1);
    let sizes = up.abs();
    // Which of them, and where its middle is.
    let middle = |across: f64, out: f64| {
        let at = (across / out).atan() / FRAC_PI_4;
        let square = ((at + 1.0) * 0.5 * along).floor().clamp(0.0, along - 1.0);
        let middle = (((square + 0.5) / along * 2.0 - 1.0) * FRAC_PI_4).tan();
        (square as u32, middle)
    };
    // The cube's side that `up` goes through, and the two ways along it.
    let side = if sizes.y >= sizes.x && sizes.y >= sizes.z {
        1
    } else if sizes.x >= sizes.z {
        0
    } else {
        2
    };
    let (one, two) = ((side + 1) % 3, (side + 2) % 3);
    let mut point = DVec3::ZERO;
    point[side] = up[side].signum();
    let (first, second);
    (first, point[one]) = middle(up[one], sizes[side]);
    (second, point[two]) = middle(up[two], sizes[side]);
    let number = 2 * side as u32 + u32::from(up[side] < 0.0);
    let number = (number * (MOST_ALONG + 1) + first) * (MOST_ALONG + 1) + second;
    (point.normalize(), number)
}

impl Chart {
    /// That of the sea of a planet with this `radius` at the place toward `up` (a
    /// unit vector) from its middle.
    pub fn of_sea(up: DVec3, radius: f64) -> Self {
        let (point, of) = nearest_point(up, radius);
        let begins = Self::laid(DQuat::from_rotation_arc(DVec3::Y, point));
        Self {
            of,
            rotation: (DQuat::from_rotation_arc(point, up) * begins.rotation).normalize(),
            waves: begins.waves_at(up, radius),
        }
    }

    /// That of a lake: its own middle, which is upright as `rotation` says.
    pub fn laid(rotation: DQuat) -> Self {
        Self {
            rotation,
            waves: DVec2::ZERO,
            of: 0,
        }
    }

    /// Where on the waves the place toward `up` is.
    pub fn waves_at(&self, up: DVec3, radius: f64) -> DVec2 {
        let to = self.rotation.inverse() * up;
        let across = DVec2::new(to.x, to.z);
        let sine = across.length();
        // (Where it is right across the planet, any way there will do.)
        self.waves + across / sine.max(f64::MIN_POSITIVE) * radius * sine.atan2(to.y)
    }

    /// Which way from the planet's middle the place at `waves` is.
    pub fn up_at(&self, waves: DVec2, radius: f64) -> DVec3 {
        let across = waves - self.waves;
        let (sine, cosine) = (across.length() / radius).sin_cos();
        let way = across.normalize_or_zero() * sine;
        self.rotation * DVec3::new(way.x, cosine, way.y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EARTH: f64 = 6.371e6;
    const RADII: [f64; 4] = [2_000.0, 6.0e5, 1.7e6, EARTH];

    fn ways() -> impl Iterator<Item = DVec3> {
        (0..500).map(|i| {
            let y = 1.0 - 2.0 * (f64::from(i) + 0.5) / 500.0;
            let turn = f64::from(i) * 2.399_963;
            let side = (1.0 - y * y).sqrt();
            DVec3::new(side * turn.cos(), y, side * turn.sin())
        })
    }

    #[test]
    fn it_is_upright_at_its_place_and_leads_back() {
        for radius in RADII {
            for up in ways().chain([DVec3::Y, DVec3::NEG_Y, DVec3::X]) {
                let chart = Chart::of_sea(up, radius);
                assert!((chart.rotation * DVec3::Y).distance(up) < 1e-9);
                assert!(chart.waves.is_finite() && chart.rotation.is_normalized());
                let waves = chart.waves + DVec2::new(30.0, -70.0);
                let there = chart.up_at(waves, radius);
                assert!(chart.waves_at(there, radius).distance(waves) < 1e-5);
            }
        }
    }

    #[test]
    fn a_level_on_top_of_its_planet_is_in_the_middle_of_a_cell() {
        for radius in RADII {
            let up = DVec3::new(1e-4, 1.0, 2e-4).normalize();
            assert_eq!(nearest_point(up, radius).0, DVec3::Y);
        }
    }

    /// Two players a hundred metres apart see the same wave at a place.
    #[test]
    fn neighbours_have_the_same_waves() {
        for (radius, off) in [(2_000.0, 20.0), (6.0e5, 3.0), (EARTH, 0.05)] {
            let (mut farthest, mut borders) = (0.0f64, 0);
            for up in ways() {
                let near = DQuat::from_axis_angle(up.any_orthonormal_vector(), 100.0 / radius) * up;
                if nearest_point(up, radius) != nearest_point(near, radius) {
                    borders += 1;
                    continue;
                }
                let [one, other] = [up, near].map(|up| Chart::of_sea(up, radius));
                let apart = one.waves_at(near, radius).distance(other.waves);
                farthest = farthest.max(apart);
            }
            println!("{radius}: {farthest} m, {borders} on a border");
            assert!(farthest < off, "{radius}: {farthest}");
            assert!(borders < 60);
        }
    }
}
