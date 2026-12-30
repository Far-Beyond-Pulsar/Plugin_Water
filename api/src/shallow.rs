//! What shallow ground leaves of the waves that come over it.
//!
//! A wave reaches about two thirds of its length down. Where the ground is nearer than
//! that it slows down, and loses to the ground: the measured law is that of
//! Kitaigorodskii (1975), as in the TMA spectrum (Bouws et al., 1985), which
//! long waves feel far out and short ones only at the beach. What is still too
//! high for the depth breaks: a sea on a beach is six tenths of it high
//! (Thornton & Guza, 1983).
//!
//! The renderer damps each band of its spectrum by it
//! (`shaders/water_surface_shared.wgsl`), and the game the height of the waves that
//! something floats on ([`kept`]).

/// What a mass falls with, m/s².
const GRAVITY: f64 = 9.81;

/// How high (significant height) a sea gets over a depth, as a share of it.
/// `WATER_BREAKS` in the shader.
pub const BREAKS: f64 = 0.6;

/// Waves of one origin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Waves {
    /// Their significant height in deep water, m.
    pub height: f64,
    /// Seconds from one to the next.
    pub period: f64,
}

/// The share of their height that waves of `period` (s) keep over ground that is
/// `depth` metres down, before they break. 0 on land.
pub fn felt(period: f64, depth: f64) -> f64 {
    let turns = std::f64::consts::TAU / period.max(1e-3);
    let far = turns * (depth.max(0.0) / GRAVITY).sqrt();
    let energy = if far <= 1.0 {
        0.5 * far * far
    } else {
        1.0 - 0.5 * (2.0 - far).max(0.0).powi(2)
    };
    energy.sqrt()
}

/// The share of their heights that waves of several origins, together on one
/// water, keep over ground `depth` metres down.
pub fn kept<const N: usize>(waves: [Waves; N], depth: f64) -> [f64; N] {
    let felt = waves.map(|waves| felt(waves.period, depth));
    let high = waves
        .iter()
        .zip(felt)
        .map(|(waves, felt)| waves.height * felt);
    let high = high.map(|height| height * height).sum::<f64>().sqrt();
    let breaks = (BREAKS * depth.max(0.0) / high.max(1e-9)).min(1.0);
    felt.map(|felt| felt * breaks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_waves_feel_the_ground_before_short_ones() {
        let (swell, chop) = (12.0, 4.0);
        // A swell is 225 m long, the chop 25 m: they reach 2/pi of that down.
        assert!(felt(swell, 144.0) > 0.999 && felt(chop, 16.0) > 0.999);
        assert!(felt(swell, 16.0) < 0.5);
        for period in [swell, chop] {
            let shares: Vec<_> = (0..200).map(|d| felt(period, f64::from(d))).collect();
            assert!(shares.is_sorted(), "{period}");
            assert_eq!(shares[0], 0.0);
            assert_eq!(felt(period, -3.0), 0.0);
        }
    }

    #[test]
    fn a_sea_is_never_higher_than_its_depth_lets_it() {
        let sea = [
            Waves {
                height: 5.0,
                period: 10.0,
            },
            Waves {
                height: 3.0,
                period: 14.0,
            },
        ];
        for depth in [0.1, 0.5, 1.0, 3.0, 8.0, 20.0, 200.0] {
            let [a, b] = kept(sea, depth);
            let high = (a * sea[0].height).hypot(b * sea[1].height);
            assert!(high <= BREAKS * depth + 1e-9, "{high} over {depth}");
        }
        assert_eq!(kept(sea, 200.0), [1.0, 1.0]);
        assert_eq!(kept(sea, -1.0), [0.0, 0.0]);
        // Ripples do not break anywhere but at the very edge.
        let pond = [Waves {
            height: 0.05,
            period: 1.0,
        }];
        assert!(kept(pond, 0.5)[0] > 0.9);
        assert_eq!(kept(pond, 1.0), [1.0]);
    }
}
