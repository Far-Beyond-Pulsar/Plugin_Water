//! Where the breakers of a map of depths throw spray (`shaders/spray.wgsl`).
//!
//! The places are made with the breakers, beside the frames. Each comes from the
//! number of the point of the land that it is by, so a map that goes on with the
//! eye has the same ones. They lie block by block, and a frame draws the blocks
//! round the eye.

use std::ops::Range;

use crate::shoreline::SHORE_MAP_SIZE;

/// Points of the fields along a map's side.
const N: usize = SHORE_MAP_SIZE as usize;
/// Of those along a block's side.
const BLOCK: usize = 32;
const BLOCKS: usize = N / BLOCK;
/// Places by each point: three for two square metres of a map 1 km wide.
const BY_A_POINT: u64 = 6;
/// Places of one map at most. A coast with more has as many everywhere, fewer.
const MOST: usize = 150_000;
/// How deep it is where waves break, m.
const BREAKS: std::ops::RangeInclusive<f32> = 0.3..=10.0;

#[derive(Debug, Default)]
pub(crate) struct SprayPlaces {
    /// Points of the depths from the map's first along its two sides, and two
    /// numbers in 0..1.
    pub places: Vec<[f32; 4]>,
    /// Where each block begins in them, row by row, and where the last ends.
    begins: Vec<u32>,
}

impl SprayPlaces {
    /// Those over ground of this `elevation`, where the breakers' `fields` have
    /// some. The first point is number `first` of the land's, and `finer` of them
    /// lie from one point of the depths to the next.
    pub fn of(elevation: &[f32], fields: &[[f32; 4]], first: [i64; 2], finer: usize) -> Self {
        let breaks = |index: usize| {
            let [_, x, z, _] = fields[index];
            BREAKS.contains(&-elevation[index]) && x.hypot(z) > 0.05
        };
        let all = (0..N * N).filter(|index| breaks(*index)).count() * BY_A_POINT as usize;
        let keep = MOST as f64 / all.max(1) as f64;
        let mut made = Self::default();
        for block in 0..BLOCKS * BLOCKS {
            made.begins.push(made.places.len() as u32);
            let corner = [block % BLOCKS, block / BLOCKS].map(|at| at * BLOCK);
            for by in 0..BLOCK * BLOCK {
                let point = [corner[0] + by % BLOCK, corner[1] + by / BLOCK];
                if !breaks(point[1] * N + point[0]) {
                    continue;
                }
                let number = [0, 1].map(|k| first[k] + point[k] as i64);
                for which in 0..BY_A_POINT {
                    let mut chance = Chance::of(number, which);
                    if chance.next() >= keep {
                        continue;
                    }
                    let at =
                        point.map(|at| ((at as f64 + chance.next()) / finer as f64 - 0.5) as f32);
                    let [a, b] = [chance.next() as f32, chance.next() as f32];
                    made.places.push([at[0], at[1], a, b]);
                }
            }
        }
        made.begins.push(made.places.len() as u32);
        made
    }

    /// Those of the blocks that come within `reach` of `eye`, both in points of
    /// the depths.
    pub fn near(&self, eye: [f64; 2], reach: f64, finer: usize) -> Vec<Range<u32>> {
        let mut near: Vec<Range<u32>> = Vec::new();
        let wide = BLOCK as f64 / finer as f64;
        for (block, ends) in self.begins.windows(2).enumerate() {
            if ends[0] == ends[1] {
                continue;
            }
            let at = [block % BLOCKS, block / BLOCKS];
            let off = [0, 1].map(|k| {
                let begins = at[k] as f64 * wide - 0.5;
                (begins - eye[k]).max(eye[k] - begins - wide).max(0.0)
            });
            if off[0].hypot(off[1]) > reach {
                continue;
            }
            match near.last_mut() {
                Some(last) if last.end == ends[0] => last.end = ends[1],
                _ => near.push(ends[0]..ends[1]),
            }
        }
        near
    }
}

/// Numbers in 0..1 that a place always has (SplitMix64).
struct Chance(u64);

impl Chance {
    fn of(number: [i64; 2], which: u64) -> Self {
        let [x, z] = number.map(|at| at as u64);
        let mut chance = Self(x.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ z.rotate_left(32) ^ which);
        chance.0 = chance.word();
        chance
    }

    fn word(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mixed = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    fn next(&mut self) -> f64 {
        (self.word() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FINER: usize = 4;

    /// The places over a coast `x` = 0 of the land, 30 of its points to 10 m deep.
    fn places(first: [i64; 2]) -> SprayPlaces {
        let x = |index: usize| (index % N) as i64 + first[0];
        let elevation: Vec<f32> = (0..N * N).map(|index| -(x(index) as f32) / 3.0).collect();
        SprayPlaces::of(&elevation, &vec![[1.0, 1.0, 0.0, 1.0]; N * N], first, FINER)
    }

    /// Each place's own numbers, and where it is on the land, by its points.
    fn on_land(places: &SprayPlaces, first: [i64; 2]) -> Vec<([u32; 2], [f64; 2])> {
        let place = |at: &[f32; 4]| {
            let point = |k: usize| (f64::from(at[k]) + 0.5) * FINER as f64 + first[k] as f64;
            ([at[2].to_bits(), at[3].to_bits()], [point(0), point(1)])
        };
        let mut all: Vec<_> = places.places.iter().map(place).collect();
        all.sort_unstable_by_key(|(own, _)| *own);
        all
    }

    #[test]
    fn the_places_stay_on_the_land_as_the_map_goes_on() {
        let (was, is) = ([-256, -256], [-192, -256]);
        let [a, b] = [was, is].map(|first| on_land(&places(first), first));
        assert_eq!(a.len(), b.len());
        assert!(a.len() > 30 * N * 3 && a.len() <= MOST, "{}", a.len());
        for (a, b) in a.iter().zip(&b) {
            assert_eq!(a.0, b.0);
            assert!((a.1[0] - b.1[0]).abs() < 0.01 && (a.1[1] - b.1[1]).abs() < 0.01);
        }
    }

    #[test]
    fn only_the_blocks_round_the_eye_are_drawn() {
        let places = places([-256, -256]);
        // The coast is in the middle of the map: point 64 of the depths.
        let eye = [70.0, 64.0];
        let near = places.near(eye, 20.0, FINER);
        let drawn: u32 = near.iter().map(|near| near.end - near.start).sum();
        assert!(drawn > 0 && (drawn as usize) < places.places.len() / 2);
        for (index, at) in places.places.iter().enumerate() {
            let off = (f64::from(at[0]) - eye[0]).hypot(f64::from(at[1]) - eye[1]);
            if off < 20.0 {
                assert!(near.iter().any(|near| near.contains(&(index as u32))));
            }
        }
        assert!(places.near([-500.0, 0.0], 20.0, FINER).is_empty());
    }
}
