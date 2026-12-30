//! Where the sea's waves are, without a graphics card.
//!
//! The renderer makes the surface of the sea from a spectrum of waves
//! ([`crate::spectrum`], `ocean_init.wgsl` to `ocean_assemble.wgsl`). What floats, and a
//! server, need the same waves. [`Waves`] makes them from the same numbers in the same
//! way, but only those of the first two patches, which are longer than 2 m: the rest
//! are ripples. It makes the whole pattern at one moment and at the next, [`EVERY`]
//! seconds later, and only when somebody asks. Between the two it goes straight.

use std::f32::consts::{PI, TAU};
use std::sync::{Arc, Mutex, PoisonError};

use glam::{DVec2, Vec2, Vec3};

use crate::shallow::{felt, BREAKS};
use crate::spectrum::{
    spectrum_uniform, OceanSpectrum, SpectrumUniform, CASCADE_LENGTHS, GRAVITY, LOOP_SECONDS,
};

/// Patches that are made here.
const PATCHES: usize = 2;
/// Points along a side of a patch, and those that the renderer has.
const SIDE: usize = 128;
const STAGES: u32 = SIDE.trailing_zeros();
const DRAWN: i32 = 256;
/// The most waves along a side of a patch: those of a sixth of the next one's
/// length, and longer.
const MOST: i32 = 44;
/// Seconds from one moment to the next that is made.
pub const EVERY: f64 = 0.125;
const MOMENTS: u32 = (LOOP_SECONDS as f64 / EVERY) as u32;
/// Steps that find which point of the water has moved to a place.
const STEPS: usize = 4;
/// The surface tension of water over its density, as the shaders have it.
const TENSION: f32 = 7.4e-5;
/// The highest crest of a sea, in significant heights.
const CREST: f64 = 1.5;

/// One wave: twice its number along the sides of its patch, its two amplitudes
/// (forward and back), and its turns in [`LOOP_SECONDS`].
struct Wave {
    at: [i32; 2],
    way: Vec2,
    forth: Vec2,
    back: Vec2,
    turns: f64,
}

/// How far each point of the water is from where it is at rest: along the map's x,
/// up, and along its z.
struct Moment {
    index: u32,
    patches: [Box<[Vec3]>; PATCHES],
}

/// The waves of a spectrum.
pub struct Waves {
    spectrum: OceanSpectrum,
    waves: [Vec<Wave>; PATCHES],
    /// The two moments that were asked for last.
    made: Mutex<[Option<Arc<Moment>>; 2]>,
    peaks: [(f32, f32); 2],
    /// How often the waves of the second patch come.
    second: f32,
    /// How fast each patch's fade with the depth, 1/m.
    fades: [f64; PATCHES],
}

/// The waves at one time.
pub struct Now {
    moments: [Arc<Moment>; 2],
    /// How far it is from the first to the second.
    share: f32,
}

/// What the waves do at a place.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Moved {
    /// How high the surface is there over the water at rest, m.
    pub height: f64,
    /// How the water at the surface goes, m/s: along the map's x, up, and along its
    /// z.
    pub speed: Vec3,
}

/// `frame_hash2` of `frame_hash.wgsl`.
fn hash(input: [u32; 2]) -> [u32; 2] {
    const BY: u32 = 1_664_525;
    let [mut x, mut y] = input.map(|v| v.wrapping_mul(BY).wrapping_add(1_013_904_223));
    x = x.wrapping_add(y.wrapping_mul(BY));
    y = y.wrapping_add(x.wrapping_mul(BY));
    (x, y) = (x ^ (x >> 16), y ^ (y >> 16));
    x = x.wrapping_add(y.wrapping_mul(BY));
    y = y.wrapping_add(x.wrapping_mul(BY));
    [x ^ (x >> 16), y ^ (y >> 16)]
}

fn omega(k: f32) -> f32 {
    (GRAVITY * k + TENSION * k * k * k).sqrt()
}

/// `h0` of `ocean_init.wgsl`, and what it calls.
fn begins(told: &SpectrumUniform, patch: usize, at: [i32; 2]) -> Vec2 {
    let step = TAU / CASCADE_LENGTHS[patch];
    let k = Vec2::new(at[0] as f32, at[1] as f32) * step;
    let long = k.length();
    let least = if patch > 0 {
        told.cuts[patch - 1]
    } else {
        1e-4
    };
    if long < least || long > told.cuts[patch] {
        return Vec2::ZERO;
    }
    let often = omega(long);
    let slope = (GRAVITY + 3.0 * TENSION * long * long) / (2.0 * often);
    let way = k.y.atan2(k.x);
    let mut energy = 0.0;
    for (a, b) in told.spec_a.iter().zip(&told.spec_b) {
        if a[0] > 0.0 {
            let fade = (-b[3] * b[3] * long * long).exp();
            energy += jonswap(often, a, b) * directional(way, often, a, b) * fade;
        }
    }
    let id = at.map(|at| (at + DRAWN / 2) as u32);
    let patch = patch as u32;
    let [x, y] = hash([
        id[0].wrapping_add(patch * 7919).wrapping_add(told.seed),
        id[1].wrapping_add(patch * 104_729).wrapping_add(told.seed),
    ]);
    let far = (-2.0 * ((x as f32 + 1.0) / 4_294_967_296.0).ln()).sqrt();
    let chance = far * Vec2::from_angle(TAU * (y as f32 / 4_294_967_296.0));
    chance * (2.0 * energy * slope / long * step * step).sqrt()
}

fn jonswap(often: f32, a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let peak = b[1];
    let sigma: f32 = if often <= peak { 0.07 } else { 0.09 };
    let near = (-(often - peak).powi(2) / (2.0 * sigma * sigma * peak * peak)).exp();
    let past = peak / often;
    a[0] * b[0]
        * GRAVITY
        * GRAVITY
        * often.powi(-5)
        * (-1.25 * past.powi(4)).exp()
        * b[2].powf(near)
}

fn directional(way: f32, often: f32, a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x = often / b[1];
    let mut s = if x > 1.0 {
        9.77 * x.powf(-2.5)
    } else {
        6.97 * x.powi(5)
    };
    s += 16.0 * x.min(20.0).tanh() * a[3] * a[3];
    let turn = way - a[1];
    let whole = if s < 5.0 {
        (((-0.000564 * s + 0.00776) * s - 0.044) * s + 0.192) * s + 0.163
    } else {
        (((-4.80e-08 * s + 1.07e-05) * s - 9.53e-04) * s + 5.90e-02) * s + 3.93e-01
    };
    let narrow = whole * (0.5 * turn).cos().abs().powf(2.0 * s);
    let wide = 2.0 / PI * turn.cos().powi(2);
    wide + (narrow - wide) * a[2]
}

impl Waves {
    pub fn new(spectrum: OceanSpectrum) -> Self {
        let spectrum = spectrum.sanitized();
        let told = spectrum_uniform(spectrum);
        let waves = std::array::from_fn(|patch| {
            let all = (-MOST..=MOST).flat_map(|y| (-MOST..=MOST).map(move |x| [x, y]));
            let waves = all.filter_map(|at| {
                let forth = begins(&told, patch, at);
                let back = begins(&told, patch, at.map(|at| -at));
                if forth == Vec2::ZERO && back == Vec2::ZERO {
                    return None;
                }
                let k = Vec2::new(at[0] as f32, at[1] as f32);
                let long = k.length() * (TAU / CASCADE_LENGTHS[patch]);
                // A point's value is spread over its neighbours, which makes
                // short waves lower: they are as much higher here.
                let spread = |at: i32| {
                    let half = PI * at as f32 / SIDE as f32;
                    if at == 0 {
                        1.0
                    } else {
                        (half.sin() / half).powi(2)
                    }
                };
                let gain = 1.0 / (spread(at[0]) * spread(at[1]));
                Some(Wave {
                    at,
                    way: k.normalize(),
                    forth: forth * gain,
                    back: Vec2::new(back.x, -back.y) * gain,
                    turns: f64::from((omega(long) / (TAU / LOOP_SECONDS)).floor()),
                })
            });
            waves.collect()
        });
        let peaks = spectrum.peaks();
        let [second, ..] = spectrum.shorter_peaks();
        let energy = peaks.map(|(_, height)| f64::from(height).powi(2));
        let fade = |often: f32| f64::from(often).powi(2) / f64::from(GRAVITY);
        let longest = fade(peaks[0].0) * energy[0] + fade(peaks[1].0) * energy[1];
        Self {
            spectrum,
            waves,
            made: Mutex::default(),
            peaks,
            second,
            fades: [longest / (energy[0] + energy[1]).max(1e-12), fade(second)],
        }
    }

    pub fn spectrum(&self) -> &OceanSpectrum {
        &self.spectrum
    }

    /// Their significant height in deep water, m.
    pub fn height(&self) -> f64 {
        f64::from(self.peaks[0].1.hypot(self.peaks[1].1))
    }

    /// The highest that any gets over the water at rest, m.
    pub fn highest(&self) -> f64 {
        CREST * self.height()
    }

    /// The share that each patch keeps of its waves over ground `depth` metres down,
    /// for a water that has the share `calm` of them (`water_waves_kept`).
    pub fn kept(&self, depth: f64, calm: f64) -> [f64; PATCHES] {
        let whole = self.height();
        if whole <= 0.0 || calm <= 0.0 {
            return [0.0; PATCHES];
        }
        let period = |often: f32| std::f64::consts::TAU / f64::from(often);
        let high = self
            .peaks
            .map(|(often, height)| felt(period(often), depth) * f64::from(height));
        let high = high[0].hypot(high[1]);
        let breaks = (BREAKS * depth.max(0.0) / (high * calm).max(1e-6)).min(1.0);
        [
            breaks * high / whole,
            breaks * felt(period(self.second), depth),
        ]
        .map(|kept| kept * calm)
    }

    /// The share that is left of each patch's `depth` metres under the surface.
    pub fn fades(&self, depth: f64) -> [f64; PATCHES] {
        self.fades.map(|fades| (-fades * depth.max(0.0)).exp())
    }

    /// The waves `seconds` after the clock began.
    pub fn at(&self, seconds: f64) -> Now {
        let moment = (seconds / EVERY).rem_euclid(f64::from(MOMENTS));
        let first = (moment as u32).min(MOMENTS - 1);
        let mut made = self.made.lock().unwrap_or_else(PoisonError::into_inner);
        let moments = [first, (first + 1) % MOMENTS].map(|index| {
            let has = made.iter().flatten().find(|has| has.index == index);
            has.cloned().unwrap_or_else(|| Arc::new(self.make(index)))
        });
        *made = moments.clone().map(Some);
        Now {
            moments,
            share: (moment - f64::from(first)) as f32,
        }
    }

    fn make(&self, index: u32) -> Moment {
        let passed = f64::from(index) / f64::from(MOMENTS);
        // Both of a patch's ways along the map in one pattern of complex numbers, and
        // the heights of both patches in another.
        let mut along = [Pattern::new(), Pattern::new()];
        let mut heights = Pattern::new();
        for (patch, waves) in self.waves.iter().enumerate() {
            for wave in waves {
                let turn = (wave.turns * passed).fract() * std::f64::consts::TAU;
                let turn = Vec2::from_angle(turn as f32);
                let h = turn.rotate(wave.forth) + Vec2::new(turn.x, -turn.y).rotate(wave.back);
                let leans = Vec2::new(-h.y, h.x);
                let way = wave.way;
                along[patch].add(
                    wave.at,
                    leans * way.x + Vec2::new(-leans.y, leans.x) * way.y,
                );
                let of_height = if patch == 0 { h } else { Vec2::new(-h.y, h.x) };
                heights.add(wave.at, of_height);
            }
        }
        let heights = heights.sum();
        let lean = self.spectrum.choppiness;
        let mut along = along.map(Pattern::sum).into_iter();
        let patches = [&heights.re, &heights.im].map(|heights| {
            let along = along.next().expect("one for each patch");
            let points = along.re.iter().zip(&along.im).zip(heights);
            points
                .map(|((x, z), y)| Vec3::new(lean * x, *y, lean * z))
                .collect()
        });
        Moment { index, patches }
    }
}

impl Now {
    /// What the waves of each patch do at the place `at` of their map, where they keep
    /// the share `kept` of themselves.
    pub fn over(&self, at: DVec2, kept: [f64; PATCHES]) -> [Moved; PATCHES] {
        // From here on in `f32`, each patch from its own beginning.
        let starts = CASCADE_LENGTHS.map(|long| at.rem_euclid(DVec2::splat(long.into())).as_vec2());
        let kept = kept.map(|kept| kept as f32);
        let mut off = Vec2::ZERO;
        let mut moved = [Moved::default(); PATCHES];
        for _ in 0..=STEPS {
            let mut goes = Vec2::ZERO;
            for (patch, moved) in moved.iter_mut().enumerate() {
                let place = Place::of(starts[patch] - off, CASCADE_LENGTHS[patch]);
                let [from, to] = [0, 1].map(|moment| {
                    kept[patch] * place.of_points(&self.moments[moment].patches[patch])
                });
                let now = from.lerp(to, self.share);
                goes += Vec2::new(now.x, now.z);
                *moved = Moved {
                    height: now.y.into(),
                    speed: (to - from) / EVERY as f32,
                };
            }
            off = goes;
        }
        moved
    }
}

/// The four points round a place, and what each has of it.
struct Place {
    points: [usize; 4],
    shares: [f32; 4],
}

impl Place {
    fn of(at: Vec2, long: f32) -> Self {
        // The graphics card has a point's value half a point farther on.
        let at = (at / long - 0.5 / DRAWN as f32) * SIDE as f32;
        let first = at.floor();
        let part = at - first;
        let around = |at: f32| (at as i32).rem_euclid(SIDE as i32) as usize;
        let (x, z) = (around(first.x), around(first.y));
        let (x1, z1) = ((x + 1) % SIDE, (z + 1) % SIDE);
        let left = Vec2::ONE - part;
        Self {
            points: [z * SIDE + x, z * SIDE + x1, z1 * SIDE + x, z1 * SIDE + x1],
            shares: [
                left.x * left.y,
                part.x * left.y,
                left.x * part.y,
                part.x * part.y,
            ],
        }
    }

    fn of_points(&self, points: &[Vec3]) -> Vec3 {
        let four = self.points.iter().zip(self.shares);
        four.map(|(&at, share)| points[at] * share).sum()
    }
}

/// [`SIDE`] by [`SIDE`] complex numbers.
struct Pattern {
    re: Vec<f32>,
    im: Vec<f32>,
}

impl Pattern {
    fn new() -> Self {
        Self {
            re: vec![0.0; SIDE * SIDE],
            im: vec![0.0; SIDE * SIDE],
        }
    }

    fn add(&mut self, at: [i32; 2], h: Vec2) {
        let [x, y] = at.map(|at| at.rem_euclid(SIDE as i32) as usize);
        self.re[y * SIDE + x] += h.x;
        self.im[y * SIDE + x] += h.y;
    }

    /// The sum of all its waves at each point.
    fn sum(mut self) -> Self {
        for _ in 0..2 {
            self.sum_columns();
            self.turn_over();
        }
        self
    }

    /// An inverse FFT of every column, a whole row at a time.
    fn sum_columns(&mut self) {
        for row in 0..SIDE {
            let to = row.reverse_bits() >> (usize::BITS - STAGES);
            if row < to {
                for all in [&mut self.re, &mut self.im] {
                    let (before, after) = all.split_at_mut(to * SIDE);
                    before[row * SIDE..][..SIDE].swap_with_slice(&mut after[..SIDE]);
                }
            }
        }
        for stage in 0..STAGES {
            let half = 1 << stage;
            for first in (0..SIDE).step_by(2 * half) {
                for row in 0..half {
                    let turn = Vec2::from_angle(PI * row as f32 / half as f32);
                    let (a, b) = (first + row, first + row + half);
                    let (re, im) = (&mut self.re, &mut self.im);
                    let (re_a, re_b) = re.split_at_mut(b * SIDE);
                    let (im_a, im_b) = im.split_at_mut(b * SIDE);
                    let (re_a, re_b) = (&mut re_a[a * SIDE..][..SIDE], &mut re_b[..SIDE]);
                    let (im_a, im_b) = (&mut im_a[a * SIDE..][..SIDE], &mut im_b[..SIDE]);
                    for x in 0..SIDE {
                        let re = turn.x * re_b[x] - turn.y * im_b[x];
                        let im = turn.x * im_b[x] + turn.y * re_b[x];
                        (re_b[x], im_b[x]) = (re_a[x] - re, im_a[x] - im);
                        (re_a[x], im_a[x]) = (re_a[x] + re, im_a[x] + im);
                    }
                }
            }
        }
    }

    fn turn_over(&mut self) {
        for all in [&mut self.re, &mut self.im] {
            for y in 0..SIDE {
                for x in 0..y {
                    all.swap(y * SIDE + x, x * SIDE + y);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectrum::WaveTrain;

    fn height(now: &Now, at: DVec2) -> f64 {
        now.over(at, [1.0; 2])
            .iter()
            .map(|moved| moved.height)
            .sum()
    }

    fn storm() -> OceanSpectrum {
        let train = |height, period, toward_degrees| WaveTrain {
            height,
            period,
            toward_degrees,
        };
        OceanSpectrum {
            trains: Some([train(2.5, 8.0, 20.0), train(1.0, 12.0, 100.0)]),
            ..Default::default()
        }
    }

    /// Every wave by itself, where the graphics card has it.
    fn one_by_one(waves: &Waves, seconds: f64, at: Vec2) -> Vec3 {
        let mut all = Vec3::ZERO;
        for (patch, some) in waves.waves.iter().enumerate() {
            let long = CASCADE_LENGTHS[patch];
            let at = at - 0.5 * long / DRAWN as f32;
            for wave in some {
                let turn = (wave.turns * seconds / f64::from(LOOP_SECONDS)).fract();
                let turn = Vec2::from_angle((turn * std::f64::consts::TAU) as f32);
                let spread = |at: i32| {
                    let half = PI * at as f32 / SIDE as f32;
                    if at == 0 {
                        1.0
                    } else {
                        (half.sin() / half).powi(2)
                    }
                };
                let gain = spread(wave.at[0]) * spread(wave.at[1]);
                let h = turn.rotate(wave.forth) + Vec2::new(turn.x, -turn.y).rotate(wave.back);
                let k = Vec2::new(wave.at[0] as f32, wave.at[1] as f32) * (TAU / long);
                let h = Vec2::from_angle(k.dot(at)).rotate(h) * gain;
                let lean = waves.spectrum.choppiness;
                all += Vec3::new(-h.y * wave.way.x * lean, h.x, -h.y * wave.way.y * lean);
            }
        }
        all
    }

    #[test]
    fn the_surface_is_the_sum_of_its_waves() {
        for (spectrum, most) in [(storm(), 0.03), (OceanSpectrum::default(), 0.06)] {
            let waves = Waves::new(spectrum);
            let (mut off, mut count) = (0.0, 0);
            for i in 0..40 {
                let seconds = 17.0 + f64::from(i) * 1.37;
                let now = waves.at(seconds);
                let rest = Vec2::new(i as f32 * 31.7, i as f32 * -12.3);
                let is = one_by_one(&waves, seconds, rest);
                // Where that point of the water has come to.
                let place = rest + Vec2::new(is.x, is.z);
                let height = height(&now, place.as_dvec2());
                off += (height - f64::from(is.y)).powi(2);
                count += 1;
            }
            let off = (off / f64::from(count)).sqrt() / waves.height();
            println!(
                "off by {off:.4} of the waves' height, {:.2} m",
                waves.height()
            );
            assert!(off < most, "{off}");
        }
    }

    #[test]
    fn they_are_as_high_as_they_are_said_to_be() {
        for spectrum in [storm(), OceanSpectrum::default()] {
            let waves = Waves::new(spectrum);
            let mut squares = 0.0;
            for i in 0..16 {
                let now = waves.at(f64::from(i) * 18.7);
                for j in 0..500 {
                    let j = f64::from(j);
                    let y = height(&now, DVec2::new(j * 13.7, j * 7.1));
                    assert!(y.abs() < waves.highest(), "{y}");
                    squares += y * y;
                }
            }
            let whole = 4.0 * (squares / 8000.0).sqrt();
            println!("{whole:.2} m, should be {:.2} m", waves.height());
            assert!((whole / waves.height() - 1.0).abs() < 0.25);
        }
    }

    #[test]
    fn they_go_on_without_a_jump_and_begin_again() {
        let waves = Waves::new(storm());
        let at = DVec2::new(5.0e6 + 3.0, -70.0);
        let height = |seconds: f64| super::tests::height(&waves.at(seconds), at);
        for seconds in [0.0, 299.0, 12_345.0] {
            for i in 0..60 {
                let seconds = seconds + f64::from(i) / 30.0;
                let rose = height(seconds + 1.0 / 30.0) - height(seconds);
                assert!(rose.abs() < 0.12, "{rose} at {seconds}");
            }
        }
        assert!((height(3.0) - height(303.0)).abs() < 1e-6);
        // A patch repeats.
        let now = waves.at(3.0);
        let again = |long: f64, kept| {
            let there = now.over(at + DVec2::new(long, 0.0), kept);
            let here = now.over(at, kept);
            (there[0].height + there[1].height - here[0].height - here[1].height).abs()
        };
        assert!(again(600.0, [1.0, 0.0]) < 1e-3 && again(85.0, [0.0, 1.0]) < 1e-3);
    }

    #[test]
    fn a_calm_sea_and_the_waters_edge_are_flat() {
        let calm = WaveTrain {
            height: 0.0,
            period: 1.0,
            toward_degrees: 0.0,
        };
        let flat = Waves::new(OceanSpectrum {
            trains: Some([calm; 2]),
            ..Default::default()
        });
        assert_eq!(flat.kept(100.0, 1.0), [0.0; 2]);
        assert_eq!(
            flat.at(3.0).over(DVec2::ONE, [1.0; 2]),
            [Moved::default(); 2]
        );
        let waves = Waves::new(storm());
        assert_eq!(waves.kept(0.0, 1.0), [0.0; 2]);
        let quarter = waves.kept(300.0, 0.25);
        assert!(quarter.iter().all(|kept| (kept - 0.25).abs() < 1e-6));
        let [long, short] = waves.kept(8.0, 1.0);
        assert!(long < short && long > 0.1);
        assert!(waves.kept(1.0, 1.0)[0] * waves.height() <= 0.61);
        let [long, short] = waves.fades(10.0);
        assert!(short < 0.05 && long > 0.3 && waves.fades(-3.0) == [1.0; 2]);
    }

    #[test]
    #[ignore = "a timing"]
    fn how_long_they_take() {
        let begun = std::time::Instant::now();
        let waves = Waves::new(storm());
        println!("new: {:?}", begun.elapsed());
        let begun = std::time::Instant::now();
        for i in 0..80 {
            std::hint::black_box(waves.at(f64::from(i) * EVERY));
        }
        println!("a moment: {:?}", begun.elapsed() / 80);
        let now = waves.at(0.0);
        let begun = std::time::Instant::now();
        for i in 0..100_000 {
            std::hint::black_box(now.over(DVec2::splat(f64::from(i)), [1.0; 2]));
        }
        println!("a place: {:?}", begun.elapsed() / 100_000);
    }
}
