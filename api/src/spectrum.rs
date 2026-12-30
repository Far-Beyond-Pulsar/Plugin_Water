//! The spectrum of the sea's waves: how high and how long they are and which way
//! they go, for the graphics card that draws them (`ocean_init.wgsl`) and for
//! whoever needs them without one ([`crate::waves`]).

use std::f32::consts::PI;

pub const CASCADE_COUNT: usize = 4;
/// The patches that the waves repeat in, m: each has those that are too short
/// for the one before.
pub const CASCADE_LENGTHS: [f32; CASCADE_COUNT] = [600.0, 85.0, 12.0, 2.1];
/// The waves begin again after so many seconds.
pub const LOOP_SECONDS: f32 = 300.0;
pub(crate) const GRAVITY: f32 = 9.81;

/// Waves of one origin: about how high and how long, and which way they go.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WaveTrain {
    /// Their significant height, m: four standard deviations of the surface,
    /// which is what a sailor calls their height. The highest of a thousand is
    /// nearly twice as high. 0: there are none.
    pub height: f32,
    /// Seconds between two crests where the most of their energy is.
    pub period: f32,
    /// Which way they go on the water's map, degrees from its x towards its z.
    pub toward_degrees: f32,
}

impl WaveTrain {
    /// Whether nobody would tell them apart.
    pub fn looks_like(&self, other: &Self) -> bool {
        const SHARE: f32 = 0.005;
        const DEGREES: f32 = 0.5;
        let near = |a: f32, b: f32| (a - b).abs() <= SHARE * a.max(b);
        let turned = (self.toward_degrees - other.toward_degrees + 540.0).rem_euclid(360.0) - 180.0;
        near(self.height, other.height)
            && (self.height == 0.0 || near(self.period, other.period) && turned.abs() <= DEGREES)
    }
}

/// Ultra-Water's authored ocean spectrum. Values are kept at the reference
/// defaults; scene-level controls can be added without changing the solver.
#[derive(Clone, Copy, Debug)]
pub struct OceanSpectrum {
    pub wind_speed: f32,
    pub wind_direction_degrees: f32,
    pub fetch_km: f32,
    pub spread_blend: f32,
    pub wind_swell: f32,
    pub gamma: f32,
    pub short_waves_fade: f32,
    pub capillary_fade: f32,
    pub wave_scale: f32,
    pub swell_scale: f32,
    pub swell_wind_speed: f32,
    pub swell_direction_degrees: f32,
    pub swell_fetch_km: f32,
    pub swell_swell: f32,
    pub choppiness: f32,
    pub foam_recovery: f32,
    pub time_scale: f32,
    pub seed: u32,
    /// The waves of the wind that blows and the swell of those before it, in
    /// place of the winds and scales above.
    pub trains: Option<[WaveTrain; 2]>,
}

impl Default for OceanSpectrum {
    fn default() -> Self {
        Self {
            wind_speed: 9.0,
            wind_direction_degrees: 20.0,
            fetch_km: 120.0,
            spread_blend: 0.85,
            wind_swell: 0.25,
            gamma: 3.3,
            short_waves_fade: 0.04,
            capillary_fade: 0.08,
            wave_scale: 1.0,
            swell_scale: 0.7,
            swell_wind_speed: 7.0,
            swell_direction_degrees: -15.0,
            swell_fetch_km: 900.0,
            swell_swell: 1.0,
            choppiness: 0.85,
            foam_recovery: 0.7,
            time_scale: 1.0,
            seed: 1337,
            trains: None,
        }
    }
}

impl OceanSpectrum {
    /// Without what no sea can have.
    pub fn sanitized(mut self) -> Self {
        fn finite(value: f32, fallback: f32) -> f32 {
            if value.is_finite() {
                value
            } else {
                fallback
            }
        }
        let defaults = Self::default();
        self.wind_speed = finite(self.wind_speed, defaults.wind_speed).max(0.1);
        self.wind_direction_degrees =
            finite(self.wind_direction_degrees, defaults.wind_direction_degrees).rem_euclid(360.0);
        self.fetch_km = finite(self.fetch_km, defaults.fetch_km).max(0.01);
        self.spread_blend = finite(self.spread_blend, defaults.spread_blend).clamp(0.0, 1.0);
        self.wind_swell = finite(self.wind_swell, defaults.wind_swell).clamp(0.0, 2.0);
        self.gamma = finite(self.gamma, defaults.gamma).max(1.0);
        self.short_waves_fade = finite(self.short_waves_fade, defaults.short_waves_fade).max(0.0);
        self.capillary_fade = finite(self.capillary_fade, defaults.capillary_fade).max(0.0);
        self.wave_scale = finite(self.wave_scale, defaults.wave_scale).max(0.0);
        self.swell_scale = finite(self.swell_scale, defaults.swell_scale).max(0.0);
        self.swell_wind_speed = finite(self.swell_wind_speed, defaults.swell_wind_speed).max(0.1);
        self.swell_direction_degrees = finite(
            self.swell_direction_degrees,
            defaults.swell_direction_degrees,
        )
        .rem_euclid(360.0);
        self.swell_fetch_km = finite(self.swell_fetch_km, defaults.swell_fetch_km).max(0.01);
        self.swell_swell = finite(self.swell_swell, defaults.swell_swell).clamp(0.0, 2.0);
        self.choppiness = finite(self.choppiness, defaults.choppiness).max(0.0);
        self.foam_recovery = finite(self.foam_recovery, defaults.foam_recovery).max(0.0);
        self.time_scale = finite(self.time_scale, defaults.time_scale).max(0.0);
        self.trains = self.trains.map(|trains| {
            trains.map(|train| WaveTrain {
                height: finite(train.height, 0.0).max(0.0),
                period: finite(train.period, 1.0).max(0.1),
                toward_degrees: finite(train.toward_degrees, 0.0),
            })
        });
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SpectrumUniform {
    pub spec_a: [[f32; 4]; 2],
    pub spec_b: [[f32; 4]; 2],
    pub lengths: [f32; 4],
    pub cuts: [f32; 4],
    pub capillary_fade: f32,
    pub seed: u32,
    pub _pad: [u32; 2],
}

/// How many times the energy of the spectrum that `ocean_init.wgsl` is given the
/// waves have that it makes of it: it draws both parts of a wave's height with
/// a deviation of 1, from twice the spectrum, for the wave and for its mirror.
const ENERGY_OF_A_WAVE: f32 = 8.0;

/// The energy of a JONSWAP spectrum (m²) with this `gamma`, over
/// `alpha g² / peak⁴`.
fn jonswap_energy(gamma: f32) -> f32 {
    const STEP: f32 = 0.02;
    // Over the frequency in peaks: below half of one there is nothing.
    (0..500)
        .map(|i| {
            let w = 0.5 + (i as f32 + 0.5) * STEP;
            let sigma = if w <= 1.0 { 0.07 } else { 0.09 };
            let near = (-(w - 1.0).powi(2) / (2.0 * sigma * sigma)).exp();
            w.powi(-5) * (-1.25 * w.powi(-4)).exp() * gamma.powf(near) * STEP
        })
        .sum()
}

impl OceanSpectrum {
    /// The peak (radians a second) and the significant height (m) of the waves
    /// of the wind and of the swell, on deep water.
    pub fn peaks(&self) -> [(f32, f32); 2] {
        if let Some(trains) = self.trains {
            return trains.map(|train| (2.0 * PI / train.period, train.height));
        }
        let told = spectrum_uniform(*self);
        std::array::from_fn(|i| {
            let ([scale, _, spread_blend, _], [alpha, peak, gamma, _]) =
                (told.spec_a[i], told.spec_b[i]);
            // (`trains` the other way round.)
            let spread = spread_blend + 2.0 * (1.0 - spread_blend);
            let energy = alpha * GRAVITY * GRAVITY / peak.powi(4) * jonswap_energy(gamma);
            let height = 4.0 * (ENERGY_OF_A_WAVE * spread * scale * energy).sqrt();
            (peak, height)
        })
    }

    /// The waves of the wind and of the swell, whichever way they are given.
    pub fn trains_told(&self) -> [WaveTrain; 2] {
        self.trains.unwrap_or_else(|| {
            let peaks = self.peaks();
            // Such waves go against the direction that they are given.
            let from = [self.wind_direction_degrees, self.swell_direction_degrees];
            std::array::from_fn(|i| WaveTrain {
                height: peaks[i].1,
                period: 2.0 * PI / peaks[i].0,
                toward_degrees: from[i] + 180.0,
            })
        })
    }
}

impl OceanSpectrum {
    /// Where the second to the last of the patches have most of their waves,
    /// radians a second.
    pub fn shorter_peaks(&self) -> [f32; CASCADE_COUNT - 1] {
        let [wind, _] = self.peaks();
        std::array::from_fn(|before| {
            // The length that divides it from the one before (`ocean_init.wgsl`).
            let length = CASCADE_LENGTHS[before + 1] / 6.0;
            let begins = (std::f32::consts::TAU / length * GRAVITY).sqrt();
            // Past its peak a wind's energy falls with the fifth power of the
            // frequency: half of what is over one is within 2^(1/4) of it.
            (2.0f32.powf(0.25) * begins).max(wind.0)
        })
    }
}

/// What `ocean_init.wgsl` is told of it.
pub fn spectrum_uniform(p: OceanSpectrum) -> SpectrumUniform {
    fn jonswap_params(wind_speed: f32, fetch_km: f32) -> (f32, f32) {
        let fetch = fetch_km * 1000.0;
        let alpha = 0.076 * ((GRAVITY * fetch) / (wind_speed * wind_speed)).powf(-0.22);
        let peak = 22.0 * ((wind_speed * fetch) / (GRAVITY * GRAVITY)).powf(-0.33);
        (alpha, peak)
    }
    let (alpha, peak) = jonswap_params(p.wind_speed, p.fetch_km);
    let (swell_alpha, swell_peak) = jonswap_params(p.swell_wind_speed, p.swell_fetch_km);
    let to_radians = PI / 180.0;
    if let Some([wind, swell]) = p.trains {
        let of = |train: WaveTrain, spread_blend: f32, swell: f32| {
            let peak = 2.0 * PI / train.period;
            let spread = spread_blend + 2.0 * (1.0 - spread_blend);
            let energy = (train.height / 4.0).powi(2) / (ENERGY_OF_A_WAVE * spread);
            let alpha = energy * peak.powi(4) / (GRAVITY * GRAVITY * jonswap_energy(p.gamma));
            // A wave of the spectrum goes against its own direction.
            let from = train.toward_degrees * to_radians + PI;
            (
                [
                    f32::from(u8::from(train.height > 0.0)),
                    from,
                    spread_blend,
                    swell,
                ],
                [alpha, peak, p.gamma, p.short_waves_fade],
            )
        };
        let (wind_a, wind_b) = of(wind, p.spread_blend, p.wind_swell);
        let (swell_a, swell_b) = of(swell, 1.0, p.swell_swell);
        return SpectrumUniform {
            spec_a: [wind_a, swell_a],
            spec_b: [wind_b, swell_b],
            ..spectrum_uniform(OceanSpectrum { trains: None, ..p })
        };
    }
    SpectrumUniform {
        spec_a: [
            [
                p.wave_scale,
                p.wind_direction_degrees * to_radians,
                p.spread_blend,
                p.wind_swell,
            ],
            [
                p.swell_scale * p.wave_scale,
                p.swell_direction_degrees * to_radians,
                1.0,
                p.swell_swell,
            ],
        ],
        spec_b: [
            [alpha, peak, p.gamma, p.short_waves_fade],
            [swell_alpha, swell_peak, p.gamma, p.short_waves_fade],
        ],
        lengths: CASCADE_LENGTHS,
        cuts: [
            2.0 * PI / CASCADE_LENGTHS[1] * 6.0,
            2.0 * PI / CASCADE_LENGTHS[2] * 6.0,
            2.0 * PI / CASCADE_LENGTHS[3] * 6.0,
            0.0,
        ],
        capillary_fade: p.capillary_fade,
        seed: p.seed,
        _pad: [0; 2],
    }
}
