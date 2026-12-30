//! Where the waves break on the shores round the eye, for water that nobody
//! gave a shore map ([`crate::shoreline`]).
//!
//! A map of the water's depths ([`BedMap`]) tells all that a breaker needs: how
//! long a wave still runs to the coast, which way, and how high it gets on it
//! ([`Breakers::of`], made by the host beside the frames). The points of such a
//! map keep their places in the world while it goes on with the eye, and so does
//! what is made of them. What the breakers have that the depths do not tell is
//! here: the time they go by ([`Clock`]), and that they come and go slowly where
//! a map begins anew.
//!
//! The narrowest map tells the coast by the eye best, but not far. The next one is
//! wider and coarser, and the breakers of the two are one where they meet
//! (`surf_told` in `shaders/water_surf.wgsl`).

use std::ops::Range;
use std::sync::Arc;

use bytemuck::Zeroable;
use glam::{DVec2, DVec3};

use crate::beds::{BedMap, WaterBed, LEVELS, MOST_BEDS, SIDE};
use crate::ocean_fft::OceanSpectrum;
use crate::shoreline::{self, ShoreTexture, AUTHORED_LAYERS, SHORE_MAP_SIZE};
use crate::spray::SprayPlaces;

/// Seconds that breakers take to come or go where their map does.
const COMES: f32 = 1.5;
/// Seconds over which their period follows the sea's: a wave that is on its way
/// to the shore keeps its own.
const FOLLOWS: f32 = 20.0;
/// How often they come, radians a second at the most and least: every 2.5 to
/// 14 s.
const OFTEN: [f32; 2] = [0.45, 2.5];
/// How much more often those of the second train come than those of the first:
/// they are 0.61 of it long (`shore_wave`).
const SECOND: f64 = 1.280_368_799_328_159;
/// The phases begin again after so many waves, which nobody sees of one.
const WAVES: f64 = 1024.0;
/// The maps of a water that tell its breakers, the narrowest first
/// (`WATER_SURF_MAPS`). In the points of the widest a shore is one step.
pub const SURF_MAPS: usize = LEVELS - 1;
/// Metres between the points of the fields from which on they have no spray:
/// nobody sees a droplet so far off.
const NO_SPRAY: f64 = 4.0;

/// What the waves of one water do on the coasts of a map of its depths.
#[derive(Clone, Debug)]
pub struct Breakers {
    /// [`SHORE_MAP_SIZE`] points along each side of the map: seconds to the
    /// coast, the way there along the map's two (as long as the share of a
    /// breaker that there is), and how much higher a wave is there than in deep
    /// water.
    pub fields: Arc<[[f32; 4]]>,
    /// How many metres from where the land's own are counted the map begins.
    pub begins: [f64; 2],
    /// Maps with the same one lie on the same points.
    pub line: u64,
    /// Where they throw spray.
    pub(crate) spray: Arc<SprayPlaces>,
}

/// Points of the fields for each of the depths, along a side.
const FINER: usize = SHORE_MAP_SIZE as usize / SIDE;

impl Breakers {
    /// Those over a map of these depths, `cell` metres from point to point, that
    /// begins at `begins`. None where it has no coast.
    pub fn of(depths: &[f32], cell: f64, begins: [f64; 2], line: u64) -> Option<Self> {
        let is_land = |depth: &f32| *depth < 0.0;
        if depths.len() != SIDE * SIDE || !depths.iter().any(is_land) || depths.iter().all(is_land)
        {
            return None;
        }
        let point = cell / FINER as f64;
        let elevation = shoreline::finer(depths, SIDE);
        let fields = shoreline::breakers(&elevation, point as f32);
        let first = begins.map(|begins| (begins / point).round() as i64);
        let spray = if point < NO_SPRAY {
            SprayPlaces::of(&elevation, &fields, first, FINER)
        } else {
            SprayPlaces::default()
        };
        Some(Self {
            fields: fields.into(),
            begins,
            line,
            spray: Arc::new(spray),
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuSurf {
    /// x = the volume's source row + 1 (0: no more).
    of: [f32; 4],
    maps: [GpuSurfMap; SURF_MAPS],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuSurfMap {
    /// x = its layer in the shore fields, y = metres from one of its points to
    /// the next, z = what share of its breakers there is now (0: no map).
    of: [f32; 4],
    /// Where a place is in the map, as in [`WaterPlaces::beds`](crate::places).
    points: [[f32; 4]; 2],
    /// xy = where the eye is in it, zw = where it begins, m.
    about: [f32; 4],
}

/// What all breakers share: `WaterPlaces::surf_clock` in the shader.
pub(crate) type GpuClock = [[f32; 4]; 2];

struct Held {
    row: u32,
    maps: [Option<HeldMap>; SURF_MAPS],
    /// What the narrowest has, or had last.
    spray: Arc<SprayPlaces>,
}

struct HeldMap {
    map: BedMap,
    breakers: Breakers,
    share: f32,
}

/// The breakers of the frame's waters, and what they keep from one to the next.
#[derive(Default)]
pub(crate) struct Surf {
    held: Vec<Held>,
    /// What each layer of the shore fields past the authored has.
    layers: Vec<Option<Arc<[[f32; 4]]>>>,
    clock: Clock,
}

impl Surf {
    /// Goes on by `seconds`, sends what is new, and says where it lies from
    /// `origin`. True with it if the authored layers of `texture` were lost.
    pub fn prepare(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        texture: &mut ShoreTexture,
        beds: &[WaterBed],
        (origin, eye): (DVec3, DVec3),
        seconds: f32,
    ) -> ([GpuSurf; MOST_BEDS], bool) {
        self.go_on(beds, seconds);
        let layers = AUTHORED_LAYERS + (self.held.len() * SURF_MAPS) as u32;
        let is_new = texture.layers() < layers;
        if is_new {
            *texture = ShoreTexture::new(device, layers);
            self.layers.clear();
        }
        self.layers.resize(texture.layers() as usize, None);
        let mut told = [GpuSurf::zeroed(); MOST_BEDS];
        for (index, (held, told)) in self.held.iter().zip(&mut told).enumerate() {
            told.of[0] = held.row as f32 + 1.0;
            for (level, held) in held.maps.iter().enumerate() {
                let Some(held) = held else { continue };
                let layer = AUTHORED_LAYERS as usize + index * SURF_MAPS + level;
                let fields = &held.breakers.fields;
                let has = self.layers[layer].as_ref();
                if !has.is_some_and(|has| Arc::ptr_eq(has, fields)) {
                    texture.send(queue, layer as u32, fields);
                    self.layers[layer] = Some(fields.clone());
                }
                let map = &held.map;
                let at = map.point(eye);
                let [x, y] = held.breakers.begins;
                told.maps[level] = GpuSurfMap {
                    of: [
                        layer as f32,
                        (1.0 / map.ways[0].length()) as f32,
                        held.share,
                        0.0,
                    ],
                    points: map.rows(origin),
                    about: [at[0] as f32, at[1] as f32, x as f32, y as f32],
                };
            }
        }
        (told, is_new)
    }

    /// The spray of the waters that [`prepare`](Self::prepare) told of, in that
    /// order, and which of its places come within `reach` metres of `eye`.
    pub fn spray(
        &self,
        eye: DVec3,
        reach: f64,
    ) -> impl Iterator<Item = (&Arc<SprayPlaces>, Vec<Range<u32>>)> {
        self.held.iter().map(move |held| {
            let near = held.maps[0].as_ref().map_or_else(Vec::new, |narrowest| {
                let reach = reach * narrowest.map.ways[0].length();
                held.spray.near(narrowest.map.point(eye), reach, FINER)
            });
            (&held.spray, near)
        })
    }

    fn go_on(&mut self, beds: &[WaterBed], seconds: f32) {
        let step = seconds.max(0.0) / COMES;
        let beds = &beds[..beds.len().min(MOST_BEDS)];
        self.held
            .retain(|held| beds.iter().any(|bed| bed.row == held.row));
        for bed in beds {
            let known = self.held.iter().position(|held| held.row == bed.row);
            let index = known.unwrap_or_else(|| {
                self.held.push(Held {
                    row: bed.row,
                    maps: std::array::from_fn(|_| None),
                    spray: Arc::default(),
                });
                self.held.len() - 1
            });
            let held = &mut self.held[index];
            for (held, map) in held.maps.iter_mut().zip(&bed.maps) {
                HeldMap::go_on(held, map.as_ref(), step);
            }
            if let Some(narrowest) = &held.maps[0] {
                held.spray = narrowest.breakers.spray.clone();
            }
        }
        self.held
            .retain(|held| held.maps.iter().any(Option::is_some));
    }

    pub fn clock(&mut self, spectrum: &OceanSpectrum, seconds: f32) -> GpuClock {
        self.clock.go_on(spectrum, seconds)
    }
}

impl HeldMap {
    /// Goes on to what `now` has: at once where its points stay, else what was
    /// goes first.
    fn go_on(held: &mut Option<Self>, now: Option<&BedMap>, step: f32) {
        let points = (SHORE_MAP_SIZE * SHORE_MAP_SIZE) as usize;
        let now = now.and_then(|map| Some((map, map.breakers.as_ref()?)));
        let now = now.filter(|(_, breakers)| breakers.fields.len() == points);
        if let Some(its) = held {
            match now {
                Some((map, breakers)) if breakers.line == its.breakers.line => {
                    its.map = map.clone();
                    its.breakers = breakers.clone();
                    its.share = (its.share + step).min(1.0);
                }
                _ => its.share -= step,
            }
            if its.share > 0.0 {
                return;
            }
        }
        *held = now.map(|(map, breakers)| Self {
            map: map.clone(),
            breakers: breakers.clone(),
            share: step.clamp(1.0e-3, 1.0),
        });
    }
}

/// When the breakers come. Their period follows the sea's, so how far they have
/// come is counted, and is not a product with the time.
#[derive(Default)]
struct Clock {
    /// Radians a second.
    often: Option<f32>,
    phases: [f64; 2],
    seconds: f64,
}

impl Clock {
    fn go_on(&mut self, spectrum: &OceanSpectrum, seconds: f32) -> GpuClock {
        let trains = spectrum.trains_told();
        let energy = trains.map(|train| train.height * train.height);
        let all = energy[0] + energy[1];
        let step = seconds.max(0.0) * spectrum.time_scale.max(0.0);
        if all > 0.0 {
            let wanted = trains
                .iter()
                .zip(energy)
                .filter(|(_, energy)| *energy > 0.0);
            let wanted =
                wanted.map(|(train, energy)| energy * std::f32::consts::TAU / train.period);
            let wanted = wanted.sum::<f32>() / all;
            let wanted = wanted.clamp(OFTEN[0], OFTEN[1]);
            let often = self.often.get_or_insert(wanted);
            *often += (wanted - *often) * (1.0 - (-step / FOLLOWS).exp());
        }
        let often = self.often.unwrap_or(OFTEN[1]);
        let round = WAVES * std::f64::consts::TAU;
        for (phase, more) in self.phases.iter_mut().zip([1.0, SECOND]) {
            *phase = (*phase + f64::from(step * often) * more) % round;
        }
        self.seconds = (self.seconds + f64::from(step)) % 1.0e5;
        let toward: DVec2 = trains
            .iter()
            .zip(energy)
            .map(|(train, energy)| {
                let angle = f64::from(train.toward_degrees).to_radians();
                DVec2::from_angle(angle) * f64::from(energy)
            })
            .sum();
        let toward = toward.normalize_or_zero().as_vec2();
        [
            [
                often,
                self.phases[0] as f32,
                self.phases[1] as f32,
                self.seconds as f32,
            ],
            // Half as high as the sea is: from the rest to a crest.
            [toward.x, toward.y, 0.5 * all.sqrt(), 0.0],
        ]
    }
}

#[cfg(test)]
#[path = "surf_tests.rs"]
mod tests;
