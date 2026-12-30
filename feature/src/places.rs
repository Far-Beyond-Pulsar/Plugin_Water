//! Where the waters lie: flat over the world, or round a planet's centre
//! (`shaders/water_place.wgsl`).
//!
//! A volume's row says how its water looks; the host's
//! [`ROUND_WATERS`] say which of the rows are round, in `f64`. Each frame gets
//! one buffer with, for every one of those, a flat map of its surface: laid
//! from the point under the eye, so that near the eye it is exact, and the
//! phase of the waves on it.
//!
//! No flat map fits a whole planet, so this one goes along with the eye
//! ([`Rolled`]): it rolls over the water as a sheet of paper would over a ball,
//! and the waves stay where they are. Coming back another way finds them
//! turned, which nobody can tell of a sea.

use glam::{DQuat, DVec2, DVec3};
use helio_core::graph::ports::{Buffer, Contract, Layout};
use wgpu::util::DeviceExt;

use crate::beds::{GpuBed, MOST_BEDS};
use crate::changes::{Mapped, MOST_WATERS};
use crate::ocean_fft::{WaveTrain, CASCADE_LENGTHS};
use crate::reach::Reach;
use crate::surf::{GpuClock, GpuSurf};
use crate::MAX_SIM_VOLUMES;

/// The snippet every shader takes the waters' places from
/// (`//!use water_place`).
pub const WATER_PLACE_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use water_place", "../shaders/water_place.wgsl");

/// The buffer of [`WaterPlaces`], for the passes that light what is under the
/// water. Without one, every water is flat ([`PLACES_BYTES`]).
pub(crate) const PLACES: Contract<Buffer> = Contract::buffer(
    "water_places",
    Layout {
        id: "helio.water.places",
        stride: PLACES_BYTES,
    },
);

/// The round waters of the frame, published by the host. A volume whose row
/// none of them names is flat.
pub const ROUND_WATERS: helio_core::PayloadContract<Vec<RoundWater>> =
    helio_core::PayloadContract::new("helio.water.rounds");

/// Water on a planet: its sea, a lake, or what a mesh shows of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundWater {
    /// The volume's source row: its component's entity index.
    pub row: u32,
    pub centre: DVec3,
    /// From the centre to the water at rest.
    pub radius: f64,
    /// How far below and above the water at rest the volume goes.
    pub below: f64,
    pub above: f64,
    pub extent: Extent,
    /// The volume's wave amplitude.
    pub waves: f32,
    pub caustics: bool,
}

/// How much of the planet it covers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Extent {
    /// All of it.
    Sea,
    Lake(Lake),
    /// Its volume's surface is a mesh, upright on the planet: this takes it
    /// from upright at the origin to its place, as [`Lake::rotation`] does.
    Mesh(DQuat),
}

/// Where on the planet a lake is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lake {
    /// From upright at the origin to the lake's place: its up is the way out
    /// there.
    pub rotation: DQuat,
    /// Half its size along its own x and z.
    pub half: DVec2,
}

/// The frame's waves, published by the host where it reckons them (from its
/// weather). Without them the sea is the authored spectrum's. The fields are
/// one for all the waters: these are the highest of them, and each volume's
/// amplitude says what share of them it has.
pub const WATER_WAVES: helio_core::PayloadContract<WaterWaves> =
    helio_core::PayloadContract::new("helio.water.waves");

/// The waves of one water.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterWaves {
    /// Its volume's source row: which map they go over.
    pub row: u32,
    /// Those of the wind that blows, and the swell of the winds before it.
    pub wind: WavesOf,
    pub swell: WavesOf,
}

/// Waves of one origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WavesOf {
    /// Significant height, m, and seconds from one to the next.
    pub height: f32,
    pub period: f32,
    /// Which way they go, in the world.
    pub toward: DVec3,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuRound {
    x: [f32; 4],
    up: [f32; 4],
    z: [f32; 4],
    start: [f32; 4],
    phase: [[f32; 4]; 2],
    size: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuPlaces {
    patches: [[f32; 4]; CASCADE_LENGTHS.len()],
    rounds: [GpuRound; MAX_SIM_VOLUMES as usize],
    changes: [[f32; 4]; MOST_WATERS],
    waves: [f32; 4],
    sea: [[f32; 4]; 2],
    beds: [GpuBed; MOST_BEDS],
    surf: [GpuSurf; MOST_BEDS],
    surf_clock: GpuClock,
}

/// Bytes of the buffer the snippet's `ocean_phase` is bound to. Zeroed, every
/// volume is flat, and nothing was done to any.
pub const PLACES_BYTES: u64 = std::mem::size_of::<GpuPlaces>() as u64;

/// Where in it `ocean_phase.waves` is.
#[cfg(test)]
pub(crate) const WAVES_AT: usize = std::mem::offset_of!(GpuPlaces, waves);

/// A sea's map.
#[derive(Clone, Copy, Debug)]
struct Rolled {
    row: u32,
    /// From the map's axes to the world's.
    rotation: DQuat,
    /// Where on the waves the map begins, metres.
    waves: DVec2,
}

/// The map moves on when the eye is this far from where it begins, metres, or
/// this share of the radius: near enough for `f32`, and no farther than a map
/// of a ball stays true.
const ROLLS_AFTER: f64 = 64.0;
const ROLLS_AFTER_SHARE: f64 = 0.01;

/// How far from under it an eye in the water sees the surface, metres.
const SEEN_FROM_BELOW: f64 = 20_000.0;

impl Rolled {
    fn at(row: u32, up: DVec3) -> Self {
        Self {
            row,
            rotation: DQuat::from_rotation_arc(DVec3::Y, up),
            waves: DVec2::ZERO,
        }
    }

    /// Rolls the map of water with this radius on until it begins under `up`.
    fn roll(&mut self, up: DVec3, radius: f64) {
        let to = self.rotation.inverse() * up;
        let across = DVec2::new(to.x, to.z);
        let sine = across.length();
        let far = radius * sine.atan2(to.y);
        if far < ROLLS_AFTER.min(ROLLS_AFTER_SHARE * radius) {
            return;
        }
        // (Where the eye is right across the planet, any way there will do.)
        self.waves += across / sine.max(f64::MIN_POSITIVE) * far;
        let was = self.rotation * DVec3::Y;
        self.rotation = (DQuat::from_rotation_arc(was, up) * self.rotation).normalize();
    }
}

/// How far along the water the farthest of it lies that an eye `height` above
/// it sees, waves of `waves` metres included.
fn horizon(radius: f64, height: f64, waves: f64) -> f64 {
    let to_horizon = |height: f64| (radius / (radius + height.max(0.0))).acos();
    let seen = radius * (to_horizon(height) + to_horizon(waves));
    let in_waves = height < waves;
    seen.max(if in_waves { SEEN_FROM_BELOW } else { 0.0 })
        .min(0.999 * std::f64::consts::PI * radius)
}

/// The frame's places, and what they keep from one to the next.
pub(crate) struct WaterPlaces {
    buffer: wgpu::Buffer,
    seas: Vec<Rolled>,
}

/// The view the places are for: the frame's world origin, and the eye in the
/// world.
#[derive(Clone, Copy)]
pub(crate) struct From {
    pub origin: DVec3,
    pub eye: DVec3,
}

/// What the frame's waves meet at the shores.
pub(crate) struct Shores {
    /// What they feel of a depth ([`beds::sea`](crate::beds::sea)), and how deep
    /// the waters are.
    pub sea: [[f32; 4]; 2],
    pub beds: [GpuBed; MOST_BEDS],
    /// Where they break, and when.
    pub surf: [GpuSurf; MOST_BEDS],
    pub surf_clock: GpuClock,
}

impl WaterPlaces {
    pub fn new(device: &wgpu::Device) -> Self {
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Water Places"),
            contents: bytemuck::bytes_of(&<GpuPlaces as bytemuck::Zeroable>::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            buffer,
            seas: Vec::new(),
        }
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Writes the frame's places, and where the maps lie of the waters something
    /// was done to (`changed`). `margin_of` is how far the waves move the
    /// surface of a volume with the given amplitude, and `waves` what
    /// [`reach::waves`](crate::reach::waves) says of them.
    pub fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        rounds: &[RoundWater],
        changed: &[Mapped],
        from: From,
        (margin_of, waves): (impl Fn(f32) -> f64, [f32; 2]),
        shores: Shores,
    ) {
        let mut places = self.places(rounds, changed, from, margin_of);
        places.waves[..2].copy_from_slice(&waves);
        (places.sea, places.beds) = (shores.sea, shores.beds);
        (places.surf, places.surf_clock) = (shores.surf, shores.surf_clock);
        queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(&places));
    }

    fn places(
        &mut self,
        rounds: &[RoundWater],
        changed: &[Mapped],
        from: From,
        margin_of: impl Fn(f32) -> f64,
    ) -> GpuPlaces {
        let mut places: GpuPlaces = bytemuck::Zeroable::zeroed();
        // The waves' fields repeat, each at its own length: the world's origin
        // is reduced to that in `f64`, so no rebase moves a wave.
        for (patch, length) in places.patches.iter_mut().zip(CASCADE_LENGTHS) {
            let [x, z] = phase(DVec2::new(from.origin.x, from.origin.z), length);
            *patch = [x, z, 0.0, 0.0];
        }
        self.seas
            .retain(|sea| rounds.iter().any(|round| round.row == sea.row));
        for (gpu, round) in places.rounds.iter_mut().zip(rounds) {
            *gpu = self.round(round, from, margin_of(round.waves));
        }
        for (gpu, mapped) in places.changes.iter_mut().zip(changed) {
            let round = rounds.iter().position(|round| round.row == mapped.row);
            let gpu_round = round.and_then(|index| places.rounds.get(index));
            let middle = match gpu_round {
                Some(round) => self.changes_about(round, mapped.row, from),
                // Flat water's map is the frame's own.
                None => {
                    let flat = |place: DVec3| DVec2::new(place.x, place.z);
                    crate::changes::about(flat(from.eye - from.origin), flat(from.origin))
                }
            };
            *gpu = [
                mapped.row as f32 + 1.0,
                mapped.layer as f32,
                middle.x as f32,
                middle.y as f32,
            ];
        }
        places
    }

    /// `waves` as they go over the map of their water.
    pub fn trains(&self, waves: &WaterWaves, rounds: &[RoundWater]) -> [WaveTrain; 2] {
        let map = match rounds.iter().find(|round| round.row == waves.row) {
            None => DQuat::IDENTITY,
            Some(round) => match round.extent {
                Extent::Lake(lake) => lake.rotation,
                Extent::Mesh(rotation) => rotation,
                Extent::Sea => {
                    let sea = self.seas.iter().find(|sea| sea.row == waves.row);
                    sea.map_or(DQuat::IDENTITY, |sea| sea.rotation)
                }
            },
        };
        [waves.wind, waves.swell].map(|waves| {
            let on_map = map.inverse() * waves.toward;
            WaveTrain {
                height: waves.height,
                period: waves.period,
                toward_degrees: on_map.z.atan2(on_map.x).to_degrees() as f32,
            }
        })
    }

    /// Where the maps of what was done to a round water lie on its own map.
    fn changes_about(&self, round: &GpuRound, row: u32, from: From) -> DVec2 {
        let axis = |axis: [f32; 4]| DVec3::new(axis[0].into(), axis[1].into(), axis[2].into());
        let [x, up, z] = [round.x, round.up, round.z].map(axis);
        let radius = 1.0 / f64::from(round.up[3]);
        let middle = axis(round.start) - up * radius;
        let out = from.eye - from.origin - middle;
        // (`water_at` in `water_place.wgsl`.)
        let across = DVec2::new(out.dot(x), out.dot(z));
        let far = across.length();
        let eye = across / far.max(f64::MIN_POSITIVE) * radius * far.atan2(out.dot(up));
        let begins = self.seas.iter().find(|sea| sea.row == row);
        crate::changes::about(eye, begins.map_or(DVec2::ZERO, |sea| sea.waves))
    }

    fn round(&mut self, round: &RoundWater, from: From, waves: f64) -> GpuRound {
        let out = from.eye - round.centre;
        let up = out.try_normalize().unwrap_or(DVec3::Y);
        let (rotation, begins, half, reach) = match round.extent {
            Extent::Lake(lake) => (lake.rotation, DVec2::ZERO, lake.half, 0.0),
            Extent::Mesh(rotation) => (rotation, DVec2::ZERO, DVec2::ZERO, 0.0),
            Extent::Sea => {
                let sea = match self.seas.iter_mut().find(|sea| sea.row == round.row) {
                    Some(sea) => sea,
                    None => {
                        self.seas.push(Rolled::at(round.row, up));
                        self.seas.last_mut().expect("just added")
                    }
                };
                sea.roll(up, round.radius);
                let height = out.length() - round.radius;
                let reach = horizon(round.radius, height, waves);
                (sea.rotation, sea.waves, DVec2::ZERO, reach)
            }
        };
        let axis = |axis: DVec3, w: f64| (rotation * axis).as_vec3().extend(w as f32).to_array();
        let start = round.centre + rotation * DVec3::Y * round.radius - from.origin;
        let [a, b, c, d] = CASCADE_LENGTHS.map(|length| phase(begins, length));
        let lake = f64::from(u8::from(matches!(round.extent, Extent::Lake(_))));
        GpuRound {
            x: axis(DVec3::X, f64::from(round.row) + 1.0),
            up: axis(DVec3::Y, 1.0 / round.radius),
            z: axis(DVec3::Z, lake),
            start: start.as_vec3().extend(round.below as f32).to_array(),
            phase: [[a[0], a[1], b[0], b[1]], [c[0], c[1], d[0], d[1]]],
            size: [
                half.x as f32,
                half.y as f32,
                round.above as f32,
                reach as f32,
            ],
        }
    }
}

fn phase(place: DVec2, length: f32) -> [f32; 2] {
    let length = DVec2::splat(f64::from(length));
    place.rem_euclid(length).as_vec2().to_array()
}

/// What of the round waters can show in the view of `planes` (relative to the
/// frame's origin): `reach` judges the flat ones, and the meshes.
pub(crate) fn reach(
    rounds: &[RoundWater],
    planes: &[[f32; 4]; 6],
    from: From,
    margin_of: impl Fn(f32) -> f64,
) -> Reach {
    let mut reach = Reach::NONE;
    for round in rounds {
        let waves = margin_of(round.waves) + crate::reach::SLACK;
        let (middle, radius) = match round.extent {
            Extent::Lake(lake) => (
                round.centre + lake.rotation * DVec3::Y * round.radius,
                DVec3::new(lake.half.x, round.below.max(round.above), lake.half.y).length(),
            ),
            Extent::Sea => (round.centre, round.radius),
            Extent::Mesh(_) => continue,
        };
        let height = from.eye.distance(round.centre) - round.radius;
        let near = round.extent == Extent::Sea || from.eye.distance(middle) < radius + waves;
        reach.underwater |= near && height < waves;
        let middle = (middle - from.origin).as_vec3();
        if crate::reach::sphere_in_frustum(planes, middle, (radius + waves) as f32) {
            reach.surface = true;
            reach.caustics |= round.caustics;
        }
    }
    reach
}

#[cfg(test)]
#[path = "places_tests.rs"]
mod tests;
