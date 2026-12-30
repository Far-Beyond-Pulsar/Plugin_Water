//! The waves on the level's waters as they are now, for what floats or swims in them
//! ([`pulsar_liquids::Waves`]).
//!
//! They are those that the renderer draws ([`helio_water_api::waves`]), without the
//! ripples: at the same time ([`crate::clock`]), each water with its own share of them,
//! and as low in shallow water as they are drawn there. Those that break on a beach
//! are not among them.
//!
//! How deep the water is under each place is not known at once. What asks for a new
//! place gets it a tick later ([`Beds`]), and until then the depth beside it.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use glam::{DVec2, DVec3};
use helio_water_api::chart::Chart;
use helio_water_api::spectrum::OceanSpectrum;
use helio_water_api::waves::{Now, Waves as Sea};
use parking_lot::Mutex;
use pulsar_liquids::{Lift, Surface, Swell, Waves};
use pulsar_scenedb::{Entity, World};

use crate::component::ALL_WAVES;
use crate::depths::Ground;
use crate::waters::{Place, chart, placed};
use crate::{clock, sea};

/// Metres between two places whose depth is asked for, as in the narrower of the maps
/// that the renderer has.
const CELL: f64 = 8.0;
/// Seconds until a place is asked for again: somebody may have dug there.
const AGAIN: f64 = 3.0;
/// Seconds that a place is kept which nobody asks about.
const KEPT: f64 = 6.0;
/// Places that are looked at in one tick.
const LOOKED_AT: usize = 32;
/// How far one map of a sea is used, m.
const NEAR: f64 = 500.0;

/// What a world keeps of its waves from one tick to the next.
#[derive(Default)]
struct Kept {
    sea: Mutex<Option<Arc<Sea>>>,
    beds: Arc<Beds>,
}

/// The waves on every water of `world` that has any. None in the editor, where no
/// time goes by.
pub fn waves(world: &World, waves: &mut Vec<Swell>) {
    let Some(seconds) = clock::seconds(world) else {
        return;
    };
    let mut waters = placed(world)
        .filter(|placed| !placed.mesh && placed.volume.waves() > 0.0)
        .peekable();
    if waters.peek().is_none() {
        return;
    }
    let kept = world.extension::<Kept>();
    let sea = kept.sea(world);
    if sea.height() <= 0.0 {
        return;
    }
    let time = Arc::new(Time {
        sea,
        seconds,
        now: OnceLock::new(),
    });
    let mut places = Vec::new();
    for water in waters {
        let calm = f64::from((water.volume.waves() / ALL_WAVES).clamp(0.0, 1.0));
        places.push((water.instance, water.place));
        waves.push(Swell {
            on: water.pool(),
            waves: Arc::new(On {
                water: water.instance,
                place: water.place,
                calm,
                time: time.clone(),
                beds: kept.beds.clone(),
            }),
        });
    }
    kept.beds.look(world, &places, seconds);
}

impl Kept {
    fn sea(&self, world: &World) -> Arc<Sea> {
        let trains = sea::waves(world);
        let mut kept = self.sea.lock();
        if let Some(sea) = kept.as_ref().filter(|sea| sea.spectrum().trains == trains) {
            return sea.clone();
        }
        let spectrum = OceanSpectrum {
            trains,
            ..OceanSpectrum::default()
        };
        kept.insert(Arc::new(Sea::new(spectrum))).clone()
    }
}

/// The waves of this tick, which are made when something asks for them.
struct Time {
    sea: Arc<Sea>,
    seconds: f64,
    now: OnceLock<Now>,
}

/// The waves on one water.
struct On {
    water: Entity,
    place: Place,
    calm: f64,
    time: Arc<Time>,
    beds: Arc<Beds>,
}

impl Waves for On {
    fn highest(&self) -> f64 {
        self.calm * self.time.sea.highest()
    }

    fn read(&self, places: &[(DVec3, f64)], lifts: &mut [Lift]) {
        let Time { sea, seconds, now } = &*self.time;
        let now = now.get_or_init(|| sea.at(*seconds));
        let mut beds = self.beds.0.lock();
        // Things that are read together lie together: one map does for them.
        let mut map: Option<(Chart, DVec3)> = None;
        for (&(at, depth), lift) in places.iter().zip(lifts) {
            if map.is_none_or(|(_, from)| from.distance(at) > NEAR) {
                map = Some((chart(&self.place, at), at));
            }
            let Some((chart, _)) = map else { continue };
            let on_map = on_waves(&self.place.surface, &chart, at);
            let bed = beds.depth(self.water, &chart, on_map, *seconds);
            let Some(bed) = bed else { continue };
            let moved = now.over(on_map, sea.kept(bed, self.calm));
            let height: f64 = moved.iter().map(|moved| moved.height).sum();
            // Waves reach less far down the shorter they are.
            let shares = sea.fades(depth + height);
            for (moved, share) in moved.iter().zip(shares) {
                lift.height += moved.height * share;
                lift.flow += chart.rotation * moved.speed.as_dvec3() * share;
            }
        }
    }
}

/// Where on the map of the waves the place straight over or under `at` is.
fn on_waves(surface: &Surface, chart: &Chart, at: DVec3) -> DVec2 {
    match *surface {
        Surface::Flat(_) => DVec2::new(at.x, at.z),
        Surface::Round { centre, radius } => {
            chart.waves_at((at - centre).try_normalize().unwrap_or(DVec3::Y), radius)
        }
    }
}

/// The place of the surface that is at `on_map`.
fn off_waves(surface: &Surface, chart: &Chart, on_map: DVec2) -> DVec3 {
    match *surface {
        Surface::Flat(height) => DVec3::new(on_map.x, height, on_map.y),
        Surface::Round { centre, radius } => centre + chart.up_at(on_map, radius) * radius,
    }
}

/// A place whose depth was asked for: its water, which part of a sea's map it is on,
/// and where there, in [`CELL`]s.
type Key = (Entity, u32, [i64; 2]);

struct Bed {
    /// None: not known yet.
    depth: Option<f64>,
    place: DVec3,
    /// When it was looked at, and when somebody asked for it last.
    looked: Option<f64>,
    asked: f64,
}

/// How deep the waters are where something floats.
#[derive(Default)]
struct Beds(Mutex<Depths>);

#[derive(Default)]
struct Depths {
    known: HashMap<Key, Bed>,
    surfaces: HashMap<Entity, Surface>,
}

impl Depths {
    /// How deep `water` is at `on_map`, between the four places round it. None while
    /// none of them is known.
    fn depth(&mut self, water: Entity, chart: &Chart, on_map: DVec2, now: f64) -> Option<f64> {
        let at = on_map / CELL;
        let first = at.floor();
        let part = at - first;
        let (mut sum, mut all) = (0.0, 0.0);
        for (x, z) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let cell = [first.x as i64 + x, first.y as i64 + z];
            let surface = &self.surfaces;
            let bed = self
                .known
                .entry((water, chart.of, cell))
                .or_insert_with(|| Bed {
                    depth: None,
                    place: surface.get(&water).map_or(DVec3::ZERO, |surface| {
                        let on_map = DVec2::new(cell[0] as f64, cell[1] as f64) * CELL;
                        off_waves(surface, chart, on_map)
                    }),
                    looked: None,
                    asked: now,
                });
            bed.asked = now;
            let of = |first: i64, part: f64| if first == 0 { 1.0 - part } else { part };
            let share = of(x, part.x) * of(z, part.y) + 1e-6;
            if let Some(depth) = bed.depth {
                sum += share * depth;
                all += share;
            }
        }
        (all > 0.0).then(|| sum / all)
    }
}

impl Beds {
    /// Looks at the places that were asked for since the last tick.
    fn look(&self, world: &World, waters: &[(Entity, Place)], now: f64) {
        let mut beds = self.0.lock();
        let Depths { known, surfaces } = &mut *beds;
        surfaces.clear();
        surfaces.extend(waters.iter().map(|(water, place)| (*water, place.surface)));
        // (The clock may have been put back.)
        known.retain(|(water, ..), bed| {
            (0.0..KEPT).contains(&(now - bed.asked)) && surfaces.contains_key(water)
        });
        let is_due = |bed: &Bed| bed.looked.is_none_or(|at| now - at >= AGAIN);
        let mut due: Vec<_> = known.iter_mut().filter(|(_, bed)| is_due(bed)).collect();
        // New ones first, then those that wait longest.
        due.sort_by(|(_, a), (_, b)| {
            let looked = |bed: &Bed| bed.looked.unwrap_or(f64::MIN);
            looked(a).total_cmp(&looked(b))
        });
        let mut grounds: HashMap<Entity, Ground> = HashMap::new();
        for ((water, ..), bed) in due.into_iter().take(LOOKED_AT) {
            let ground =
                { grounds.entry(*water) }.or_insert_with(|| Ground::under(world, &surfaces[water]));
            bed.looked = Some(now);
            // Ground that is still being made leaves what was known.
            bed.depth = ground.depth_at(bed.place).or(bed.depth);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::depths::DEEP;

    fn on(place: Place, seconds: f64) -> On {
        On {
            water: Entity::DANGLING,
            place,
            calm: 1.0,
            time: Arc::new(Time {
                sea: Arc::new(Sea::new(OceanSpectrum::default())),
                seconds,
                now: OnceLock::new(),
            }),
            beds: Arc::default(),
        }
    }

    /// What `waves` do at `places`, over ground that is `deep`.
    fn read(waves: &On, deep: f64, places: &[(DVec3, f64)]) -> Vec<Lift> {
        let world = World::new();
        waves.beds.look(&world, &[(waves.water, waves.place)], 0.0);
        let mut lifts = vec![Lift::default(); places.len()];
        waves.read(places, &mut lifts);
        assert!(lifts.iter().all(|lift| *lift == Lift::default()), "unknown");
        for bed in waves.beds.0.lock().known.values_mut() {
            bed.depth = Some(deep);
        }
        waves.read(places, &mut lifts);
        lifts
    }

    fn sea(surface: Surface) -> Place {
        Place {
            surface,
            rotation: glam::DQuat::IDENTITY,
            basin: None,
            below: DEEP,
            above: 0.0,
        }
    }

    fn mean(lifts: &[Lift], of: impl Fn(&Lift) -> f64) -> f64 {
        lifts.iter().map(|lift| of(lift).abs()).sum::<f64>() / lifts.len() as f64
    }

    #[test]
    fn waves_are_low_over_shallow_ground_and_deep_down() {
        let waves = on(sea(Surface::Flat(0.0)), 7.0);
        let along = |depth: f64| -> Vec<_> {
            let at = |step: i32| DVec3::new(f64::from(step) * 31.0, -depth, 4.0);
            (0..200).map(|step| (at(step), depth)).collect()
        };
        let high = |lift: &Lift| lift.height;
        let open = mean(&read(&waves, DEEP, &along(0.0)), high);
        let shallow = mean(&read(&on(waves.place, 7.0), 2.0, &along(0.0)), high);
        let down = mean(&read(&on(waves.place, 7.0), DEEP, &along(150.0)), high);
        println!("{open} m, over 2 m {shallow} m, 150 m down {down} m");
        assert!(open > 1.0 && shallow < 0.6 && shallow > 0.0);
        assert!(down < 0.1 * open);
        assert!(
            mean(&read(&on(waves.place, 7.0), -1.0, &along(0.0)), high) < 1e-6,
            "land"
        );
    }

    /// On a planet too they go as the surface does: what the water is lifted by is
    /// what it does there a moment later, wherever it is.
    #[test]
    fn the_water_goes_as_its_surface_does() {
        let radius = 3.0e6;
        for surface in [
            Surface::Flat(5.0),
            Surface::Round {
                centre: DVec3::new(1.0e5, -radius, 0.0),
                radius,
            },
        ] {
            let at = |step: i32| match surface {
                Surface::Flat(height) => DVec3::new(f64::from(step) * 23.0, height, 0.0),
                Surface::Round { centre, radius } => {
                    let up = DVec3::new(0.4, 0.5, 0.2 + f64::from(step) * 1e-5);
                    centre + up.normalize() * radius
                }
            };
            let places: Vec<_> = (0..200).map(|step| (at(step), 0.0)).collect();
            let passes = 0.02;
            let now = read(&on(sea(surface), 9.0), DEEP, &places);
            let next = read(&on(sea(surface), 9.0 + passes), DEEP, &places);
            // Water that goes along under a slope is lifted by it too.
            let (mut off, mut all) = (0.0, 0.0);
            for ((place, now), next) in places.iter().zip(&now).zip(&next) {
                let up = match surface {
                    Surface::Flat(_) => DVec3::Y,
                    Surface::Round { centre, .. } => (place.0 - centre).normalize(),
                };
                let rises = (next.height - now.height) / passes;
                off += (rises - now.flow.dot(up)).powi(2);
                all += rises.powi(2);
            }
            let off = f64::sqrt(off / all);
            println!("{surface:?}: off by {off}");
            assert!(off < 0.5, "{surface:?}: {off}");
        }
    }
}
