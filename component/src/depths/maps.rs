//! The maps of the depth round the eye, for the pass that draws the water.

use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::Instant;

use engine_backend::scene::level_streaming::sources::streaming_sources;
use glam::DVec3;
use helio_pass_water_sim::{Breakers, SURF_MAPS};
use helio_pass_water_sim::beds::{BedMap, LEVELS, MOST_BEDS, SIDE, WaterBed};
use pulsar_liquids::Surface;
use pulsar_scenedb::phase::SimulateA;
use pulsar_scenedb::{Entity, Subsystem, World};
use pulsar_solids::map::{Grid, Land};
use pulsar_solids::{PlacedSource, Region};

use super::{Area, Ground};
use crate::waters::{Place, placed};

/// Metres from one point of each map to the next: they are 1, 4 and 8 km wide. From
/// further off than those reach, a wave of 5 m is about a pixel high.
const CELLS: [f64; LEVELS] = [8.0, 32.0, 64.0];
/// Points along the side of the squares that a map is made in, of which it has
/// one for each bit of a `u64`: where the ground changed, only those are asked
/// for again.
const SQUARE: usize = SIDE / 8;
/// Seconds at least from one map to the next of the same places: people dig
/// all the time, and dunes move.
const AGAIN: f64 = 2.0;
/// Water that rose or fell by less, m, is as deep.
const ROSE: f64 = 0.05;

/// Keeps the maps of the waters that are nearest under the eye, in a game and
/// while a level is edited.
#[derive(Default)]
pub struct DepthMaps {
    waters: Vec<(Entity, Beds)>,
    last: Option<Instant>,
}

impl DepthMaps {
    pub const NAME: &'static str = "pulsar.water.depths";

    fn go_on(&mut self, world: &mut World, seconds: f64) {
        let eye = eye(world);
        let waters = nearest(world, eye);
        self.waters.retain(|(instance, _)| {
            let stays = waters.iter().any(|(water, _)| water == instance);
            if !stays {
                world.remove::<Told>(*instance);
            }
            stays
        });
        for (instance, place) in waters {
            let known = self.waters.iter().position(|(water, _)| *water == instance);
            let index = known.unwrap_or_else(|| {
                self.waters.push((instance, Beds::default()));
                self.waters.len() - 1
            });
            let beds = &mut self.waters[index].1;
            beds.go_on(world, &place, eye, seconds);
            let told = beds.told();
            // The level is only changed where they did: while it is edited, every
            // change draws it again.
            if world.get::<Told>(instance) != Some(&told) {
                world.insert(instance, told);
            }
        }
    }
}

impl Subsystem for DepthMaps {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn simulate_a(&mut self, world: &mut World, _: &SimulateA) {
        let now = Instant::now();
        let last = self.last.replace(now).unwrap_or(now);
        self.go_on(world, (now - last).as_secs_f64());
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn eye(world: &World) -> DVec3 {
    let sources = streaming_sources(world);
    let first = sources.first();
    first.map_or(DVec3::ZERO, |source| DVec3::from_array(source.position))
}

/// The waters whose waves can feel the ground, the nearest under `eye` first.
fn nearest(world: &World, eye: DVec3) -> Vec<(Entity, Place)> {
    let mut waters: Vec<(Entity, Place)> = placed(world)
        .filter(|placed| !placed.mesh && placed.volume.waves() > 0.0)
        .map(|placed| (placed.instance, placed.place))
        .collect();
    let high = |place: &Place| height_over(&place.surface, eye).abs();
    waters.sort_by(|(_, a), (_, b)| high(a).total_cmp(&high(b)));
    waters.truncate(MOST_BEDS);
    waters
}

fn height_over(surface: &Surface, place: DVec3) -> f64 {
    match *surface {
        Surface::Flat(height) => place.y - height,
        Surface::Round { centre, radius } => place.distance(centre) - radius,
    }
}

/// Whether anybody sees a map with this `cell` from `eye`: from higher up than
/// it is wide, nobody does.
fn is_seen(surface: &Surface, eye: DVec3, cell: f64) -> bool {
    height_over(surface, eye).abs() <= cell * SIDE as f64
}

/// The maps of one water.
#[derive(Default)]
struct Beds {
    maps: [Map; LEVELS],
    /// How far each source was heard, by its id.
    heard: Vec<(u64, u64)>,
    is_busy: Arc<AtomicBool>,
}

#[derive(Default)]
struct Map {
    shown: Option<Bed>,
    next: Option<Coming>,
    /// What was asked for last: what is shown, or comes, or no source knew.
    asked: Option<Asked>,
    /// Something changed where no source knew.
    is_new: bool,
    /// The job for what was asked ended without an answer: not asked again until another
    /// place is wanted.
    lost: bool,
    /// Seconds until the same places may be asked for again.
    rests: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Asked {
    land: Land,
    grid: Grid,
    /// Which of [`CELLS`] it is: a small planet's are closer.
    cell: f64,
    /// How high the water is ([`Ground::water`]).
    water: f64,
}

#[derive(Clone)]
struct Bed {
    of: Asked,
    depths: Arc<[f32]>,
    breakers: Option<Breakers>,
    /// How many maps before it did not begin where this one's points are.
    line: u64,
    /// The squares of it that changed since.
    stale: u64,
}

/// A map that is made beside the frames. It is given up when nobody waits for
/// it.
struct Coming {
    /// None in it where a source does not know its ground yet.
    answer: Arc<OnceLock<Option<Made>>>,
    /// Gone when the job has ended.
    job: Weak<()>,
    stale: u64,
}

struct Made {
    depths: Arc<[f32]>,
    breakers: Option<Breakers>,
    line: u64,
}

/// The bit of the square that point `index` is in.
fn square(index: usize) -> u64 {
    1 << (index / SIDE / SQUARE * (SIDE / SQUARE) + index % SIDE / SQUARE)
}

impl Asked {
    /// What to ask for from `eye`: this again, or another one.
    fn from(land: Land, water: f64, cell: f64, eye: DVec3, last: Option<&Self>) -> Self {
        let last = last.filter(|last| last.land.is_same(&land));
        let grid = land.round(eye, cell, SIDE as u32, last.map(|last| last.grid));
        let water = last
            .map(|last| last.water)
            .filter(|last| (last - water).abs() <= ROSE)
            .unwrap_or(water);
        Self {
            land,
            grid,
            cell,
            water,
        }
    }

    /// Whether the other is of the same places.
    fn is_there(&self, other: &Self) -> bool {
        self.land.is_same(&other.land) && self.grid == other.grid
    }

    /// The depths at its points: those of `old` where it has them.
    fn depths(
        &self,
        ground: &Ground,
        old: Option<&Bed>,
        is_wanted: &dyn Fn() -> bool,
    ) -> Option<Arc<[f32]>> {
        let mut all = vec![0.0; self.grid.len()];
        let mut asked = Vec::with_capacity(SQUARE * SQUARE);
        let old = old.filter(|old| old.of.water == self.water && old.of.land.is_same(&self.land));
        let squares = (0..SIDE)
            .step_by(SQUARE)
            .flat_map(|y| (0..SIDE).step_by(SQUARE).map(move |x| [x, y]));
        for [x, y] in squares {
            if !is_wanted() {
                return None;
            }
            let first = y * SIDE + x;
            let indices = (0..SQUARE).flat_map(|j| (0..SQUARE).map(move |i| first + j * SIDE + i));
            let known = old.and_then(|old| {
                let depth = |index| {
                    let there = self.grid.shared(&old.of.grid, index)?;
                    (old.stale & square(there) == 0).then(|| old.depths[there])
                };
                indices.clone().map(depth).collect::<Option<Vec<f32>>>()
            });
            let known = match known {
                Some(known) => known,
                None => {
                    asked.clear();
                    let points = [x..x + SQUARE, y..y + SQUARE];
                    let area = match ground.land {
                        Land::Flat => Area::Flat(self.grid.columns(points)),
                        Land::Ball { .. } => Area::Round(self.grid.round_columns(points)),
                    };
                    if !ground.depths(&area, &mut asked) {
                        return None;
                    }
                    asked.iter().map(|depth| *depth as f32).collect()
                }
            };
            for (index, depth) in indices.zip(known) {
                all[index] = depth;
            }
        }
        Some(all.into())
    }

    /// The breakers on its coasts, which all but the widest map tell.
    fn breakers(&self, depths: &[f32], line: u64) -> Option<Breakers> {
        let cell = self.land.metres(&self.grid);
        let level = CELLS.iter().position(|cell| *cell == self.cell)?;
        if level >= SURF_MAPS {
            return None;
        }
        // (A small planet's wide map is no wider than its narrow one.)
        if level > 0 && cell < 1.5 * CELLS[level - 1] {
            return None;
        }
        profiling::profile_scope!("Water::Breakers");
        let begins = self.grid.first().map(|first| first as f64 * cell);
        Breakers::of(depths, cell, begins, line)
    }

    /// The number of its line, after `old`: the same where they have points in
    /// common.
    fn line(&self, old: Option<&Bed>) -> u64 {
        old.map_or(0, |old| {
            let points = vec![(); old.of.grid.len()];
            let meets = self.land.is_same(&old.of.land)
                && self
                    .grid
                    .moved::<(), Vec<()>>(&points, &old.of.grid)
                    .is_some();
            old.line + u64::from(!meets)
        })
    }

    /// The squares of it that `changed` touches, which is as the land's own
    /// frame has it.
    fn squares(&self, changed: &Region) -> u64 {
        let (middle, half) = (
            (changed.min + changed.max) * 0.5,
            (changed.max - changed.min) * 0.5,
        );
        if !(middle.is_finite() && half.is_finite()) {
            return u64::MAX;
        }
        let map = self.land.map_place(&self.grid);
        let (place, reach) = match self.land {
            Land::Flat => (middle, half.x.max(half.z)),
            Land::Ball {
                middle: centre,
                turned,
                ..
            } => {
                let place = centre + turned * middle;
                let reach = half.length();
                let wide = self.land.metres(&self.grid) * SIDE as f64;
                // The other side of the ball is over it as well.
                if place.distance(map.anchor) > wide + reach {
                    return 0;
                }
                (place, reach)
            }
        };
        let points = reach / self.land.metres(&self.grid) + 1.0;
        let [x, y] = map.of(place).map(|at| {
            let square = |at: f64| (at / SQUARE as f64).floor().clamp(-1.0, SQUARE as f64) as i64;
            square(at - points)..=square(at + points)
        });
        let side = (SIDE / SQUARE) as i64;
        let is_touched = |bit: &i64| x.contains(&(bit % side)) && y.contains(&(bit / side));
        (0..side * side)
            .filter(is_touched)
            .fold(0, |all, bit| all | 1 << bit)
    }
}

impl Coming {
    fn begin(asked: Asked, ground: Ground, old: Option<Bed>) -> Self {
        let answer = Arc::new(OnceLock::new());
        let waits = Arc::downgrade(&answer);
        let alive = Arc::new(());
        let running = Arc::downgrade(&alive);
        let job = helio_tasks::JobSpec::new("Depth of the water").owner("water");
        helio_tasks::submit(job, move |_| {
            let _alive = alive;
            profiling::profile_scope!("Water::Depth");
            let is_wanted = || waits.strong_count() > 0;
            let depths = asked.depths(&ground, old.as_ref(), &is_wanted);
            let made = depths.map(|depths| {
                let line = asked.line(old.as_ref());
                let breakers = asked.breakers(&depths, line);
                Made {
                    depths,
                    breakers,
                    line,
                }
            });
            if let Some(answer) = waits.upgrade() {
                // Nobody else gives it one.
                let _ = answer.set(made);
            }
        });
        Self {
            answer,
            job: running,
            stale: 0,
        }
    }
}

impl Map {
    /// Goes on with it: the depth of the water that `ground` tells of, which is
    /// `water` high on `land`, round `eye`.
    fn go_on(
        &mut self,
        cell: f64,
        (land, water): (Land, f64),
        ground: impl FnOnce() -> Ground,
        eye: DVec3,
        seconds: f64,
    ) {
        self.rests -= seconds;
        if let (Some(coming), Some(asked)) = (&self.next, self.asked) {
            let is_same = asked.land.is_same(&land) && land.is_over(&asked.grid, eye, cell);
            // Asked first: a job that ends in between has set its answer by then.
            let has_ended = coming.job.strong_count() == 0;
            std::sync::atomic::fence(Ordering::Acquire);
            match coming.answer.get() {
                None if is_same && has_ended => {
                    tracing::warn!("water: the depth of the water was not made");
                    (self.lost, self.is_new) = (true, false);
                }
                None if is_same => return,
                None => {}
                Some(answer) => {
                    self.rests = AGAIN;
                    if let Some(made) = answer {
                        self.shown = Some(Bed {
                            of: asked,
                            depths: made.depths.clone(),
                            breakers: made.breakers.clone(),
                            line: made.line,
                            stale: coming.stale,
                        });
                    } else {
                        self.is_new = coming.stale != 0;
                    }
                }
            }
            self.next = None;
        }
        if let Some(bed) = &mut self.shown {
            if bed.of.land.is_same(&land) {
                // As the planet is turned now.
                bed.of.land = land;
            } else {
                self.shown = None;
            }
        }
        let wanted = Asked::from(land, water, cell, eye, self.asked.as_ref());
        let goes = self.asked.is_none_or(|asked| !asked.is_there(&wanted));
        if goes || (!self.lost && self.rests <= 0.0 && self.is_stale(&wanted)) {
            self.lost = false;
            self.asked = Some(wanted);
            self.is_new = false;
            self.next = Some(Coming::begin(wanted, ground(), self.shown.clone()));
        }
    }

    /// Whether what is shown is not how `wanted` is now.
    fn is_stale(&self, wanted: &Asked) -> bool {
        let shown = self.shown.as_ref();
        let is_it = shown.filter(|bed| bed.of.is_there(wanted));
        self.is_new
            || self.asked.is_some_and(|asked| asked.water != wanted.water)
            || is_it.is_some_and(|bed| bed.stale != 0)
    }

    fn listen(&mut self, changed: &[Region]) {
        let Some(asked) = self.asked else { return };
        let squares = |of: &Asked| changed.iter().fold(0, |all, is| all | of.squares(is));
        if let Some(coming) = &mut self.next {
            coming.stale |= squares(&asked);
        }
        match &mut self.shown {
            Some(bed) if bed.of.is_there(&asked) => bed.stale |= squares(&asked),
            shown => {
                if let Some(bed) = shown {
                    bed.stale |= squares(&bed.of);
                }
                self.is_new |= self.next.is_none() && squares(&asked) != 0;
            }
        }
    }
}

impl Beds {
    /// Marks what changed in the maps since the last time.
    fn listen(&mut self, land: &Land, sources: &[PlacedSource]) {
        let mut changed = Vec::new();
        let mut heard = Vec::with_capacity(sources.len());
        for placed in sources {
            let was = self.heard.iter().find(|(id, _)| *id == placed.id);
            let cursor = was.map_or(0, |(_, cursor)| *cursor);
            let is = match land {
                Land::Flat => placed.source.changes(cursor, &mut changed),
                Land::Ball { .. } => placed.source.block_changes(cursor, &mut changed),
            };
            heard.push((placed.id, is));
        }
        // One that is gone took its ground along.
        let is_gone = |(id, _): &(u64, u64)| !heard.iter().any(|(is, _)| is == id);
        if self.heard.iter().any(is_gone) {
            changed.push(Region::EVERYWHERE);
        }
        self.heard = heard;
        if !changed.is_empty() {
            self.maps.iter_mut().for_each(|map| map.listen(&changed));
        }
    }

    fn go_on(&mut self, world: &World, place: &Place, eye: DVec3, seconds: f64) {
        let (land, water) = super::land_of(&place.surface);
        let (land, own) = land.ground(world);
        self.listen(&land, &own);
        for (map, cell) in self.maps.iter_mut().zip(CELLS) {
            if is_seen(&place.surface, eye, cell) {
                let ground = || Ground::under(world, &place.surface);
                map.go_on(cell, (land, water), ground, eye, seconds);
            } else {
                *map = Map::default();
            }
        }
        let is_busy = self.maps.iter().any(|map| {
            let is_stale = map.asked.is_some_and(|asked| map.is_stale(&asked));
            map.next.is_some() || is_stale
        });
        self.is_busy.store(is_busy, Ordering::Relaxed);
    }

    fn told(&self) -> Told {
        Told {
            maps: std::array::from_fn(|level| {
                let bed = self.maps[level].shown.as_ref();
                bed.map(|bed| (bed.of, bed.depths.clone(), bed.breakers.clone()))
            }),
            asked: std::array::from_fn(|level| self.maps[level].asked),
            is_busy: self.is_busy.clone(),
        }
    }
}

/// The maps of one water, on its volume's instance, for the renderer. Never
/// saved.
struct Told {
    maps: [Option<(Asked, Arc<[f32]>, Option<Breakers>)>; LEVELS],
    asked: [Option<Asked>; LEVELS],
    /// They will change without anything else that does.
    is_busy: Arc<AtomicBool>,
}

impl PartialEq for Told {
    fn eq(&self, other: &Self) -> bool {
        let mut maps = self.maps.iter().zip(&other.maps);
        self.asked == other.asked
            && maps.all(|maps| match maps {
                // (The breakers are those of the depths.)
                (Some((of, depths, _)), Some((other, others, _))) => {
                    of == other && Arc::ptr_eq(depths, others)
                }
                (None, None) => true,
                _ => false,
            })
    }
}

/// Whether there is more to do for [`DepthMaps`], though nothing in the level
/// changed: a map is being made, or the eye went on.
pub fn is_busy(world: &World) -> bool {
    let eye = eye(world);
    nearest(world, eye).iter().any(|(instance, place)| {
        let Some(told) = world.get::<Told>(*instance) else {
            return true;
        };
        let (land, water) = super::land_of(&place.surface);
        told.is_busy.load(Ordering::Relaxed)
            || told.asked.iter().zip(CELLS).any(|(asked, cell)| {
                is_seen(&place.surface, eye, cell)
                    && asked.is_none_or(|asked| {
                        // (A planet's own turn is not told here.)
                        let land = if asked.land.is_same(&land) {
                            asked.land
                        } else {
                            land
                        };
                        let wanted = Asked::from(land, water, cell, eye, Some(&asked));
                        !asked.is_there(&wanted) || asked.water != wanted.water
                    })
            })
    })
}

/// The maps, for the pass that draws the water.
pub fn publish_beds(
    world: &World,
    _problems: &mut Vec<String>,
) -> Option<Arc<dyn Any + Send + Sync>> {
    let map = |(of, depths, breakers): &(Asked, Arc<[f32]>, Option<Breakers>)| {
        let place = of.land.map_place(&of.grid);
        BedMap {
            anchor: place.anchor,
            at: place.at,
            ways: place.ways,
            depths: depths.clone(),
            breakers: breakers.clone(),
        }
    };
    let beds: Vec<WaterBed> = world
        .query::<&Told>()
        .map(|(instance, told)| WaterBed {
            row: instance.index(),
            maps: std::array::from_fn(|level| told.maps[level].as_ref().map(map)),
        })
        .collect();
    (!beds.is_empty()).then(|| Arc::new(beds) as _)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{Coast, at_the_coast};
    use super::*;
    use std::sync::atomic::Ordering;

    #[test]
    fn a_map_whose_job_died_is_not_waited_for_nor_asked_again() {
        let (told, _) = at_the_coast(&Arc::new(Coast::default()));
        let (land, water) = (told.land, told.water);
        let asked = Asked::from(land, water, 8.0, DVec3::ZERO, None);
        let mut map = Map {
            next: Some(Coming {
                answer: Arc::default(),
                job: Weak::new(),
                stale: 0,
            }),
            asked: Some(asked),
            is_new: true,
            ..Map::default()
        };
        for _ in 0..3 {
            let ground = || panic!("asked again");
            map.go_on(8.0, (land, water), ground, DVec3::ZERO, AGAIN);
            assert!(map.next.is_none() && map.lost);
        }
    }

    /// A map of the coast says what is under each place, on a ball as on flat
    /// ground, goes along with the eye, and is made again where someone dug.
    #[test]
    fn a_map_goes_with_the_eye_and_with_the_ground() {
        for (round, cell) in [(false, 8.0), (true, 8.0), (true, 32.0), (true, 64.0)] {
            let coast = Arc::new(Coast {
                round,
                ..Coast::default()
            });
            let (told, place) = at_the_coast(&coast);
            let (land, water, own) = (told.land, told.water, told.own.clone());
            let asked = || coast.asked.swap(0, Ordering::Relaxed);
            let all = (SIDE * SIDE) as u64;
            let mut beds = Beds::default();
            // Until it is made, or none is.
            let go_on = |beds: &mut Beds, eye: DVec3, seconds: f64| {
                beds.listen(&land, &own);
                let map = &mut beds.maps[0];
                let ground = || Ground {
                    land,
                    water,
                    own: own.clone(),
                    others: Vec::new(),
                };
                map.go_on(cell, (land, water), ground, eye, seconds);
                while map.next.is_some() {
                    std::thread::yield_now();
                    map.go_on(cell, (land, water), ground, eye, 0.0);
                }
                map.shown.clone().expect("it is made")
            };
            let is_right = |bed: &Bed, deeper: f64| {
                let map = land.map_place(&bed.of.grid);
                for (along, aside) in [(60.0, 0.0), (10.0, -200.0), (400.0, 150.0)] {
                    let place = place(along, aside);
                    let at = map.of(place);
                    let low = at.map(f64::floor);
                    let point = |i: usize, j: usize| {
                        let at = [low[0] as usize + i, low[1] as usize + j];
                        f64::from(bed.depths[at[1] * SIDE + at[0]])
                    };
                    let [x, y] = [at[0] - low[0], at[1] - low[1]];
                    let mix = |a: f64, b: f64, by: f64| a + (b - a) * by;
                    let is = mix(
                        mix(point(0, 0), point(1, 0), x),
                        mix(point(0, 1), point(1, 1), x),
                        y,
                    );
                    let depth = along * 0.02 - 1.0 + deeper;
                    assert!(
                        (is - depth).abs() < 0.03,
                        "{round} {along}: {is}, not {depth}"
                    );
                }
            };
            let first = go_on(&mut beds, place(0.0, 0.0), 0.0);
            is_right(&first, 0.0);
            assert_eq!(asked(), all);
            // All but the widest map have the breakers of its coast.
            let breaks = cell < 60.0;
            assert_eq!(first.breakers.is_some(), breaks);
            // A little further nothing is asked, and past an eighth only what is new.
            let bed = go_on(&mut beds, place(10.0 * cell, 0.0), 1.0);
            is_right(&bed, 0.0);
            assert_eq!(asked(), 0);
            let bed = go_on(&mut beds, place(20.0 * cell, 0.0), 1.0);
            if cell < 60.0 {
                is_right(&bed, 0.0);
            }
            let new = asked();
            assert!(new > 0 && new <= all / 2, "{new} of {all}");
            // They lie on the same points, and those are further on.
            assert_eq!(bed.line, first.line);
            let before = bed.breakers.clone();
            if let (Some(was), Some(is)) = (&first.breakers, &before) {
                assert_eq!(was.line, is.line);
                assert_ne!(was.begins, is.begins);
            }
            // Someone dug: not at once, but soon, and only there.
            coast.dug.store(1, Ordering::Relaxed);
            let eye = place(20.0 * cell, 0.0);
            go_on(&mut beds, eye, 0.5 * AGAIN);
            assert_eq!(asked(), 0);
            let dug = go_on(&mut beds, eye, AGAIN);
            if let (Some(was), Some(is)) = (&before, &dug.breakers) {
                assert_eq!((was.line, was.begins), (is.line, is.begins));
                assert_ne!(was.fields, is.fields, "they do not feel what was dug");
            }
            assert_eq!(dug.breakers.is_some(), breaks);
            let again = asked();
            assert!(again > 0 && again <= all / 16, "{again} of {all}");
            // And then it rests.
            go_on(&mut beds, eye, AGAIN);
            assert_eq!(asked(), 0);
            // Somewhere else no point is one of these.
            let far = go_on(&mut beds, place(300.0 * cell, 0.0), AGAIN);
            assert_eq!(far.line, bed.line + 1);
        }
    }
}
