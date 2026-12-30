//! How deep the water is, which its waves feel ([`helio_water_api::shallow`]).
//!
//! The ground under it is what [`pulsar_solids`] says is solid there: a
//! terrain, a planet, a mesh. What asks about one place gets it at once
//! ([`depth_at`]). The renderer needs the depth of every place that it shows,
//! so `DepthMaps` keeps two maps of it round the eye, one eight times as wide as the
//! other, which are made beside the frames.

use glam::DVec3;
use pulsar_liquids::Surface;
use pulsar_scenedb::World;
use pulsar_solids::map::Land;
use pulsar_solids::{ColumnArea, PlacedSource, Placement, Solid, SolidColumns};

#[cfg(feature = "gpu")]
mod maps;
#[cfg(feature = "gpu")]
pub use maps::{DepthMaps, is_busy, publish_beds};

/// Deeper than any wave reaches, m: what is as deep, or has no ground under it
/// at all, is this deep.
pub const DEEP: f64 = 300.0;
/// Metres over the water that ground is told apart: the coast lies where the
/// depth is 0, between two places.
const DRY: f64 = -100.0;
/// How wide the column is that one place asks for, m.
const NARROW: f64 = 0.5;

fn land_of(surface: &Surface) -> (Land, f64) {
    match *surface {
        Surface::Flat(height) => (Land::Flat, height),
        Surface::Round { centre, radius } => (
            Land::Ball {
                middle: centre,
                turned: glam::DQuat::IDENTITY,
                radius,
            },
            radius,
        ),
    }
}

/// What the water of `surface` can have under it.
pub(crate) struct Ground {
    land: Land,
    /// How high the water is, as `land` measures heights from.
    water: f64,
    own: Vec<PlacedSource>,
    /// What stands on a planet and is not the planet.
    others: Vec<PlacedSource>,
}

impl Ground {
    pub(crate) fn under(world: &World, surface: &Surface) -> Self {
        let (land, water) = land_of(surface);
        let (land, own) = land.ground(world);
        let mut others = Vec::new();
        if let Land::Ball { .. } = land {
            let all = pulsar_solids::sources(world).into_iter();
            let all = all.map(|(_, placed)| placed);
            others.extend(all.filter(|placed| placed.source.ball().is_none()));
        }
        Self {
            land,
            water,
            own,
            others,
        }
    }

    /// The depths in the columns of an area, in order. False, and nothing of
    /// use, while a source does not know its ground yet.
    fn depths(&self, area: &Area, depths: &mut Vec<f64>) -> bool {
        let mut columns = SolidColumns::default();
        let known = match (area, &self.land) {
            (Area::Flat(area), _) => {
                let mut own = self.own.iter();
                own.all(|placed| placed.source.columns(area, &mut columns))
            }
            (Area::Round(area), Land::Ball { middle, turned, .. }) => {
                let ball = Placement {
                    position: *middle,
                    rotation: *turned,
                };
                let (mut own, mut others) = (self.own.iter(), self.others.iter());
                own.all(|placed| placed.source.round_columns(area, &mut columns))
                    && others.all(|placed| placed.source.columns_around(&ball, area, &mut columns))
            }
            (Area::Round(_), Land::Flat) => false,
        };
        if known {
            columns.solid(area.len(), |solids| depths.push(under(solids, self.water)));
        }
        known
    }
}

impl Ground {
    pub(crate) fn depth_at(&self, place: DVec3) -> Option<f64> {
        let area = match &self.land {
            Land::Flat => Area::Flat(ColumnArea {
                min: [place.x, place.z].map(|at| at - 0.5 * NARROW),
                cell: NARROW,
                size: [1; 2],
            }),
            Land::Ball { radius, .. } => {
                let grid = self.land.round(place, NARROW, 1, None);
                Area::Round(grid.round_column(0, NARROW / radius))
            }
        };
        let mut depths = Vec::with_capacity(1);
        self.depths(&area, &mut depths).then(|| depths[0])
    }
}

enum Area {
    Flat(ColumnArea),
    Round(pulsar_solids::round::RoundArea),
}

impl Area {
    fn len(&self) -> usize {
        match self {
            Self::Flat(area) => area.len(),
            Self::Round(area) => area.len(),
        }
    }
}

/// How deep water that stands at `water` is over the highest of `solids` that
/// begins under it. What hangs over it (a bridge) is not its ground.
fn under(solids: &[Solid], water: f64) -> f64 {
    let ground = solids.iter().rev().find(|solid| solid.bottom < water);
    ground.map_or(DEEP, |ground| (water - ground.top).clamp(DRY, DEEP))
}

/// How deep the water of `surface` is at `place`, m: 0 or less on land, and
/// [`DEEP`] where nothing is under it. None while the ground there is not
/// known yet.
pub fn depth_at(world: &World, surface: &Surface, place: DVec3) -> Option<f64> {
    Ground::under(world, surface).depth_at(place)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;
    use pulsar_solids::round::Ball;
    use pulsar_solids::{Region, SolidSource};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Metres that the ground falls for each one that it goes along.
    const FALLS: f64 = 0.02;
    pub(super) const RADIUS: f64 = 6.0e5;

    /// A coast at x = 0 (on a ball: the plane x = 0 of its own frame), with a
    /// bridge over the water, and how often it was dug in.
    #[derive(Default)]
    pub(super) struct Coast {
        pub round: bool,
        pub dug: AtomicU64,
        pub asked: AtomicU64,
    }

    pub(super) fn turned() -> DQuat {
        DQuat::from_rotation_z(0.4) * DQuat::from_rotation_y(2.0)
    }

    impl Coast {
        fn add(&self, index: usize, along: f64, rest: f64, out: &mut SolidColumns) {
            self.asked.fetch_add(1, Ordering::Relaxed);
            let dug = 3.0 * self.dug.load(Ordering::Relaxed) as f64;
            let ground = rest - along * FALLS - dug;
            out.add_of(index, f64::NEG_INFINITY, ground, "sand");
            if (100.0..110.0).contains(&along) {
                out.add_of(index, rest + 4.0, rest + 5.0, "wood");
            }
        }
    }

    impl SolidSource for Coast {
        fn columns(&self, area: &ColumnArea, out: &mut SolidColumns) -> bool {
            for (index, [x, _]) in area.centres() {
                self.add(index, x, 0.0, out);
            }
            true
        }
        fn ball(&self) -> Option<Ball> {
            self.round.then_some(Ball { radius: RADIUS })
        }
        fn round_columns(
            &self,
            area: &pulsar_solids::round::RoundArea,
            out: &mut SolidColumns,
        ) -> bool {
            for (index, there) in area.centres() {
                self.add(index, there.up().x * RADIUS, RADIUS, out);
            }
            true
        }
        fn changes(&self, cursor: u64, out: &mut Vec<Region>) -> u64 {
            let dug = 1 + self.dug.load(Ordering::Relaxed);
            if cursor < dug {
                out.push(Region::around(DVec3::ZERO, DVec3::splat(2.0)));
            }
            dug
        }
        fn block_changes(&self, cursor: u64, out: &mut Vec<Region>) -> u64 {
            let dug = 1 + self.dug.load(Ordering::Relaxed);
            if cursor < dug {
                out.push(Region::around(DVec3::Z * RADIUS, DVec3::splat(2.0)));
            }
            dug
        }
    }

    /// The water at that coast, 1 m under its edge, and a place of it so far
    /// along (and as far as `aside` to the side).
    pub(super) fn at_the_coast(coast: &Arc<Coast>) -> (Ground, impl Fn(f64, f64) -> DVec3) {
        let middle = DVec3::new(1.0e5, -RADIUS, 3.0e4);
        let round = coast.round;
        let land = match round {
            false => Land::Flat,
            true => Land::Ball {
                middle,
                turned: turned(),
                radius: RADIUS,
            },
        };
        let own = vec![PlacedSource {
            id: 7,
            of: None,
            source: coast.clone(),
        }];
        let ground = Ground {
            land,
            water: if round { RADIUS - 1.0 } else { -1.0 },
            own,
            others: Vec::new(),
        };
        let place = move |along: f64, aside: f64| match round {
            false => DVec3::new(along, 20.0, aside),
            true => {
                let out = DVec3::new(along, aside, 0.0) / RADIUS;
                let out = out + DVec3::Z * (1.0 - out.length_squared()).sqrt();
                middle + turned() * out * (RADIUS + 20.0)
            }
        };
        (ground, place)
    }

    #[test]
    fn it_is_as_deep_as_the_ground_is_under_the_water() {
        for round in [false, true] {
            let coast = Arc::new(Coast {
                round,
                ..Coast::default()
            });
            let (mut ground, place) = at_the_coast(&coast);
            for (along, depth) in [
                (50.0, 0.0),
                (0.0, -1.0),
                (550.0, 10.0),
                // Under the bridge.
                (105.0, 1.1),
                (90_000.0, DEEP),
                (-90_000.0, DRY),
            ] {
                let is = ground.depth_at(place(along, 400.0)).unwrap();
                assert!((is - depth).abs() < 0.02, "{round} {along}: {is}");
            }
            // Nothing is under it.
            ground.own.clear();
            assert_eq!(ground.depth_at(place(0.0, 0.0)), Some(DEEP));
        }
    }
}
