//! The waves that the wind raises on a water.
//!
//! A wind raises waves for as long as it blows and as far as it blows over
//! water, up to those that go as fast as it does: a pond never has the waves of
//! an ocean, and a storm needs hours to build its own. When the wind drops or
//! turns, the waves that it can no longer keep go on as a swell, and leave.
//!
//! How they grow is measured (Hasselmann et al., "JONSWAP", 1973, over the
//! width of the water; the Coastal Engineering Manual, II-2, over time). Where
//! the weather is simulated, [`step`] keeps every volume's waves, and
//! [`publish_waves`] tells the renderer of the highest.

use engine_backend::scene::level_streaming::sources::streaming_sources;
use glam::{DQuat, DVec3};
use helio_water_api::spectrum::WaveTrain;
use pulsar_liquids::Surface;
use pulsar_scenedb::{Entity, World};
use pulsar_world_registry::SystemContext;

use crate::WaterVolumeComponent;
use crate::waters::{Place, placed};
use crate::{clock, waters};

/// What a mass falls with, m/s². (The waves are drawn with it too.)
const GRAVITY: f64 = 9.81;
/// The widest an ocean is to the wind, m: a storm is no wider.
pub const WIDEST: f64 = 500_000.0;
/// Waves are as high as this many times `wind * sqrt(width / gravity)`.
const HEIGHT: f64 = 0.0016;
/// They come this many times a second in `(gravity² / (wind * width))^(1/3)`,
/// as an angle.
const PEAK: f64 = 22.0;
/// How long waves need for a width: this many times
/// `width^0.67 / (wind^0.34 gravity^0.33)`.
const TAKES: f64 = 77.23;
/// The width at which they are as high as the wind can make them, over
/// `wind² / gravity`. Then they are 0.0246 `wind²` high (Pierson & Moskowitz).
const GROWN: f64 = 22_750.0;
/// Waves that a wind no longer keeps are a swell after this many of them.
const KEEPS: f64 = 1000.0;
/// Winds and waves below this are none, m/s and m.
const CALM: f64 = 0.01;
/// How far the sea goes on at once, s, and in how many steps at most.
const STEP: f64 = 600.0;
const MOST_STEPS: f64 = 64.0;

/// Waves of one origin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Waves {
    /// Their significant height, m.
    pub height: f64,
    /// Seconds from one to the next.
    pub period: f64,
    /// Which way they go, in the world. Zero where there are none.
    pub toward: DVec3,
}

/// The waves on one water.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sea {
    /// Those of the wind that blows.
    pub wind: Waves,
    /// Those of the winds before it.
    pub swell: Waves,
}

/// How high waves are that `speed` raises over `width`.
fn height_over(speed: f64, width: f64) -> f64 {
    HEIGHT * speed * (width / GRAVITY).sqrt()
}

/// Over which width `speed` raises waves of `height`.
fn width_of(speed: f64, height: f64) -> f64 {
    GRAVITY * (height / (HEIGHT * speed)).powi(2)
}

/// The width over which `speed` still raises them any higher.
fn grown(speed: f64) -> f64 {
    GROWN * speed * speed / GRAVITY
}

/// Seconds between waves of `height` in a wind of `speed`.
fn period(speed: f64, height: f64) -> f64 {
    if height < CALM {
        return 1.0;
    }
    // Without their wind they stay as long as that of a sea which is grown.
    let raises = HEIGHT * (GROWN / (GRAVITY * GRAVITY)).sqrt();
    let speed = speed.max((height / raises).sqrt());
    let width = width_of(speed, height);
    std::f64::consts::TAU / PEAK * (speed * width / (GRAVITY * GRAVITY)).cbrt()
}

impl Sea {
    /// How high the waves are together, m.
    pub fn height(&self) -> f64 {
        self.wind.height.hypot(self.swell.height)
    }

    /// Its waves as they go over a map whose axes `map` takes to the world's.
    fn trains(&self, map: DQuat) -> [WaveTrain; 2] {
        [self.wind, self.swell].map(|waves| {
            let on_map = map.inverse() * waves.toward;
            WaveTrain {
                height: waves.height as f32,
                period: waves.period as f32,
                toward_degrees: on_map.z.atan2(on_map.x).to_degrees() as f32,
            }
        })
    }

    /// The sea of a `wind` (m/s) that has blown over `width` metres for ever.
    pub fn raised(wind: DVec3, width: f64) -> Self {
        let speed = wind.length();
        let height = if speed < CALM {
            0.0
        } else {
            height_over(speed, width.min(grown(speed)))
        };
        Self {
            wind: Waves {
                height,
                period: period(speed, height),
                toward: wind.normalize_or_zero(),
            },
            swell: Waves::default(),
        }
    }

    /// `seconds` later, in a `wind` (m/s) over `width` metres.
    pub fn go_on(&mut self, wind: DVec3, width: f64, seconds: f64) {
        if seconds <= 0.0 || !wind.is_finite() || !seconds.is_finite() {
            return;
        }
        let steps = (seconds / STEP).ceil().clamp(1.0, MOST_STEPS);
        for _ in 0..steps as u32 {
            self.step(wind, width.max(1.0), seconds / steps);
        }
    }

    fn step(&mut self, wind: DVec3, width: f64, seconds: f64) {
        let speed = wind.length();
        let waves = &mut self.wind;
        let blows = wind.normalize_or_zero();
        if waves.toward == DVec3::ZERO {
            waves.toward = blows;
        }
        // The wind turns waves as fast as it could have raised them.
        if speed > CALM {
            let raised_in = TAKES * width_of(speed, waves.height).powf(0.67)
                / (speed.powf(0.34) * GRAVITY.powf(0.33));
            let turned = 1.0 - (-seconds / raised_in.max(1e-3)).exp();
            waves.toward = (waves.toward.lerp(blows, turned)).normalize_or(blows);
        }
        // They feel what of it goes their way.
        let along = wind.dot(waves.toward).max(0.0);
        let most = if along > CALM {
            height_over(along, width.min(grown(along)))
        } else {
            0.0
        };
        if waves.height < most {
            let of_time = along.powf(0.34) * GRAVITY.powf(0.33) / TAKES * seconds;
            let over = (width_of(along, waves.height).powf(0.67) + of_time).powf(1.0 / 0.67);
            waves.height = height_over(along, over).min(most);
            waves.period = period(along, waves.height);
        } else {
            let energy = waves.height * waves.height;
            let lost = 1.0 - (-seconds / (KEEPS * waves.period.max(1.0))).exp();
            let lost = (energy - most * most) * lost;
            let leaves = Waves {
                height: lost.max(0.0).sqrt(),
                ..*waves
            };
            waves.height = (energy - lost).max(0.0).sqrt();
            waves.period = period(along, waves.height);
            self.swell.join(leaves);
        }
        // A swell crosses the water at the speed its energy goes with. Its waves
        // are all over it, so they have half of it left.
        let swell = &mut self.swell;
        let crosses = GRAVITY * swell.period / (2.0 * std::f64::consts::TAU);
        swell.height *= (-0.5 * seconds * crosses / (0.5 * width)).exp();
        if swell.height < CALM {
            *swell = Waves::default();
        }
    }
}

impl Waves {
    /// Takes `others` in: as much energy as both have, as long and on the way
    /// that the most of it is.
    fn join(&mut self, others: Waves) {
        let (own, theirs) = (self.height.powi(2), others.height.powi(2));
        let all = own + theirs;
        if all <= 0.0 {
            return;
        }
        *self = Waves {
            height: all.sqrt(),
            period: (self.period * own + others.period * theirs) / all,
            toward: (self.toward * own + others.toward * theirs).normalize_or(self.toward),
        };
    }
}

/// The waves on a volume that follows the weather, on its component's instance.
/// Never saved.
#[derive(Clone, Copy, Debug)]
pub struct Raised {
    pub sea: Sea,
    /// Its wind, m/s, and how many of the weather's seconds are in one of the
    /// game, when they were last asked for.
    wind: DVec3,
    runs: f64,
    /// Where that was, and how long ago, s.
    at: DVec3,
    since: f64,
    /// Its waves as they go over the map of the water, which is what the surface is
    /// made from. Those that changed by less than shows stay as they were.
    pub trains: [WaveTrain; 2],
    /// It is the server's: this machine asks no weather.
    is_told: bool,
}

impl Raised {
    /// A sea in a wind that stays as it is, for tests.
    pub fn new(sea: Sea, wind: DVec3) -> Self {
        Self {
            sea,
            wind,
            runs: 0.0,
            at: DVec3::ZERO,
            since: 0.0,
            trains: sea.trains(DQuat::IDENTITY),
            is_told: false,
        }
    }

    /// The one that the server told of.
    pub(crate) fn told(trains: [WaveTrain; 2]) -> Self {
        let [wind, swell] = trains.map(|train| Waves {
            height: train.height.into(),
            period: train.period.into(),
            toward: DVec3::ZERO,
        });
        Self {
            trains,
            is_told: true,
            ..Self::new(Sea { wind, swell }, DVec3::ZERO)
        }
    }
}

/// Seconds between two looks at the weather.
const ASKED_EVERY: f64 = 1.0;
/// Whoever goes elsewhere finds the sea of there. One that far away (m) is as
/// different as one this many times fewer seconds later: weather comes over the
/// water about as fast as that.
const COMES_AT: f64 = 10.0;
/// A share of the highest waves that changed by less is the same.
const SHOWS: f32 = 0.01;

/// How far a `wind` blows over the water at `place`, m.
fn width(place: &Place, wind: DVec3) -> f64 {
    let Some(basin) = place.basin else {
        return match place.surface {
            Surface::Round { radius, .. } => WIDEST.min(std::f64::consts::FRAC_PI_2 * radius),
            _ => WIDEST,
        };
    };
    let blows = basin.rotation.inverse() * wind.normalize_or_zero();
    let across = |half: f64, blows: f64| 2.0 * half / blows.abs().max(1e-6);
    across(basin.half.x, blows.x)
        .min(across(basin.half.z, blows.z))
        .min(WIDEST)
}

/// The weather where the game is seen from: its wind there, m/s, and how many of
/// its seconds go by in one of the game.
fn weather(world: &World, eye: DVec3) -> Option<(DVec3, f64)> {
    let weather = pulsar_air::weather::at(world, eye)?;
    // The level's wind is what blows, whether or not it follows the weather.
    let wind = pulsar_air::wind(world).map_or(weather.wind, |wind| wind.velocity);
    (wind.is_finite() && weather.runs.is_finite())
        .then(|| (wind.as_dvec3(), f64::from(weather.runs)))
}

/// Lets the waves of every volume that follows the weather go on, and tells
/// those of a level without a wind to have their own.
pub fn step(ctx: &mut SystemContext<'_>) {
    let is_windless = pulsar_air::wind(ctx.world).is_none();
    let all = ctx.world.query::<&WaterVolumeComponent>();
    let other = all.filter(|(_, volume)| volume.is_windless != is_windless);
    let other: Vec<Entity> = other.map(|(at, _)| at).collect();
    for volume in other {
        if let Some(mut volume) = ctx.world.get_mut::<WaterVolumeComponent>(volume) {
            volume.is_windless = is_windless;
        }
    }
    let seconds = f64::from(ctx.delta_seconds).max(0.0);
    let is_playing = ctx.runtime.kind().is_playing();
    clock::go_on(ctx.world, is_playing.then_some(seconds));
    // The editor steps it only when something changed.
    let asks = !is_playing;
    go_on(&mut *ctx.world, seconds, asks);
}

/// `seconds` later. It `asks` for the weather at once, or when it is time.
fn go_on(world: &mut World, seconds: f64, asks: bool) {
    let follow: Vec<(Entity, Place)> = placed(world)
        .filter(|placed| placed.volume.follows_weather && !placed.mesh)
        .map(|placed| (placed.instance, placed.place))
        .collect();
    let old: Vec<Entity> = world.query::<&Raised>().map(|(at, _)| at).collect();
    if follow.is_empty() && old.is_empty() {
        return;
    }
    let eye = streaming_sources(world)
        .first()
        .map_or(DVec3::ZERO, |source| DVec3::from_array(source.position));
    // Asked for once, when the first volume needs it.
    let mut asked = None;
    let mut seas: Vec<(Entity, Raised)> = Vec::new();
    for (instance, place) in follow {
        let was = world.get::<Raised>(instance).map(|raised| *raised);
        if let Some(told) = was.filter(|was| was.is_told) {
            seas.push((instance, told));
            continue;
        }
        let is_time = asks || was.is_none_or(|was| was.since + seconds >= ASKED_EVERY);
        let mut raised = match (was, is_time) {
            (Some(was), false) => Raised {
                since: was.since + seconds,
                ..was
            },
            _ => {
                let Some((wind, runs)) = *asked.get_or_insert_with(|| weather(world, eye)) else {
                    continue;
                };
                Raised {
                    sea: was.map_or_else(|| Sea::raised(wind, width(&place, wind)), |was| was.sea),
                    wind,
                    runs,
                    at: eye,
                    since: 0.0,
                    trains: was.map_or_else(Default::default, |was| was.trains),
                    is_told: false,
                }
            }
        };
        let width = width(&place, raised.wind);
        // Where the weather stands still, as in the editor, a wind that was set
        // is one that has blown for ever.
        let is_set = raised.runs == 0.0 && was.is_some_and(|was| was.wind != raised.wind);
        if is_set {
            raised.sea = Sea::raised(raised.wind, width);
        } else {
            let went = was.map_or(0.0, |was| was.at.distance(raised.at)) / COMES_AT;
            let passed = seconds * raised.runs + went;
            raised.sea.go_on(raised.wind, width, passed);
        }
        let trains = raised.sea.trains(waters::chart(&place, raised.at).rotation);
        let is_same = { trains.iter().zip(&raised.trains) }.all(|(is, was)| is.looks_like(was));
        if !is_same {
            raised.trains = trains;
        }
        seas.push((instance, raised));
    }
    for instance in old {
        if !seas.iter().any(|(sea, _)| *sea == instance) {
            world.remove::<Raised>(instance);
            share(world, instance, None);
        }
    }
    let highest = seas.iter().map(|(_, raised)| raised.sea.height());
    let highest = highest.fold(0.0, f64::max);
    for (instance, raised) in seas {
        let height = raised.sea.height();
        world.insert(instance, raised);
        share(world, instance, Some((height / highest.max(1e-6)) as f32));
    }
}

fn share(world: &mut World, instance: Entity, is: Option<f32>) {
    let was = world
        .get::<WaterVolumeComponent>(instance)
        .and_then(|volume| volume.share);
    let same = match (was, is) {
        (Some(was), Some(is)) => (was - is).abs() < SHOWS,
        (was, is) => was == is,
    };
    if !same && let Some(mut volume) = world.get_mut::<WaterVolumeComponent>(instance) {
        volume.share = is;
    }
}

/// The waves of the level, of which each water has its share: the highest of those
/// that follow the weather. None: those of a level without simulated weather.
pub fn waves(world: &World) -> Option<[WaveTrain; 2]> {
    let highest = world
        .query::<&Raised>()
        .max_by(|(_, a), (_, b)| a.sea.height().total_cmp(&b.sea.height()));
    highest.map(|(_, raised)| raised.trains)
}

/// The waves and their time, for the pass that draws the water.
#[cfg(feature = "gpu")]
pub fn publish_waves(
    world: &World,
    _problems: &mut Vec<String>,
) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
    let waves = helio_pass_water_sim::WaterWaves {
        trains: waves(world),
        seconds: clock::seconds(world),
    };
    (waves != Default::default()).then(|| std::sync::Arc::new(waves) as _)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOUR: f64 = 3600.0;

    fn near(is: f64, should: f64, share: f64) {
        assert!((is - should).abs() <= share * should, "{is}, not {should}");
    }

    /// The Coastal Engineering Manual's height (m) and period (s) of the waves
    /// that `speed` raises over `width`, which it gives by the wind's drag on the
    /// water instead (equations II-2-36).
    fn manual(speed: f64, width: f64) -> (f64, f64) {
        let drag = speed * (0.001 * (1.1 + 0.035 * speed)).sqrt();
        let over = GRAVITY * width / (drag * drag);
        let height = 0.0413 * over.sqrt() * drag * drag / GRAVITY;
        (height, 0.751 * over.cbrt() * drag / GRAVITY)
    }

    /// Beaufort 4, 6, 8 and 10 on the open sea, and a gale over a lake.
    #[test]
    fn a_sea_is_as_high_as_its_wind_makes_it() {
        // The Beaufort scale's probable heights, m.
        for (speed, height) in [(6.7, 1.0), (12.3, 3.0), (19.0, 5.5), (26.4, 9.0)] {
            let sea = Sea::raised(DVec3::X * speed, WIDEST);
            println!(
                "{speed} m/s: {:.2} m, {:.1} s",
                sea.wind.height, sea.wind.period
            );
            near(sea.wind.height, height, 0.25);
        }
        let lake = Sea::raised(DVec3::X * 20.0, 10_000.0);
        let (height, period) = manual(20.0, 10_000.0);
        println!("{lake:?}, in the manual {height:.2} m, {period:.2} s");
        near(lake.wind.height, height, 0.15);
        near(lake.wind.period, period, 0.15);
        // A pond has ripples in the same gale.
        assert!(Sea::raised(DVec3::X * 20.0, 30.0).height() < 0.06);
        assert_eq!(Sea::raised(DVec3::ZERO, WIDEST).height(), 0.0);
    }

    #[test]
    fn a_storm_builds_its_sea_and_leaves_a_swell() {
        let storm = DVec3::X * 20.0;
        let mut sea = Sea::raised(DVec3::X * 4.0, WIDEST);
        let mut heights = Vec::new();
        for _ in 0..48 {
            sea.go_on(storm, WIDEST, HOUR);
            heights.push(sea.wind.height);
        }
        assert!(heights.is_sorted(), "{heights:?}");
        // After six hours of it the sea is that of the width which the manual
        // gives for them (equation II-2-35). After a day and a half it is all
        // that the wind can raise there.
        let width = (6.0 * HOUR * 20.0f64.powf(0.34) * GRAVITY.powf(0.33) / 77.23).powf(1.0 / 0.67);
        near(heights[5], manual(20.0, width).0, 0.15);
        near(heights[35], Sea::raised(storm, WIDEST).height(), 0.01);

        // It drops: hours later the waves are a swell that is as long as they
        // were, and days later they are gone.
        let (high, long) = (sea.height(), sea.wind.period);
        sea.go_on(DVec3::X * 3.0, WIDEST, 6.0 * HOUR);
        assert!(sea.swell.height > sea.wind.height, "{sea:?}");
        assert!((0.5 * high..high).contains(&sea.height()), "{sea:?}");
        near(sea.swell.period, long, 0.25);
        assert!(sea.swell.toward.dot(DVec3::X) > 0.999);
        sea.go_on(DVec3::X * 3.0, WIDEST, 120.0 * HOUR);
        assert!(sea.swell.height < 0.03 * high, "{sea:?}");
        let breeze = Sea::raised(DVec3::X * 3.0, WIDEST);
        near(sea.wind.height, breeze.height(), 0.1);
        // Over a lake it is calm again within hours.
        let mut lake = Sea::raised(storm, 5_000.0);
        lake.go_on(DVec3::ZERO, 5_000.0, 4.0 * HOUR);
        assert!(lake.height() < 0.1, "{lake:?}");
    }

    /// A wind that turns right round leaves the old waves as a swell and raises
    /// its own.
    #[test]
    fn a_wind_that_turns_takes_the_sea_along() {
        let mut sea = Sea::raised(DVec3::X * 12.0, WIDEST);
        let long = sea.wind.period;
        sea.go_on(DVec3::Z * 12.0, WIDEST, 5.0 * HOUR);
        assert!(
            sea.swell.toward.x > 0.5 && sea.swell.period > 0.8 * long,
            "{sea:?}"
        );
        sea.go_on(DVec3::Z * 12.0, WIDEST, 48.0 * HOUR);
        assert!(sea.wind.toward.z > 0.99, "{sea:?}");
        near(
            sea.wind.height,
            Sea::raised(DVec3::Z * 12.0, WIDEST).height(),
            0.02,
        );

        sea.go_on(DVec3::Z * -12.0, WIDEST, 72.0 * HOUR);
        assert!(sea.wind.toward.z < -0.99, "{sea:?}");
    }

    /// A game that runs its weather a thousand times as fast, or one that lost a
    /// second, comes to the same sea.
    #[test]
    fn the_sea_does_not_depend_on_the_steps() {
        let wind = |hour: f64| {
            let turn = hour * 0.1;
            DVec3::new(turn.cos(), 0.0, turn.sin()) * (10.0 + 6.0 * (hour * 0.3).sin())
        };
        let after = |step: f64| {
            let mut sea = Sea::default();
            let mut at = 0.0;
            while at < 40.0 * HOUR - 1.0 {
                sea.go_on(wind(at / HOUR), WIDEST, step);
                at += step;
            }
            sea
        };
        let (fine, coarse) = (after(10.0), after(600.0));
        near(coarse.wind.height, fine.wind.height, 0.02);
        near(coarse.swell.height, fine.swell.height, 0.05);
        near(coarse.wind.period, fine.wind.period, 0.02);
        assert!(coarse.wind.toward.dot(fine.wind.toward) > 0.999);
    }
}
