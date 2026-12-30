//! The time that the waves go by.
//!
//! Where each wave is follows from the time alone, so a server, its players and the
//! renderer need the same one. It goes on with the game's ticks, and stands while the
//! game is paused. A player's comes from the server ([`crate::online`]).

use parking_lot::Mutex;
use pulsar_scenedb::World;

/// Of a world. None while nobody plays in it.
#[derive(Default)]
struct WaveClock(Mutex<Option<f64>>);

/// Goes on by `passed` seconds, or stops when nobody plays.
pub(crate) fn go_on(world: &World, passed: Option<f64>) {
    let clock = world.extension::<WaveClock>();
    let mut now = clock.0.lock();
    *now = passed.map(|passed| now.unwrap_or(0.0) + passed);
}

/// It is so late, as the server says.
pub(crate) fn set(world: &World, seconds: f64) {
    *world.extension::<WaveClock>().0.lock() = Some(seconds);
}

/// Seconds that the waves have gone on. None in the editor.
pub fn seconds(world: &World) -> Option<f64> {
    *world.extension::<WaveClock>().0.lock()
}

pub fn is_running(world: &World) -> bool {
    seconds(world).is_some()
}
