//! The waves of a game with several players: everybody has the server's.
//!
//! The server says what time the waves go by ([`CLOCK_EVERY`]), and of each water
//! that follows the weather which waves it has, when they changed by more than nobody
//! sees. From the same time and the same waves every machine makes the same surface
//! by itself. A player's own weather no longer counts then: it is that of where the
//! player is, and so it is another for each of them.

use std::collections::HashMap;

use helio_water_api::spectrum::WaveTrain;
use parking_lot::Mutex;
use pulsar_class::replication::has_authority;
use pulsar_scene_model::attachments;
use pulsar_scenedb::{Entity, World};

use crate::sea::Raised;
use crate::{WaterVolumeComponent, clock};

/// Seconds between two words on the time.
const CLOCK_EVERY: f64 = 10.0;
/// The key of those. No water has it.
const CLOCK: u64 = 0;

/// What a server's players were told.
#[derive(Default)]
struct Told(Mutex<Known>);

#[derive(Default)]
struct Known {
    clock: Option<f64>,
    waters: HashMap<u64, [WaveTrain; 2]>,
}

/// The server's waves, for its players.
pub fn news(world: &World, anew: bool, say: &mut dyn FnMut(u64, Vec<u8>)) {
    let told = world.extension::<Told>();
    let mut told = told.0.lock();
    if anew {
        *told = Known::default();
    }
    let Some(now) = clock::seconds(world) else {
        return;
    };
    // A world with no water has nothing to say, not even the time.
    if told.waters.is_empty() && world.query::<&WaterVolumeComponent>().next().is_none() {
        return;
    }
    let is_due = |at: f64| !(0.0..CLOCK_EVERY).contains(&(now - at));
    if told.clock.is_none_or(is_due) {
        told.clock = Some(now);
        say(CLOCK, now.to_le_bytes().to_vec());
    }
    let mut gone = std::mem::take(&mut told.waters);
    for (instance, raised) in world.query::<&Raised>() {
        let Some(key) = attachments::shared_key(world, instance).filter(|key| *key != CLOCK) else {
            continue;
        };
        let was = gone.remove(&key);
        if was != Some(raised.trains) {
            say(key, write(&raised.trains));
        }
        told.waters.insert(key, raised.trains);
    }
    for key in gone.into_keys() {
        say(key, Vec::new());
    }
}

fn write(trains: &[WaveTrain; 2]) -> Vec<u8> {
    let numbers = trains.iter();
    let numbers = numbers.flat_map(|train| [train.height, train.period, train.toward_degrees]);
    numbers.flat_map(f32::to_le_bytes).collect()
}

fn read(piece: &[u8]) -> Option<[WaveTrain; 2]> {
    let numbers: Vec<f32> = { piece.chunks_exact(4) }
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four bytes")))
        .collect();
    let is_sound = piece.len() == 24 && numbers.iter().all(|number| number.is_finite());
    is_sound.then(|| {
        std::array::from_fn(|train| WaveTrain {
            height: numbers[3 * train].clamp(0.0, 100.0),
            period: numbers[3 * train + 1].clamp(0.1, 1000.0),
            toward_degrees: numbers[3 * train + 2],
        })
    })
}

/// What the server said of its waves, on a player's machine.
pub fn hear(world: &mut World, key: u64, piece: &[u8]) -> Result<bool, String> {
    if has_authority(world) {
        return Err("only players are told".into());
    }
    let wrong = || "these are no waves".to_string();
    if key == CLOCK {
        let now = piece.try_into().map(f64::from_le_bytes);
        let now = now.ok().filter(|now| now.is_finite()).ok_or_else(wrong)?;
        // Its word took a moment to arrive, and so did where it has its boats.
        clock::set(world, now);
        return Ok(true);
    }
    let waters: Vec<Entity> = { world.query::<&WaterVolumeComponent>() }
        .map(|(instance, _)| instance)
        .collect();
    let is_it = |instance: &Entity| attachments::shared_key(world, *instance) == Some(key);
    let Some(instance) = waters.into_iter().find(is_it) else {
        // Nothing to take from a water that is not here.
        return Ok(piece.is_empty());
    };
    if piece.is_empty() {
        world.remove::<Raised>(instance);
    } else {
        world.insert(instance, Raised::told(read(piece).ok_or_else(wrong)?));
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_world_without_water_tells_its_players_nothing() {
        let mut world = World::new();
        clock::set(&mut world, 1.0);
        let mut said = 0;
        news(&world, true, &mut |_, _| said += 1);
        assert_eq!(said, 0);
    }
}
