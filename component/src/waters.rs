//! Where a volume's water is, for whatever floats or swims in it
//! ([`pulsar_waters`]).
//!
//! On a planet a volume lies as the ground there does: its surface is round
//! the planet's centre. An ocean goes all the way round it, at the height its
//! object is, or at the planet's ground where that is the planet itself. A lake
//! is as high as its object, and its box stands on the ground.

use glam::{DQuat, DVec3};
use pulsar_gravity::{Gravity, Well};
use pulsar_scene_model::attachments::{self, ComponentOwner};
use pulsar_scene_model::hierarchy_transform::world_transform_of;
use pulsar_scenedb::World;
use pulsar_waters::{Basin, FRESH, Liquid, Surface, Water, Waters};

use crate::WaterVolumeComponent;

/// An object closer to a planet's centre than this share of its radius is the
/// planet, not something on it.
const INSIDE: f64 = 0.5;

/// Where a volume is that an object at `position` with `scale` has.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub surface: Surface,
    /// None for an ocean.
    pub basin: Option<Basin>,
}

/// The planet that pulls at `position`.
fn planet(gravity: &Gravity, position: DVec3) -> Option<Well> {
    let inside = |well: &&Well| well.centre.distance(position) < INSIDE * well.radius;
    let around = gravity.wells.iter().find(inside);
    around.or_else(|| gravity.puller(position)).copied()
}

/// Where the water of `volume` is.
pub fn place(
    volume: &WaterVolumeComponent,
    position: DVec3,
    scale: DVec3,
    gravity: &Gravity,
) -> Place {
    let rise = f64::from(volume.surface_height_offset) * scale.y;
    let half = glam::Vec3::from(volume.size).as_dvec3() * scale.abs() * 0.5;
    let planet = planet(gravity, position);
    let surface = match planet {
        None => Surface::Flat(position.y + rise),
        Some(well) => {
            let out = position.distance(well.centre);
            let height = if out < INSIDE * well.radius {
                well.radius
            } else {
                out
            };
            Surface::Round {
                centre: well.centre,
                radius: height + rise,
            }
        }
    };
    let up = planet.and_then(|well| (position - well.centre).try_normalize());
    let basin = volume.bounded.then(|| Basin {
        middle: position,
        rotation: DQuat::from_rotation_arc(DVec3::Y, up.unwrap_or(DVec3::Y)),
        half,
    });
    Place { surface, basin }
}

/// Every enabled volume in `world`. One whose surface is a file's has none: the
/// file says how it looks, not what is under it.
pub fn waters(world: &World, waters: &mut Waters) {
    let volumes = world.query::<(&WaterVolumeComponent, &ComponentOwner)>();
    let mut gravity = None;
    for (instance, (volume, owner)) in volumes {
        let live = volume.enabled && volume.surface_file.trim().is_empty();
        if !live || !attachments::is_enabled(world, instance) {
            continue;
        }
        let object = owner.entity();
        let Some(at) = world_transform_of(world, object) else {
            continue;
        };
        // Which planets there are is all that is asked: the level's own pull
        // makes nothing round.
        let gravity = gravity.get_or_insert_with(|| Gravity {
            wells: pulsar_gravity::wells(world),
            ..Gravity::default()
        });
        let scale = glam::Vec3::from(at.scale).as_dvec3();
        let place = place(volume, at.position.into(), scale, gravity);
        waters.still.push(Water {
            object,
            liquid: Liquid::WATER,
            surface: place.surface,
            basin: place.basin,
            flow: DVec3::ZERO,
            density: FRESH,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pulsar_scenedb::Entity;

    const RADIUS: f64 = 6.4e6;

    fn planet() -> Gravity {
        Gravity {
            wells: vec![Well {
                object: Entity::DANGLING,
                centre: DVec3::new(0.0, -RADIUS, 0.0),
                radius: RADIUS,
                pull: 9.81,
                reach: 2.0 * RADIUS,
            }],
            ..Gravity::default()
        }
    }

    fn at(volume: &WaterVolumeComponent, position: DVec3, gravity: &Gravity) -> Place {
        place(volume, position, DVec3::ONE, gravity)
    }

    #[test]
    fn without_a_planet_water_is_flat_at_its_objects_height() {
        let ocean = WaterVolumeComponent {
            surface_height_offset: 2.0,
            ..Default::default()
        };
        let flat = at(&ocean, DVec3::new(5.0, 10.0, 0.0), &Gravity::default());
        assert_eq!(flat.surface, Surface::Flat(12.0));
        assert_eq!(flat.basin, None);
    }

    #[test]
    fn an_ocean_on_a_planet_goes_round_it() {
        let ocean = WaterVolumeComponent::default();
        let centre = planet().wells[0].centre;
        let round = |position: DVec3| match at(&ocean, position, &planet()).surface {
            Surface::Round { centre: c, radius } if c == centre => radius,
            other => panic!("{other:?}"),
        };
        // Through its object, wherever on the planet that is.
        assert_eq!(round(DVec3::Y * 30.0), RADIUS + 30.0);
        assert_eq!(round(centre + DVec3::X * (RADIUS - 100.0)), RADIUS - 100.0);
        // The planet's own is at its ground.
        assert_eq!(round(centre), RADIUS);
        assert_eq!(round(centre + DVec3::X * 1.0), RADIUS);
        // Far out in space it is flat again.
        let far = at(&ocean, DVec3::Y * 5.0 * RADIUS, &planet());
        assert!(matches!(far.surface, Surface::Flat(_)));
    }

    #[test]
    fn a_lake_on_a_planets_side_stands_on_the_ground_there() {
        let lake = WaterVolumeComponent {
            bounded: true,
            size: [40.0, 10.0, 20.0],
            surface_height_offset: 4.0,
            ..Default::default()
        };
        let centre = planet().wells[0].centre;
        let middle = centre + DVec3::Z * (RADIUS + 500.0);
        let place = at(&lake, middle, &planet());
        let basin = place.basin.unwrap();
        assert!((basin.rotation * DVec3::Y - DVec3::Z).length() < 1e-9);
        assert_eq!(basin.half, DVec3::new(20.0, 5.0, 10.0));
        let radius = RADIUS + 504.0;
        assert_eq!(place.surface, Surface::Round { centre, radius });
    }
}
