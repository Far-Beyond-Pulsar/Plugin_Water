//! Where a volume's water is, for whatever floats or swims in it
//! ([`pulsar_liquids`]) and for what draws it ([`publish_rounds`]).
//!
//! On a planet a volume lies as the ground there does: its surface is round
//! the planet's centre. An ocean goes all the way round it, at the height its
//! object is, or at the planet's ground where that is the planet itself. A lake
//! is as high as its object, and its box stands on the ground.

use glam::{DMat4, DQuat, DVec3};
use pulsar_gravity::{Gravity, Well};
use pulsar_liquids::{Basin, Liquid, Liquids, Pool, Surface};
use pulsar_scene_model::attachments::{self, ComponentOwner};
use pulsar_scene_model::hierarchy_transform::world_matrix_of;
use pulsar_scenedb::{Entity, World};

use crate::WaterVolumeComponent;

/// Which liquid it is.
pub const WATER: Liquid = Liquid::named("water");
/// What a cubic metre of fresh water weighs, kg.
const FRESH: f64 = 1000.0;

/// An object closer to a planet's centre than this share of its radius is the
/// planet, not something on it.
const INSIDE: f64 = 0.5;

/// Where the water of a volume is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub surface: Surface,
    /// None for an ocean.
    pub basin: Option<Basin>,
    /// How far below and above the water at rest the volume goes.
    pub below: f64,
    pub above: f64,
}

/// The planet that pulls at `position`.
fn planet(gravity: &Gravity, position: DVec3) -> Option<Well> {
    let inside = |well: &&Well| well.centre.distance(position) < INSIDE * well.radius;
    let around = gravity.wells.iter().find(inside);
    around.or_else(|| gravity.puller(position)).copied()
}

/// Where the water of `volume` is, whose object `at` takes to the world.
pub fn place(volume: &WaterVolumeComponent, at: DMat4, gravity: &Gravity) -> Place {
    let (scale, turn, position) = at.to_scale_rotation_translation();
    let rise = f64::from(volume.surface_height_offset) * scale.y.abs();
    let size = glam::Vec3::from(volume.size).as_dvec3() * 0.5;
    let planet = planet(gravity, position);
    let (surface, rotation, half) = match planet {
        // Flat water is drawn in the box along the world's axes that its own
        // turned one fits in.
        None => {
            let axes = [at.x_axis, at.y_axis, at.z_axis].map(|axis| axis.truncate().abs());
            let half = axes[0] * size.x + axes[1] * size.y + axes[2] * size.z;
            (Surface::Flat(position.y + rise), DQuat::IDENTITY, half)
        }
        Some(well) => {
            let out = position - well.centre;
            let height = if out.length() < INSIDE * well.radius {
                well.radius
            } else {
                out.length()
            };
            let surface = Surface::Round {
                centre: well.centre,
                radius: height + rise,
            };
            // On the ground there, headed as its object is.
            let up = out.try_normalize().unwrap_or(DVec3::Y);
            let stands = DQuat::from_rotation_arc((turn * DVec3::Y).normalize(), up) * turn;
            (surface, stands, size * scale.abs())
        }
    };
    let basin = volume.bounded.then_some(Basin {
        middle: position,
        rotation,
        half,
    });
    Place {
        surface,
        basin,
        below: half.y + rise,
        above: half.y - rise,
    }
}

/// What a volume is, and where.
struct Placed<'a> {
    instance: Entity,
    object: Entity,
    volume: &'a WaterVolumeComponent,
    place: Place,
}

/// Every enabled volume in `world`. One whose surface is a mesh is not here:
/// the mesh says how it looks, not what is under it.
fn placed(world: &World) -> impl Iterator<Item = Placed<'_>> {
    let mut gravity = None;
    let volumes = world.query::<(&WaterVolumeComponent, &ComponentOwner)>();
    volumes.filter_map(move |(instance, (volume, owner))| {
        let mesh = volume.has_surface_mesh() || !volume.surface_file.trim().is_empty();
        if !volume.enabled || mesh || !attachments::is_enabled(world, instance) {
            return None;
        }
        let object = owner.entity();
        let at = world_matrix_of(world, object)?;
        // Which planets there are is all that is asked: the level's own pull
        // makes nothing round.
        let gravity = gravity.get_or_insert_with(|| Gravity {
            wells: pulsar_gravity::wells(world),
            ..Gravity::default()
        });
        Some(Placed {
            instance,
            object,
            volume,
            place: place(volume, at, gravity),
        })
    })
}

/// The water of every volume in `world`.
pub fn waters(world: &World, waters: &mut Liquids) {
    waters.still.extend(placed(world).map(|placed| Pool {
        object: placed.object,
        liquid: WATER,
        surface: placed.place.surface,
        basin: placed.place.basin,
        flow: DVec3::ZERO,
        density: FRESH,
    }));
}

/// The volumes whose water is round, for the pass that draws them.
#[cfg(feature = "gpu")]
pub fn publish_rounds(
    world: &World,
    _problems: &mut Vec<String>,
) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
    let rounds: Vec<_> = placed(world).filter_map(|placed| round(&placed)).collect();
    if rounds.is_empty() {
        return None;
    }
    Some(std::sync::Arc::new(rounds))
}

#[cfg(feature = "gpu")]
fn round(placed: &Placed) -> Option<helio_pass_water_sim::RoundWater> {
    let Place {
        surface,
        basin,
        below,
        above,
    } = placed.place;
    let Surface::Round { centre, radius } = surface else {
        return None;
    };
    Some(helio_pass_water_sim::RoundWater {
        row: placed.instance.index(),
        centre,
        radius,
        below,
        above,
        lake: basin.map(|basin| helio_pass_water_sim::Lake {
            rotation: basin.rotation,
            half: glam::DVec2::new(basin.half.x, basin.half.z),
        }),
        waves: placed.volume.wave_amplitude,
        caustics: placed.volume.caustics_enabled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
        place(volume, DMat4::from_translation(position), gravity)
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
    fn a_turned_flat_lake_is_the_box_it_fits_in() {
        let lake = WaterVolumeComponent {
            bounded: true,
            size: [20.0, 4.0, 6.0],
            ..Default::default()
        };
        let turned = DMat4::from_rotation_y(std::f64::consts::FRAC_PI_2);
        let basin = place(&lake, turned, &Gravity::default()).basin.unwrap();
        assert!((basin.half - DVec3::new(3.0, 2.0, 10.0)).length() < 1e-9);
        assert_eq!(basin.rotation, DQuat::IDENTITY);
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
        assert_eq!((place.below, place.above), (9.0, 1.0));

        // Headed as its object, whichever way that stands.
        let turn = DQuat::from_rotation_arc(DVec3::Y, DVec3::Z) * DQuat::from_rotation_y(1.0);
        let at = DMat4::from_rotation_translation(turn, middle);
        let basin = super::place(&lake, at, &planet()).basin.unwrap();
        assert!(basin.rotation.angle_between(turn) < 1e-6);
    }
}
