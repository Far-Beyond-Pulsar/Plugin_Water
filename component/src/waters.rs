//! Where a volume's water is, for whatever floats or swims in it
//! ([`pulsar_liquids`]) and for what draws it ([`publish_rounds`],
//! [`publish_changes`]).
//!
//! On a planet a volume lies as the ground there does: its surface is round
//! the planet's centre. An ocean goes all the way round it, at the height its
//! object is, or at the planet's ground where that is the planet itself. A lake
//! is as high as its object, and its box stands on the ground.

use glam::{DMat4, DQuat, DVec3};
use helio_water_api::chart::Chart;
use pulsar_gravity::{Gravity, Well};
use pulsar_liquids::{Basin, Liquid, Liquids, Pool, Surface};
use pulsar_scene_model::attachments::{self, ComponentOwner};
use pulsar_scene_model::hierarchy_transform::world_matrix_of;
use pulsar_scenedb::{Entity, World};

use crate::WaterVolumeComponent;

/// Which liquid it is.
pub const WATER: Liquid = Liquid::named("water");
/// An object closer to a planet's centre than this share of its radius is the
/// planet, not something on it.
const INSIDE: f64 = 0.5;

/// Where the water of a volume is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub surface: Surface,
    /// Upright there, headed as its object is. Flat water is not turned.
    pub rotation: DQuat,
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
        rotation,
        basin,
        below: half.y + rise,
        above: half.y - rise,
    }
}

/// How the waves lie on the water of `place`, round `at`: over the world's x and z
/// where it is flat.
pub fn chart(place: &Place, at: DVec3) -> Chart {
    match (place.surface, place.basin) {
        (Surface::Flat(_), _) => Chart::laid(DQuat::IDENTITY),
        (Surface::Round { .. }, Some(basin)) => Chart::laid(basin.rotation),
        (Surface::Round { centre, radius }, None) => {
            Chart::of_sea((at - centre).try_normalize().unwrap_or(DVec3::Y), radius)
        }
    }
}

/// What a volume is, and where.
pub(crate) struct Placed<'a> {
    pub instance: Entity,
    pub object: Entity,
    pub volume: &'a WaterVolumeComponent,
    pub place: Place,
    /// Its surface is a mesh.
    pub mesh: bool,
}

/// Every enabled volume in `world`.
pub(crate) fn placed(world: &World) -> impl Iterator<Item = Placed<'_>> {
    let mut gravity = None;
    let volumes = world.query::<(&WaterVolumeComponent, &ComponentOwner)>();
    volumes.filter_map(move |(instance, (volume, owner))| {
        if !volume.enabled || !attachments::is_enabled(world, instance) {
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
            mesh: volume.has_surface_mesh() || !volume.surface_file.trim().is_empty(),
        })
    })
}

impl Placed<'_> {
    /// Its water, lying still.
    pub fn pool(&self) -> Pool {
        Pool {
            object: self.object,
            liquid: WATER,
            surface: self.place.surface,
            basin: self.place.basin,
            flow: DVec3::ZERO,
            density: f64::from(self.volume.liquid_density),
        }
    }
}

/// The water of every volume in `world`. One whose surface is a mesh has none:
/// the mesh says how it looks, not what is under it.
pub fn waters(world: &World, waters: &mut Liquids) {
    let still = placed(world).filter(|placed| !placed.mesh);
    waters.still.extend(still.map(|placed| placed.pool()));
}

/// The volumes whose water is round, for the pass that draws them. The sea and
/// the lakes of a planet wait for its ground
/// ([`undrawn`](pulsar_solids::SolidSource::undrawn)): alone they would be a
/// ball of water. Also says what the Problems panel should about the level's
/// water.
#[cfg(feature = "gpu")]
pub fn publish_rounds(
    world: &World,
    _problems: &mut Vec<String>,
) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
    crate::findings::report(world);
    let mut rounds: Vec<_> = placed(world).filter_map(|placed| round(&placed)).collect();
    if rounds.is_empty() {
        return None;
    }
    for (_, solid) in pulsar_solids::sources(world) {
        if let Some(ground) = solid.source.undrawn() {
            rounds.iter_mut().for_each(|water| wait(water, &ground));
        }
    }
    Some(std::sync::Arc::new(rounds))
}

/// What was done to the volumes' water ([`helio_water_api::SurfaceChange`]), for
/// the pass that draws them. A mesh shows it by itself.
#[cfg(feature = "gpu")]
pub fn publish_changes(
    world: &World,
    _problems: &mut Vec<String>,
) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
    use helio_water_api::SurfaceChange;
    let mut changes = world.query::<&SurfaceChange>().peekable();
    changes.peek()?;
    let rows: std::collections::HashMap<Entity, u32> = placed(world)
        .filter(|placed| !placed.mesh)
        .map(|placed| (placed.object, placed.instance.index()))
        .collect();
    let changed: Vec<_> = changes
        .filter_map(|(object, change)| {
            let at = world_matrix_of(world, object)?;
            let (_, rotation, position) = at.to_scale_rotation_translation();
            Some(helio_pass_water_sim::ChangedWater {
                row: *rows.get(&change.of)?,
                position,
                rotation,
                squares: change.squares.clone(),
                behind: change.behind,
            })
        })
        .collect();
    (!changed.is_empty()).then(|| std::sync::Arc::new(changed) as _)
}

/// Leaves nothing to draw of `water` if it is on the planet whose ground will
/// be in `ground`: it becomes a lake without a size, since a volume that is left
/// out is drawn flat. What a mesh shows (a river) stays.
#[cfg(feature = "gpu")]
fn wait(water: &mut helio_pass_water_sim::RoundWater, ground: &pulsar_solids::Region) {
    use helio_pass_water_sim::{Extent, Lake};
    // (Not of a ground without an end, which has no middle.)
    let middle = (ground.min + ground.max) * 0.5;
    let on_it = middle.distance(water.centre) < INSIDE * water.radius;
    let rotation = match water.extent {
        Extent::Sea => DQuat::IDENTITY,
        Extent::Lake(lake) => lake.rotation,
        Extent::Mesh(_) => return,
    };
    if on_it {
        let half = glam::DVec2::ZERO;
        water.extent = Extent::Lake(Lake { rotation, half });
        (water.below, water.above) = (0.0, 0.0);
        water.caustics = false;
    }
}

#[cfg(feature = "gpu")]
fn round(placed: &Placed) -> Option<helio_pass_water_sim::RoundWater> {
    use helio_pass_water_sim::Extent;
    let Place {
        surface,
        rotation,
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
        extent: match basin {
            _ if placed.mesh => Extent::Mesh(rotation),
            Some(basin) => Extent::Lake(helio_pass_water_sim::Lake {
                rotation: basin.rotation,
                half: glam::DVec2::new(basin.half.x, basin.half.z),
            }),
            None => Extent::Sea,
        },
        waves: placed.volume.waves(),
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
    fn what_floats_is_told_how_heavy_the_water_is() {
        let brine = WaterVolumeComponent {
            liquid_density: 1200.0,
            ..Default::default()
        };
        let weighs = |volume: &WaterVolumeComponent| {
            let placed = Placed {
                instance: Entity::DANGLING,
                object: Entity::DANGLING,
                volume,
                place: at(volume, DVec3::ZERO, &Gravity::default()),
                mesh: false,
            };
            placed.pool().density
        };
        assert_eq!(weighs(&brine), 1200.0);
        assert_eq!(weighs(&WaterVolumeComponent::default()), 1000.0);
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

    #[cfg(feature = "gpu")]
    #[test]
    fn a_sea_waits_for_the_ground_of_its_own_planet() {
        use helio_pass_water_sim::{Extent, RoundWater};
        use pulsar_solids::Region;
        let centre = planet().wells[0].centre;
        let sea = RoundWater {
            row: 3,
            centre,
            radius: RADIUS,
            below: 100.0,
            above: 100.0,
            extent: Extent::Sea,
            waves: 1.0,
            caustics: true,
        };
        let waits_for = |ground: Region| {
            let mut water = sea;
            wait(&mut water, &ground);
            assert_eq!(water.row, sea.row, "it stays round");
            match water.extent {
                Extent::Lake(lake) => {
                    assert_eq!((lake.half, water.below, water.caustics), Default::default());
                    true
                }
                _ => {
                    assert_eq!(water, sea);
                    false
                }
            }
        };
        assert!(waits_for(Region::around(centre, DVec3::splat(RADIUS))));
        // A moon's ground, and a plain without an end.
        let moon = centre + DVec3::X * 60.0 * RADIUS;
        assert!(!waits_for(Region::around(moon, DVec3::splat(RADIUS))));
        assert!(!waits_for(Region::EVERYWHERE));
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn a_mesh_on_a_planet_stands_as_its_object_does() {
        use helio_pass_water_sim::Extent;
        let sheet = WaterVolumeComponent {
            bounded: true,
            ..Default::default()
        };
        let middle = planet().wells[0].centre + DVec3::Z * (RADIUS + 20.0);
        let turn = DQuat::from_rotation_arc(DVec3::Y, DVec3::Z) * DQuat::from_rotation_y(1.0);
        let mut placed = Placed {
            instance: Entity::DANGLING,
            object: Entity::DANGLING,
            volume: &sheet,
            place: place(
                &sheet,
                DMat4::from_rotation_translation(turn, middle),
                &planet(),
            ),
            mesh: true,
        };
        let Extent::Mesh(stands) = round(&placed).unwrap().extent else {
            panic!("a surface with a mesh is drawn as one");
        };
        assert!(stands.angle_between(turn) < 1e-6);
        placed.mesh = false;
        assert!(matches!(round(&placed).unwrap().extent, Extent::Lake(_)));
    }
}
