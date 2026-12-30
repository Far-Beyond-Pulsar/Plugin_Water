//! A water volume as scripts see it, beside its properties.
//!
//! The questions are about the water at rest: the waves are made on the GPU and
//! are not part of the answers. A volume whose surface is a mesh (a river) has
//! no water to ask about.

use glam::{DVec3, Vec3};
use pulsar_liquids::{Pool, Wet};
use pulsar_scenedb::{Entity, World, component_methods};

use crate::WaterVolumeComponent;
use crate::waters::{WATER, placed};

/// The water under, at or over `point`; none beside it.
fn over(world: &World, instance: Entity, point: Vec3) -> Result<Option<Wet>, String> {
    let placed = placed(world)
        .find(|placed| placed.instance == instance)
        .ok_or("the water volume is off")?;
    if placed.mesh {
        return Err("a water surface given as a mesh has no depth to ask about".into());
    }
    let pool = Pool {
        object: instance,
        liquid: WATER,
        surface: placed.place.surface,
        basin: placed.place.basin,
        flow: DVec3::ZERO,
        density: 1000.0,
    };
    Ok(pool.at(point.as_dvec3()))
}

#[component_methods]
impl WaterVolumeComponent {
    /// Whether `point` is under this water.
    #[world_method(pure, category = "Water")]
    fn contains(world: &World, entity: Entity, point: Vec3) -> Result<bool, String> {
        Ok(over(world, entity, point)?.is_some_and(|wet| wet.depth > 0.0))
    }

    /// Metres `point` is under the surface, negative over it, 0 beside the
    /// water.
    #[world_method(pure, category = "Water")]
    fn depth_at(world: &World, entity: Entity, point: Vec3) -> Result<f64, String> {
        Ok(over(world, entity, point)?.map_or(0.0, |wet| wet.depth))
    }

    /// The place on the surface straight over or under `point`.
    #[world_method(pure, category = "Water")]
    fn surface_point(world: &World, entity: Entity, point: Vec3) -> Result<Vec3, String> {
        let wet = over(world, entity, point)?.ok_or("there is no water over or under there")?;
        Ok((point.as_dvec3() + wet.up * wet.depth).as_vec3())
    }

    /// Blows this water with its own wind toward `direction` (in the XZ plane)
    /// at `speed` metres a second, in place of the level's.
    #[world_method(category = "Water")]
    fn set_wind(
        world: &mut World,
        entity: Entity,
        direction: Vec3,
        speed: f32,
    ) -> Result<(), String> {
        let mut volume = world
            .get_mut::<WaterVolumeComponent>(entity)
            .ok_or("WaterVolumeComponent is missing")?;
        let toward = glam::Vec2::new(direction.x, direction.z).normalize_or_zero();
        volume.use_global_wind = false;
        volume.wind_direction_x = toward.x;
        volume.wind_direction_z = toward.y;
        volume.wind_strength = speed.max(0.0);
        Ok(())
    }

    /// Gives this water back to the level's wind.
    #[world_method(category = "Water")]
    fn follow_level_wind(world: &mut World, entity: Entity) -> Result<(), String> {
        let mut volume = world
            .get_mut::<WaterVolumeComponent>(entity)
            .ok_or("WaterVolumeComponent is missing")?;
        volume.use_global_wind = true;
        Ok(())
    }
}
