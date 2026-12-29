//! Draws the surfaces other plugins simulate ([`helio_water_api::live`]): a
//! water volume on the surface's object, given the mesh whenever it changes.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use helio_water_api::{LiveSurface, SurfaceLook};
use pulsar_scene_model::attachments::enabled_components_of;
use pulsar_scenedb::phase::SimulateB;
use pulsar_scenedb::{Entity, Subsystem, World};

use crate::{WaterSurfaceKey, WaterVolumeComponent};

/// The key of a surface no other had. The high half keeps it apart from the
/// keys of surface files, whose low half is a size in bytes.
fn next_key() -> WaterSurfaceKey {
    static MADE: AtomicU64 = AtomicU64::new(1);
    const LIVE: u128 = 0x6c69_7665 << 96;
    WaterSurfaceKey(LIVE | u128::from(MADE.fetch_add(1, Ordering::Relaxed)))
}

/// A volume with nothing of its own to draw but the mesh it is given.
fn volume(look: &SurfaceLook) -> WaterVolumeComponent {
    WaterVolumeComponent {
        size: [1.0; 3],
        bounded: true,
        follows_weather: false,
        wave_amplitude: look.ripples,
        water_color: look.color,
        extinction: look.extinction,
        glow: look.glow,
        crust: look.crust,
        foam_amount: look.foam,
        caustics_enabled: false,
        ..WaterVolumeComponent::default()
    }
}

/// Gives every live surface its volume and its mesh, once a frame a renderer
/// draws, in play or not: after the game moved the surfaces, and after the
/// scene subsystems that publish them (in `simulate_a`).
#[derive(Default)]
pub struct LiveSurfaces;

impl LiveSurfaces {
    pub const NAME: &'static str = "pulsar.water.live_surfaces";
}

impl Subsystem for LiveSurfaces {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn simulate_b(&mut self, world: &mut World, _witness: &SimulateB) {
        draw(world);
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn draw(world: &mut World) {
    let surfaces: Vec<(Entity, LiveSurface)> = world
        .query::<&LiveSurface>()
        .map(|(entity, surface)| (entity, surface.clone()))
        .collect();
    if surfaces.is_empty() {
        return;
    }
    profiling::profile_scope!("Water::LiveSurfaces");
    for (entity, surface) in surfaces {
        let volumes = enabled_components_of::<WaterVolumeComponent>(world, entity);
        let instance = match volumes.first() {
            Some((_, volume))
                if shows(volume, &surface) && volume.surface_behind == surface.behind =>
            {
                continue;
            }
            Some((instance, _)) => *instance,
            None => match pulsar_world_registry::attach_value(world, entity, volume(&surface.look))
            {
                Ok(instance) => instance,
                Err(error) => {
                    tracing::warn!("a live water surface is not drawn: {error:?}");
                    continue;
                }
            },
        };
        if let Some(mut volume) = world.get_mut::<WaterVolumeComponent>(instance) {
            show(&mut volume, &surface);
        }
    }
}

fn shows(volume: &WaterVolumeComponent, surface: &LiveSurface) -> bool {
    Arc::ptr_eq(&volume.surface_vertices, &surface.vertices)
}

fn show(volume: &mut WaterVolumeComponent, surface: &LiveSurface) {
    if !shows(volume, surface) {
        volume.set_surface(
            next_key(),
            surface.vertices.clone(),
            surface.indices.clone(),
        );
    }
    volume.surface_behind = surface.behind;
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_water_api::SurfaceVertex;

    fn surface(height: f32) -> LiveSurface {
        LiveSurface {
            vertices: [[0.0, height, 0.0], [0.0, height, 1.0], [1.0, height, 0.0]]
                .map(|place| SurfaceVertex::new(place, 1.0))
                .into(),
            indices: Arc::from([0, 1, 2]),
            look: SurfaceLook {
                color: [0.1, 0.2, 0.3],
                extinction: [1.0; 3],
                glow: [5.0, 1.0, 0.0],
                crust: 0.5,
                foam: 0.0,
                ripples: 0.0,
            },
            behind: 0.0,
        }
    }

    #[test]
    fn a_volume_takes_the_mesh_that_is_there_now() {
        let mut volume = volume(&surface(1.0).look);
        assert!(!volume.has_surface_mesh());
        let mut keys = vec![volume.surface_key];
        for height in [1.0, 2.0] {
            let surface = surface(height);
            show(&mut volume, &surface);
            assert!(shows(&volume, &surface) && volume.has_surface_mesh());
            assert!(
                !keys.contains(&volume.surface_key),
                "a mesh the GPU does not hold yet"
            );
            keys.push(volume.surface_key);
        }
        // The same mesh a frame later is not sent again.
        let later = LiveSurface {
            vertices: volume.surface_vertices.clone(),
            behind: 0.02,
            ..surface(2.0)
        };
        show(&mut volume, &later);
        assert_eq!(volume.surface_key, *keys.last().unwrap());
        assert_eq!(volume.local_gpu().fog_params[3], 0.02);
        assert!(
            !shows(&volume, &surface(2.0)),
            "another mesh, though it is the same"
        );
        assert_eq!(volume.water_color, [0.1, 0.2, 0.3]);
        assert_eq!(volume.local_gpu().glow_source, [5.0, 1.0, 0.0, 0.0]);
        assert_eq!(volume.local_gpu().shadow_params[1], 0.5);
    }
}
