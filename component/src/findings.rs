//! What the Problems panel says of a level's water: the volumes past the
//! number the renderer draws, and caves that hold water because nothing
//! simulates them.
//!
//! Published when the level's waters are ([`crate::waters::publish_rounds`]),
//! so it follows what the viewport shows.

use pulsar_findings::{Action, Category, Finding, Severity};
use pulsar_scene_model::components::Name;
use pulsar_scenedb::World;

use helio_pass_water_sim::scene_rows::MAX_WATER_VOLUMES;

use crate::waters::{Placed, placed};

/// The plugin that keeps caves below the water dry while a game plays.
const FLUIDS: &str = "pulsar.fluids";
/// The names listed of the volumes that are not drawn.
const LISTED: usize = 5;

/// Publishes what `world`'s water has to say, under a source of its own: a
/// world without water takes back only what it said itself.
pub(crate) fn report(world: &World) {
    let source = format!("Water#{world:p}");
    let dry_caves = pulsar_plugins::is_enabled(FLUIDS);
    pulsar_findings::publish(&source, findings(world, dry_caves));
}

fn findings(world: &World, dry_caves: bool) -> Vec<Finding> {
    // What the row join packs: the shown volumes with a size, in the order of
    // their components.
    let mut drawn: Vec<Placed> = placed(world)
        .filter(|placed| {
            placed.volume.size != [0.0; 3]
                && pulsar_scene_model::shown::is_shown(world, placed.object)
        })
        .collect();
    let mut out = Vec::new();
    // Still water is what swims and fog read, a cave under it too.
    if !dry_caves && drawn.iter().any(|placed| !placed.mesh) {
        out.push(
            Finding::new(
                "caves-hold-water",
                Category::Project,
                Severity::Warning,
                "Caves and basements under the water are full of it",
            )
            .detail(
                "The Fluids plugin is off, so all the space under a sea, or in a lake's box, \
                 is water: dug-out caves look, swim and sound flooded. Enable Fluids to keep \
                 what the water cannot reach dry while the game plays.",
            )
            .subject("Water")
            .action(
                "Open Plugins",
                Action::OpenWindow {
                    name: "PluginManagerWindow",
                },
            ),
        );
    }
    let most = MAX_WATER_VOLUMES as usize;
    if drawn.len() > most {
        drawn.sort_by_key(|placed| placed.instance.index());
        let left_out = &drawn[most..];
        let mut names: Vec<&str> = left_out
            .iter()
            .take(LISTED)
            .map(|placed| {
                world
                    .get::<Name>(placed.object)
                    .map_or("an unnamed object", |name| name.0.as_str())
            })
            .collect();
        if left_out.len() > LISTED {
            names.push("others");
        }
        out.push(
            Finding::new(
                "too-many-water-volumes",
                Category::Project,
                Severity::Warning,
                "Some water is not drawn",
            )
            .detail(format!(
                "Only {most} water volumes are drawn at once, rivers and other surface meshes \
                 included, and the level shows {}. Not drawn: {}. Delete, hide or disable some, \
                 or join rivers into one surface.",
                drawn.len(),
                names.join(", "),
            ))
            .subject("Water"),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WaterVolumeComponent;
    use pulsar_scene_model::attachments::{NewInstance, spawn_instance};
    use pulsar_scene_model::components::Visibility;
    use pulsar_scene_model::{SpawnObject, world_ext::SceneWorldExt};
    use pulsar_scenedb::Entity;

    fn lake(world: &mut World, name: &str) -> Entity {
        let object = world.spawn_object(SpawnObject::new(name)).unwrap();
        let spec = NewInstance::new(crate::WATER_VOLUME_CLASS_NAME);
        let instance = spawn_instance(world, object, spec).unwrap();
        world.insert(instance, WaterVolumeComponent::default());
        object
    }

    #[test]
    fn a_ninth_water_volume_is_named() {
        let mut world = World::new();
        for i in 0..MAX_WATER_VOLUMES {
            lake(&mut world, &format!("lake {i}"));
        }
        assert!(findings(&world, true).is_empty());
        let ninth = lake(&mut world, "the ninth");
        let found = findings(&world, true);
        assert_eq!(found.len(), 1);
        assert!(
            found[0].detail.contains("Not drawn: the ninth."),
            "{}",
            found[0].detail
        );
        // A hidden one takes no place.
        world.get_mut::<Visibility>(ninth).unwrap().visible = false;
        assert!(findings(&world, true).is_empty());
    }

    #[test]
    fn water_without_fluids_says_that_caves_flood() {
        let mut world = World::new();
        assert!(
            findings(&world, false).is_empty(),
            "no water, nothing to say"
        );
        lake(&mut world, "sea");
        assert_eq!(findings(&world, false)[0].key, "caves-hold-water");
        assert!(findings(&world, true).is_empty());
    }
}
