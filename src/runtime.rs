//! What the water plugin registers for a game (and the editor): every
//! runtime contribution, grouped by the engine seam it plugs into.

use engine_backend::scene::{ClassSpec, ComponentsBuilder};
use pulsar_world_registry::{System, systems::COMPONENTS};
use water_component::WaterVolumeComponent;

/// The waves go on with the weather. In the editor they are those that its wind
/// has raised for ever. After a game the editor asks once more, which stops their time.
const SEA: System = System::new("pulsar.water.sea", water_component::sea::step)
    .after(&[COMPONENTS, "pulsar.sky.weather", "pulsar.foliage.wind"])
    .while_editing(water_component::clock::is_running);

/// Everything the water plugin registers for a game.
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Component classes ───────────────────────────────────────────────────

    p.components().class::<WaterVolumeComponent>(ClassSpec {
        systems: &[SEA],
        ..ClassSpec::default()
    });

    // ── Where water is ──────────────────────────────────────────────────────

    p.add(pulsar_liquids::LiquidsRegistration {
        origin: p.origin(),
        name: "water.volumes",
        liquids: water_component::waters::waters,
    });

    p.add(pulsar_liquids::WavesRegistration {
        origin: p.origin(),
        name: "water.waves",
        waves: water_component::swell::waves,
    });
    // Players have the server's waves, at the same time.
    p.add(pulsar_class::replication::ReplicatedStateRegistration {
        origin: p.origin(),
        name: "water.waves",
        news: water_component::online::news,
        hear: water_component::online::hear,
    });

    // ── Records ─────────────────────────────────────────────────────────────

    // A water volume takes its sun from the level's directional light
    // (#1065): the `sun_direction` levels saved before that is dropped on
    // load.
    p.add(pulsar_class::records::RecordMigrationRegistration {
        origin: p.origin(),
        name: "water.retired_fields",
        description: "removed the water volume's retired sun_direction",
        entries: None,
        from_props: None,
        stale_props: &[],
        retired_fields: &[("WaterVolumeComponent", "sun_direction")],
    });

    #[cfg(feature = "gpu")]
    crate::rendering::build(p);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "gpu")]
    use engine_backend::subsystems::render::helio_renderer::render_features;

    #[cfg(feature = "gpu")]
    #[test]
    fn registers_its_feature() {
        let features = render_features::plugin_features();
        assert!(
            features.ids().contains(&"helio.water"),
            "features: {:?}",
            features.ids()
        );
    }

    #[test]
    fn registers_under_its_class_name() {
        assert_eq!(
            pulsar_world_registry::component_id_for_class(water_component::WATER_VOLUME_CLASS_NAME),
            Some(pulsar_scenedb::component_id::<WaterVolumeComponent>())
        );
    }

    #[test]
    fn an_enabled_volume_animates() {
        use pulsar_scene_model::{SpawnObject, world_ext::SceneWorldExt};
        let mut world = pulsar_scenedb::World::new();
        let object = world.spawn_object(SpawnObject::new("lake")).unwrap();
        assert!(!water_component::water_live(&world));
        let water = pulsar_world_registry::attach_value(
            &mut world,
            object,
            WaterVolumeComponent::default(),
        )
        .unwrap();
        assert!(
            water_component::water_live(&world),
            "an enabled water volume animates"
        );
        world
            .get_mut::<WaterVolumeComponent>(water)
            .unwrap()
            .enabled = false;
        assert!(
            !water_component::water_live(&world),
            "a disabled one does not"
        );
    }

    /// Every registration of the plugin names this root, so it resolves to
    /// the plugin's id.
    #[test]
    fn every_registration_resolves_to_the_plugin() {
        let ours: Vec<_> = pulsar_plugins::contributions()
            .into_iter()
            .filter(|summary| summary.origin == pulsar_plugins::origin!())
            .collect();
        assert!(
            ours.iter()
                .any(|summary| summary.category == "component.class")
        );
        for summary in &ours {
            assert_eq!(
                pulsar_plugins::plugin_of(summary.origin).map(|plugin| plugin.id.as_str()),
                Some("pulsar.water"),
                "{summary:?}"
            );
        }
    }
}
