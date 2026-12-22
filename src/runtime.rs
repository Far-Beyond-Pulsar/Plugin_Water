//! What the water plugin registers for a game (and the editor): every
//! runtime contribution, grouped by the engine seam it plugs into.

use engine_backend::scene::helio_bridge::SceneRowsRegistration;
use engine_backend::scene::{ClassSpec, ComponentsBuilder};
use engine_backend::subsystems::render::helio_renderer::project_settings;
use engine_backend::subsystems::render::{AnimatedContentRegistration, RenderFeatureRegistration};
use helio_component::asset_component::AssetLoaderRegistration;
use pulsar_settings::project::rendering::SettingsGroupRegistration;
use pulsar_world_registry::System;
use water_component::WaterVolumeComponent;

/// Draws the surfaces that other plugins simulate, once they have all moved.
const LIVE_SURFACES: System = System::new(
    helio_water_api::LIVE_SURFACES_STEP,
    water_component::live::step,
)
.after(&[pulsar_world_registry::systems::COMPONENTS]);

/// The project's water settings, handed to the water feature.
fn configure_renderer(config: helio::RendererConfig) -> helio::RendererConfig {
    config.with_feature(helio_pass_water_sim::WaterSettings::from_settings(
        &project_settings::resolved(&helio_pass_water_sim::settings::WATER),
    ))
}

/// Everything the water plugin registers for a game.
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Component classes ───────────────────────────────────────────────────

    p.components().class::<WaterVolumeComponent>(ClassSpec {
        systems: &[LIVE_SURFACES],
        ..ClassSpec::default()
    });

    // A volume's surface file decodes on a SceneDB worker; the binding hands
    // the finished mesh to the component on the frame thread.
    water_component::register_surface_binding();
    p.add(AssetLoaderRegistration {
        origin: p.origin(),
        kind: water_component::WATER_SURFACE_ASSET_KIND,
        load: water_component::load_surface,
        size: Some(water_component::surface_payload_size),
        compose: None,
    });

    // ── Rendering ───────────────────────────────────────────────────────────

    // The water feature: the simulation, its draw and the caustics published
    // as the frame's transmission.
    p.add(RenderFeatureRegistration {
        origin: p.origin(),
        features: water_component::render_features,
        configure: configure_renderer,
    });

    // The `project.water` settings group (the reflection's resolution).
    p.add(SettingsGroupRegistration {
        origin: p.origin(),
        group: &helio_pass_water_sim::settings::WATER,
    });

    // The volumes' source rows and the row join that places them, writes
    // their sun and wind and bounds the water hitboxes.
    p.add(SceneRowsRegistration {
        origin: p.origin(),
        name: "water.volumes",
        register_columns: water_component::register_columns,
        derivation: Some(water_component::derivation),
    });

    // Water simulates on the frame clock: any enabled volume keeps a realtime
    // viewport drawing.
    p.add(AnimatedContentRegistration {
        origin: p.origin(),
        name: "water.volumes",
        watch: water_component::watch_water,
        animated: water_component::water_live,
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_backend::subsystems::render::helio_renderer::render_features;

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
