//! What the water plugin registers for a game that draws (and the editor). A
//! dedicated server is built without it.

use engine_backend::scene::helio_bridge::SceneRowsRegistration;
use engine_backend::subsystems::render::helio_renderer::project_settings;
use engine_backend::subsystems::render::{AnimatedContentRegistration, RenderFeatureRegistration};
use helio_component::asset_component::AssetLoaderRegistration;
use pulsar_settings::project::rendering::SettingsGroupRegistration;
use pulsar_world_registry::ScenePayloadRegistration;
use pulsar_world_registry::SceneSubsystemRegistration;
use water_component::depths::DepthMaps;
use water_component::live::LiveSurfaces;

/// The project's water settings, handed to the water feature.
fn configure_renderer(config: helio::RendererConfig) -> helio::RendererConfig {
    config.with_feature(helio_pass_water_sim::WaterSettings::from_settings(
        &project_settings::resolved(&helio_pass_water_sim::settings::WATER),
    ))
}

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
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

    // The volumes' source rows and the row join that places them and
    // writes their sun and wind.
    p.add(SceneRowsRegistration {
        origin: p.origin(),
        name: "water.volumes",
        register_columns: water_component::register_columns,
        derivation: Some(water_component::derivation),
    });

    // Draws the surfaces that other plugins simulate.
    p.add(SceneSubsystemRegistration {
        origin: p.origin(),
        name: LiveSurfaces::NAME,
        install: |scene| scene.register_subsystem(LiveSurfaces),
    });

    // The volumes on a planet, whose water is round it.
    p.add(ScenePayloadRegistration {
        origin: p.origin(),
        key: helio_pass_water_sim::ROUND_WATERS.key(),
        publish: water_component::waters::publish_rounds,
        settling: |_| false,
    });

    // The waves that the weather's wind raises.
    p.add(ScenePayloadRegistration {
        origin: p.origin(),
        key: helio_pass_water_sim::WATER_WAVES.key(),
        publish: water_component::sea::publish_waves,
        settling: |_| false,
    });

    // How deep they are round the eye, which the waves feel.
    p.add(SceneSubsystemRegistration {
        origin: p.origin(),
        name: DepthMaps::NAME,
        install: |scene| scene.register_subsystem(DepthMaps::default()),
    });
    p.add(ScenePayloadRegistration {
        origin: p.origin(),
        key: helio_pass_water_sim::WATER_BEDS.key(),
        publish: water_component::depths::publish_beds,
        settling: water_component::depths::is_busy,
    });

    // What other plugins did to their water.
    p.add(ScenePayloadRegistration {
        origin: p.origin(),
        key: helio_pass_water_sim::CHANGED_WATERS.key(),
        publish: water_component::waters::publish_changes,
        settling: |_| false,
    });

    // Water simulates on the frame clock: any enabled volume keeps a realtime
    // viewport drawing.
    p.add(AnimatedContentRegistration {
        origin: p.origin(),
        name: "water.volumes",
        watch: water_component::watch_water,
        animated: water_component::water_live,
    });
}
