//! Water as a feature: the light it focuses under itself, a lighting input
//! (the frame's `transmission`), and its simulation and surface, a drawer of
//! the overlay phase (over the lit scene, before media).

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::lighting::{inputs_order, InputsOrder};
use helio_frame_api::{media, FrameNode, Phase, Slot};

use crate::reactivity::{WaterReactivityPass, WATER_SURFACE_DEPTH};
use crate::transmission::WaterTransmissionPass;
use crate::WaterSimPass;

/// The scene buffers its surface comes from.
const ROWS: &[&str] = &[crate::WATER_VOLUMES.name()];

/// Water ([`crate`]).
pub struct WaterFeature;

impl Feature for WaterFeature {
    fn id(&self) -> &'static str {
        "helio.water"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(crate::WATER_VOLUMES);
        registrar.consumes(crate::WATER_HITBOXES);
        registrar.consumes(helio_light_api::SCENE_LIGHTS);
        registrar.consumes(helio_light_api::DIRECTIONAL_LIGHTS_ROW);
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swappable::<WaterSimPass>();
        registrar.swappable::<WaterTransmissionPass>();
        registrar.node(
            pass_node(
                "water_transmission",
                "Water: Caustics",
                "Passes: Lighting",
                "The light water focuses onto what lies under it, which lighting adds.                  Builds nothing where the lighting ran before it (forward).",
                |build| {
                    if inputs_order(build.env) == InputsOrder::BeforeLighting {
                        let pass = WaterTransmissionPass::new(build.env.device);
                        build.graph.add_pass(Box::new(pass));
                    }
                    Ok(())
                },
            )
            .in_slot(Slot::LightingInputs, 20),
        );
        registrar.node(
            pass_node(
                "water_sim",
                "Water: Simulate + Draw",
                "Passes: Overlays",
                "Simulates and draws water volumes.",
                |build| {
                    let traced = helio_light_api::shadows_traced(build.env);
                    let settings = crate::water_settings(build.env);
                    let env = &*build.env;
                    let (device, camera, format) =
                        (env.device, env.camera_buffer, env.scene_format());
                    let (iw, ih) = env.internal_size();
                    let pass = if traced {
                        WaterSimPass::traced(device, env.queue, camera, [iw, ih], format, &settings)
                    } else {
                        WaterSimPass::new_for(device, camera, iw, ih, format, &settings)
                    };
                    build.graph.add_pass(Box::new(pass));
                    // Drawn over the lit scene and not in its depth: fog ends at it,
                    // and the clouds in front of it go back over it.
                    media::publish_surface(
                        build.env,
                        media::MediaSurface {
                            depth: WATER_SURFACE_DEPTH,
                            rows: ROWS,
                        },
                    )
                },
            )
            .with_marker_after()
            .drawer(Phase::Overlay, 30),
        );
        registrar.node(
            pass_node(
                "water_reactivity",
                "Water: TSR Reactivity",
                "Passes: Post",
                "Tells TSR where the water is, so it drops history there instead of                  reprojecting animated waves along the sea floor's velocity. Builds                  nothing unless the frame resolves temporally; runs only while the                  scene holds water.",
                |build| {
                    // The sea is animated shading with no motion vectors, so a
                    // temporal resolve needs to know where it is. After the
                    // transparent drawers, which clear and first write the
                    // mask where the lighting model leaves transparency to the
                    // resolve; otherwise this pass is the mask's first writer.
                    if build
                        .env
                        .setting::<helio_frame_api::color::TemporalResolve>()
                        .is_some()
                    {
                        let first = build
                            .env
                            .setting::<helio_frame_api::color::ReactiveMask>()
                            .is_none();
                        build.graph.add_pass(Box::new(WaterReactivityPass::new(
                            build.env.device,
                            first,
                        )));
                    }
                    Ok(())
                },
            )
            .drawer(Phase::Transparent, 50),
        );
    }
}
