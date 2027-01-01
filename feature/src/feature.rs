//! Water as a feature: the ground that its waves wet, a drawer of the G-buffer
//! phase; the light it focuses under itself, a lighting input
//! (the frame's `transmission`), and its simulation and surface, a drawer of
//! the overlay phase (over the lit scene, before media).

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::lighting::{inputs_order, InputsOrder};
use helio_frame_api::{media, FrameNode, Phase, Slot};

use crate::reactivity::WaterReactivityPass;
use crate::spray_pass::WaterSprayPass;
use crate::transmission::WaterTransmissionPass;
use crate::wet::WetShorePass;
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
        registrar.consumes(helio_light_api::SCENE_LIGHTS);
        registrar.consumes(helio_light_api::DIRECTIONAL_LIGHTS_ROW);
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swappable::<WaterSimPass>();
        registrar.swappable::<WaterTransmissionPass>();
        registrar.swappable::<WaterSprayPass>();
        registrar.swappable::<WetShorePass>();
        registrar.node(
            pass_node(
                "wet_shore",
                "Water: Wet Shore",
                "Passes: Lighting",
                "Wets the ground where waves run up it, after every surface and decal is in the G-buffer.",
                |build| {
                    let pass = WetShorePass::new(build.env.device);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<crate::wet::WetShorePorts>()
            .drawer(Phase::GBuffer, 110),
        );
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
            .with_ports::<crate::transmission::WaterTransmissionPorts>()
            .in_slot(Slot::LightingInputs, 20),
        );
        registrar.node(
            pass_node(
                "water_sim",
                "Water: Simulate + Draw",
                "Passes: Overlays",
                "Simulates and draws water volumes.",
                |build| {
                    helio_frame_api::wind::request(build)?;
                    let traced = helio_light_api::shadows_traced(build.env);
                    let settings = crate::water_settings(build.env);
                    let inputs = inputs_order(build.env);
                    let env = &*build.env;
                    let (device, camera, format) =
                        (env.device, env.camera_buffer, env.scene_format());
                    let (iw, ih) = env.internal_size();
                    let pass = if traced {
                        WaterSimPass::traced(
                            device,
                            env.queue,
                            camera,
                            [iw, ih],
                            format,
                            &settings,
                            inputs,
                        )
                    } else {
                        WaterSimPass::new_for(device, camera, iw, ih, format, &settings, inputs)
                    };
                    build.graph.add_pass(Box::new(pass));
                    // Drawn over the lit scene and not in its depth: fog ends at it,
                    // and the clouds in front of it go back over it.
                    media::join_surface(build.env, ROWS)
                },
            )
            .with_ports::<crate::ports::WaterSimPorts>()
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
                    // temporal resolve needs to know where it is.
                    if build
                        .env
                        .setting::<helio_frame_api::color::TemporalResolve>()
                        .is_some()
                    {
                        build
                            .graph
                            .add_pass(Box::new(WaterReactivityPass::new(build.env.device)));
                    }
                    Ok(())
                },
            )
            .with_ports::<crate::reactivity::WaterReactivityPorts>()
            .drawer(Phase::Transparent, 50),
        );
        registrar.node(
            pass_node(
                "water_spray",
                "Water: Spray",
                "Passes: Post",
                "Draws the spray of breaking waves and of impacts over the scene and the water: lit, soft where it meets them and seen through the fog in front of it. Runs only while the scene holds water.",
                |build| {
                    let env = &*build.env;
                    let resolves = env
                        .setting::<helio_frame_api::color::TemporalResolve>()
                        .is_some();
                    let pass = WaterSprayPass::new(env.device, env.scene_format(), resolves);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<crate::spray_pass::WaterSprayPorts>()
            // Over the transparent meshes' composite, under the particles.
            .drawer(Phase::Transparent, 55),
        );
    }
}
