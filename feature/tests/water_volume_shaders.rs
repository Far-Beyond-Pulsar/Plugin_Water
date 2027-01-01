//! Every water shader that reads the volumes' rows validates with the row's
//! one declaration (`WATER_VOLUME_SNIPPET`) and the snippets its pass
//! composes it with, as the passes build them (the surface's: `sun_reach.rs`).

use helio_pass_water_sim::pipeline::{
    WATER_EYE_SNIPPET, WATER_SHORE_SNIPPET, WATER_SKY_SNIPPET, WATER_SURF_SNIPPET,
};
use helio_pass_water_sim::{
    WATER_CAUSTIC_SNIPPET, WATER_CHANGE_SNIPPET, WATER_PICK_SNIPPET, WATER_PLACE_SNIPPET,
    WATER_VOLUME_SNIPPET,
};

fn validate(name: &str, text: &str, snippets: &[helio_core::shader::ShaderSnippet]) {
    let source = helio_core::shader::resolve_with(text, snippets);
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{name}: {error:?}"));
}

#[test]
fn the_water_shaders_validate_with_the_volume_row() {
    let atmosphere = helio_frame_api::lighting::sky::SKY_SNIPPET;
    let volume_only = [
        WATER_VOLUME_SNIPPET,
        WATER_PLACE_SNIPPET,
        WATER_CHANGE_SNIPPET,
        WATER_PICK_SNIPPET,
    ];
    for (name, text) in [
        ("caustics.wgsl", include_str!("../shaders/caustics.wgsl")),
        (
            "change_maps.wgsl",
            include_str!("../shaders/change_maps.wgsl"),
        ),
    ] {
        validate(name, text, &volume_only);
    }
    let mut with_waves = volume_only.to_vec();
    with_waves.extend([
        WATER_SURF_SNIPPET,
        WATER_SHORE_SNIPPET,
        atmosphere,
        WATER_SKY_SNIPPET,
    ]);
    validate(
        "surface_draws.wgsl",
        include_str!("../shaders/surface_draws.wgsl"),
        &with_waves,
    );
    validate(
        "spray.wgsl",
        include_str!("../shaders/spray.wgsl"),
        &[&with_waves[..], &[helio_frame_api::media::SNIPPET]].concat(),
    );
    validate(
        "wet_shore.wgsl",
        include_str!("../shaders/wet_shore.wgsl"),
        &[
            helio_frame_api::gbuffer::SURFACE_SNIPPET,
            WATER_VOLUME_SNIPPET,
            WATER_PLACE_SNIPPET,
            WATER_SURF_SNIPPET,
        ],
    );
    let mut with_sun = volume_only.to_vec();
    with_sun.extend([atmosphere, WATER_SKY_SNIPPET, WATER_CAUSTIC_SNIPPET]);
    validate(
        "transmission.wgsl",
        include_str!("../shaders/transmission.wgsl"),
        &with_sun,
    );
    validate(
        "underwater_fog.wgsl",
        include_str!("../shaders/underwater_fog.wgsl"),
        &[
            WATER_VOLUME_SNIPPET,
            WATER_PLACE_SNIPPET,
            WATER_CHANGE_SNIPPET,
            WATER_PICK_SNIPPET,
            WATER_SURF_SNIPPET,
            WATER_SHORE_SNIPPET,
            WATER_EYE_SNIPPET,
            atmosphere,
            WATER_SKY_SNIPPET,
        ],
    );
    validate(
        "underwater_shafts.wgsl",
        include_str!("../shaders/underwater_shafts.wgsl"),
        &[
            WATER_VOLUME_SNIPPET,
            WATER_PLACE_SNIPPET,
            WATER_CHANGE_SNIPPET,
            WATER_PICK_SNIPPET,
            WATER_SURF_SNIPPET,
            WATER_SHORE_SNIPPET,
            WATER_EYE_SNIPPET,
        ],
    );
}
