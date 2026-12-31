// How much of a light the frame's casters let through to the water, from its
// shadow maps (`//!use water_light_reach` of a frame that draws them, with
// `//!use shadow_atlas`, `//!use shadow_lookup` and
// `//!use shadow_visibility`).
@group(1) @binding(0) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(1) @binding(1) var shadow_atlas: texture_depth_2d_array;
@group(1) @binding(2) var static_shadow_atlas: texture_depth_2d_array;
@group(1) @binding(3) var shadow_samp: sampler_comparison;

fn water_light_reach(light: GpuLight, arrival: LightIncidence, p: vec3f) -> vec3f {
    // The sun's faces lie round the frame's eye, not a portal's.
    if helio_view != 0u { return vec3f(1.0); }
    // The stand-in: no shadow maps this frame.
    if textureDimensions(shadow_atlas).x <= 1u { return vec3f(1.0); }
    let face = shadow_map_face(light, p, cameras[0].position_near.xyz);
    if face >= arrayLength(&shadow_matrices) { return vec3f(1.0); }
    let q = shadow_map_query_point(light, face, p, 1.5, 0.02);
    let proj = shadow_project(shadow_matrices[face].mat, q);
    if !proj.valid { return vec3f(1.0); }
    return vec3f(shadow_map_lit(shadow_atlas, static_shadow_atlas, shadow_samp, proj.uv, face, proj.depth));
}
