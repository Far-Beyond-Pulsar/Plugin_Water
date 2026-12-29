//!use helio_prelude
//!use water_volume
//!use water_place
//!use water_change
//!use water_pick
//!use frame_sky
//!use water_sky

// The light water focuses onto what lies under it (caustics), at each pixel:
// the frame's `transmission` lighting input. A fullscreen draw rather than a
// compute pass, so the caustics' footprint (screen-space derivatives of the
// world position) is the one the lit pixels see.
//
// The field says how much more of the sun's light than without waves meets the
// ground there, so what is added is that share of the sunlight the ground gives
// back: of its colour, by the way it faces, and none in a shadow.

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<storage, read> volumes: array<WaterVolume>;
// Where the waters lie (`places.rs`), as the surface was drawn there.
@group(0) @binding(2) var<uniform> ocean_phase: WaterPlaces;
// `helio_frame_api::lighting::VIEW_REMAPS`: a remapped pixel's caustics are
// where its content really is.
@group(0) @binding(3) var<uniform> view_remaps: array<mat4x4<f32>, 1024>;
@group(0) @binding(4) var<uniform> sky_frame: SkyFrame;
@group(1) @binding(0) var gbuf_depth: texture_depth_2d;
@group(1) @binding(1) var gbuf_surface_tag: texture_2d<f32>;
@group(1) @binding(2) var water_caustics: texture_2d<f32>;
@group(1) @binding(3) var water_caustics_deep: texture_2d<f32>;
@group(1) @binding(4) var caustics_sampler: sampler;
// What was done to the waters (`changes.rs`).
@group(1) @binding(5) var water_changes: texture_2d_array<f32>;
@group(1) @binding(6) var gbuf_albedo: texture_2d<f32>;
@group(1) @binding(7) var gbuf_normal: texture_2d<f32>;
// The share of the sun's light that arrives (`a` 0: no term).
@group(1) @binding(8) var sun_visibility: texture_2d<f32>;

// `water_sky` asks for the sky's table; the sun alone needs none.
fn water_sky_lut(uv: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(0.0);
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) clip_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let pix = vec2<i32>(i32(clip_pos.x), i32(clip_pos.y));
    let depth = textureLoad(gbuf_depth, pix, 0);
    let screen_size = vec2<f32>(textureDimensions(gbuf_depth));
    let screen_uv = clip_pos.xy / screen_size;
    let ndc_xy = vec2<f32>(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
    let world_h = cameras[0].view_proj_inv * vec4<f32>(ndc_xy, depth, 1.0);
    var world_pos = world_h.xyz / world_h.w;
    var normal = helio_gbuffer_normal(textureLoad(gbuf_normal, pix, 0).xyz);
    let chain = gbuffer_remap_of(textureLoad(gbuf_surface_tag, pix, 0).rg);
    if chain >= 0 {
        world_pos = (view_remaps[chain] * vec4<f32>(world_pos, 1.0)).xyz;
        normal = (view_remaps[chain] * vec4<f32>(normal, 0.0)).xyz;
    }
    // Every pixel of a quad evaluates (derivatives); the sky adds nothing.
    let light = water_caustics_light(world_pos, normal);
    if helio_is_sky(depth) || all(light <= vec3<f32>(0.0)) {
        return vec4<f32>(0.0);
    }
    let seen = textureLoad(sun_visibility, pix, 0);
    let arrives = select(vec3<f32>(1.0), saturate(seen.rgb), seen.a > 0.5);
    return vec4<f32>(light * arrives * textureLoad(gbuf_albedo, pix, 0).rgb, 0.0);
}

/// The light the waves focus on a white surface there: the periodic
/// three-depth field the water surface uses, of the sun as it is in the water.
fn water_caustics_light(world_pos: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let over = water_volume_over(world_pos);
    if over >= WATER_MAX_VOLUMES {
        return vec3<f32>(0.0);
    }
    let vol = volumes[over];
    let at = water_at(world_pos);
    let depth = -at.y;
    if vol.caustics_params.x <= 0.5 || water_is_dry(at) {
        return vec3<f32>(0.0);
    }
    let uv = fract((at.xz + water.phase[2]) / 12.0);
    let footprint = max(length(dpdx(at.xz)), length(dpdy(at.xz)));
    let near_lod = caustic_lod(water_caustics, footprint);
    let deep_lod = caustic_lod(water_caustics_deep, footprint);
    var caustic: f32;
    if depth <= 4.0 {
        let shallow = textureSampleLevel(water_caustics, caustics_sampler,
            uv, near_lod).r;
        let mid = textureSampleLevel(water_caustics_deep, caustics_sampler,
            uv, deep_lod).r;
        caustic = mix(shallow, mid, smoothstep(1.5, 4.0, clamp(depth, 1.5, 4.0)));
    } else {
        let mid = textureSampleLevel(water_caustics_deep, caustics_sampler,
            uv, deep_lod).r;
        let deep = textureSampleLevel(water_caustics_deep, caustics_sampler,
            uv, deep_lod).g;
        caustic = mix(mid, deep, smoothstep(4.0, 10.0, clamp(depth, 4.0, 10.0)));
    }
    let attenuation = exp(-max(depth - 1.5, 0.0) * 0.12);
    let sun = normalize(vol.sun_direction.xyz);
    water_up_here = water_up(world_pos);
    let ray = refract(-sun, water_up_here, 1.0 / max(vol.sim_params.x, 1.0));
    let facing = max(dot(normal, -ray), 0.0) * step(0.0, dot(sun, water_up_here));
    return water_sun_radiance(sun) * vec3<f32>(0.7, 0.9, 1.0) * max(caustic - 1.0, 0.0)
         * vol.caustics_params.y * attenuation * facing;
}

// The mip of caustic tile `tile` (12 m, whatever its resolution) for a
// footprint of `footprint` metres.
fn caustic_lod(tile: texture_2d<f32>, footprint: f32) -> f32 {
    let texels = footprint * f32(textureDimensions(tile).x) / 12.0;
    return clamp(log2(max(texels, 1.0)), 0.0, f32(textureNumLevels(tile) - 1u));
}
