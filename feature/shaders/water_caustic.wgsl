// The field of light that a sea's waves focus on what lies under it
// (`helio_pass_water_sim::WATER_CAUSTIC_SNIPPET`, marker `water_caustic`;
// `caustics.wgsl` draws it): 12 m that repeat, the ground 1.5 m under the
// surface in one tile, 4 m and 10 m under it in the red and green of another.

const WATER_CAUSTIC_TILE: f32 = 12.0;

// How many metres of level ground a pixel spans `far` metres away, seen along
// `view`. Told by the view alone and not by what the pixels beside it see
// (`dpdx`): beside a pixel under water there may be dry land, for which a
// shader returned long before, and what a GPU then finds between the two is
// any number. A small one gave the full sharpness of the field to a lone
// pixel far away: a bright speck.
fn water_caustic_footprint(far: f32, view: vec3f, up: vec3f, pixels_high: f32, proj_y: f32) -> f32 {
    return 2.0 * far / (pixels_high * proj_y * max(abs(dot(view, up)), 0.02));
}

// The mip of `tile`, whatever its resolution, for a footprint in metres.
fn water_caustic_lod(tile: texture_2d<f32>, footprint: f32) -> f32 {
    let texels = footprint * f32(textureDimensions(tile).x) / WATER_CAUSTIC_TILE;
    return clamp(log2(max(texels, 1.0)), 0.0, f32(textureNumLevels(tile) - 1u));
}

// How much more light than without waves meets the place `xz` of the field
// (metres), `depth` metres under the surface, over a `footprint` in metres.
fn water_caustic_gain(near: texture_2d<f32>, deep: texture_2d<f32>, tiled: sampler,
                      xz: vec2f, depth: f32, footprint: f32) -> f32 {
    let uv = fract(xz / WATER_CAUSTIC_TILE);
    let mid = textureSampleLevel(deep, tiled, uv, water_caustic_lod(deep, footprint)).rg;
    var light = mix(mid.r, mid.g, smoothstep(4.0, 10.0, depth));
    if depth < 4.0 {
        let shallow = textureSampleLevel(near, tiled, uv, water_caustic_lod(near, footprint)).r;
        light = mix(shallow, mid.r, smoothstep(1.5, 4.0, depth));
    }
    return max(light - 1.0, 0.0);
}
