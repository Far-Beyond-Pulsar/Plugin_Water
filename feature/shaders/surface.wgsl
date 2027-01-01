//!use helio_prelude
//!use frame_surface
//!use frame_bsdf
//!use water_volume
//!use water_crust
//!use water_place
//!use water_change
//!use water_caustic
//!use water_surf
//!use water_shore_surface
//!use helio_hiz
//!use frame_sky
//!use frame_wind
//!use water_sky
//!use light_list
//!use portal_shows
//!use light_zbins
//!use sun_occlusion
//!use water_light_reach
//
// Water surface — above-water and underwater views.
//
// One vertex stage displaces the grid by the sim heightfield; two fragment
// entry points shade it depending on which side the camera is on.
//
// `fs_above` integrates the medium analytically: the depth buffer gives the
// slant path length from the surface to whatever is behind it, and everything
// else — Beer-Lambert absorption, in-scatter, refraction magnitude — is derived
// from that one number. This is why there is no separate fullscreen raymarch
// any more; the march computed the same integral and was then overwritten by
// this pass (see #139).
//
// Bindings
//   0  cameras          storage  the frame's camera, then what each portal
//                       shows (`helio_portal_api::PORTAL_VIEWS`; `helio_view`)
//   1  water_volumes    storage read
//   2  ocean_displacement texture_2d_array<f32> (four Ultra-Water cascade fields)
//   3  water_samp       sampler          (linear, repeat  — for sim)
//   4  caustics_tex     texture_2d<f32>  (unused here; consumed by #146)
//   5  shared_samp      sampler          (linear, clamp   — for scene colour)
//   6  scene_color      texture_2d<f32>  (opaque scene rendered before this pass)
//   7  viewport         uniform vec4f    (xy=px size, zw=1/size)
//   8  depth_texture    texture_depth_2d (copy of the scene depth buffer)
//   9  depth_sampler    sampler          (nearest, clamp)
//   10 gbuffer_normal   texture_2d<u32>  (the surface under the water, for its caustics)

@group(0) @binding(0) var<storage, read> cameras: array<Camera>;
@group(0) @binding(1) var<storage, read> volumes:        array<WaterVolume>;
@group(0) @binding(2) var ocean_displacement: texture_2d_array<f32>;
@group(0) @binding(3) var water_samp:     sampler;
@group(0) @binding(4) var caustics_tex:   texture_2d<f32>;
@group(0) @binding(5) var shared_samp:    sampler;
@group(0) @binding(6) var scene_color:    texture_2d<f32>;
@group(0) @binding(7) var<uniform>        viewport:      vec4f;
@group(0) @binding(8) var depth_texture:  texture_depth_2d;
@group(0) @binding(9) var depth_sampler:  sampler;
@group(0) @binding(10) var gbuffer_normal: texture_2d<u32>;
@group(0) @binding(11) var hiz_nearest:    texture_2d<f32>;
@group(0) @binding(12) var ocean_slope_moments: texture_2d_array<f32>;
@group(0) @binding(13) var water_changes: texture_2d_array<f32>;
@group(0) @binding(14) var<uniform> ocean_phase: WaterPlaces;
@group(0) @binding(17) var foam_material_tex: texture_2d<f32>;
@group(0) @binding(18) var foam_material_samp: sampler;
@group(0) @binding(19) var<storage, read> reflection_cameras: array<Camera, 1>;
@group(0) @binding(20) var planar_reflection_tex: texture_2d<f32>;
@group(0) @binding(25) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(27) var sky_view_lut: texture_2d<f32>;
@group(0) @binding(28) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(33) var<storage, read> light_zbin_data: array<u32>;
@group(0) @binding(34) var sun_occlusion_maps: texture_2d<f32>;
@group(0) @binding(35) var<storage, read> sun_occlusion_pages: array<u32>;
@group(0) @binding(36) var<uniform> sun_occlusion_frame: SunOcclusionFrame;
@group(0) @binding(37) var<uniform> frame_wind: FrameWind;
fn water_sky_lut(uv: vec2f) -> vec3f {
    return textureSampleLevel(sky_view_lut, shared_samp, uv, 0.0).rgb;
}
// The surfaces given as meshes (`helio_water_api::surface`): every volume's
// vertices (`[x, y, z, depth]` in its owner's space) and triangle indices in
// two pools, each volume's range by its source row in the handle tables
// (`{offset, count}` in elements).
@group(0) @binding(29) var<storage, read> surface_vertices: array<SurfaceVertex>;
@group(0) @binding(30) var<storage, read> surface_indices: array<u32>;
@group(0) @binding(31) var<storage, read> surface_vertex_handles: array<vec2u>;
@group(0) @binding(32) var<storage, read> surface_index_handles: array<vec2u>;
// The frame's aerial-perspective volume (`SKY_AERIAL`): the air between the
// eye and the surface, which the sky's composite gave the opaque scene
// before the water was drawn.
@group(0) @binding(21) var sky_aerial: texture_3d<f32>;
// Its transmittance per channel (SKY_AERIAL_TRANSMITTANCE).
@group(0) @binding(22) var sky_aerial_transmittance: texture_3d<f32>;
@group(0) @binding(23) var caustics_deep_tex: texture_2d<f32>;
@group(0) @binding(24) var caustics_samp: sampler;

const IOR_AIR: f32 = 1.0;

const OCEAN_PATCH_SIZES: array<f32, 4> = array(600.0, 85.0, 12.0, 2.1);
const OCEAN_GRID_ANGULAR: u32 = 384u;
// The radius of the grid's last ring but its far skirt, at most, and one between
// the two (`top_grid_radii`).
const OCEAN_GRID_OUTER: f32 = 2950.0;
const OCEAN_GRID_SKIRT: f32 = 6000.0;

/// Ceiling on refractive displacement, in metres. Long grazing paths would
/// otherwise ask for an offset large enough to smear unrelated parts of the
/// screen into the water.
const REFRACTION_MAX_OFFSET: f32 = 2.0;

/// The share of a hole (`WaterChange`) at which the surface ends.
const WATER_HOLE: f32 = 0.5;

struct VertexOutput {
    @builtin(position) position:  vec4f,
    @location(0)       world_pos: vec3f,
    @location(1) @interpolate(flat) vol_index: u32,
    @location(2) cell_size: f32,
    @location(3) surface_xz: vec2f,
    // How much all the waves vary the slope.
    @location(4) wave_variance: f32,
    // Of a mesh surface, from its vertices (`SurfaceVertex`): the depth
    // (metres), the flow (m/s) and how much the surface climbs along the axes
    // of the water's map there. White water of any surface.
    @location(5) depth: f32,
    @location(6) flow: vec2f,
    @location(7) slope: vec2f,
    @location(8) foam: f32,
    // The view it is drawn in (`helio_view`).
    @location(9) @interpolate(flat) view: u32,
    // Of the flat grid, the surface over the eye of the frame's own view
    // (`surface_draws.wgsl`).
    @location(10) @interpolate(flat) eye_surface: f32,
}

// A mesh surface's vertex (`helio_water_api::SurfaceVertex`), its flow and
// slope in 16 bits an axis of the most they tell.
struct SurfaceVertex {
    place: vec3f,
    depth: f32,
    flow:  u32,
    slope: u32,
    rise:  f32,
    foam:  f32,
}
const SURFACE_FLOW_MOST: f32 = 16.0;
const SURFACE_SLOPE_MOST: f32 = 4.0;

// ── Volume geometry ──────────────────────────────────────────────────────────

/// Wave amplitude in world units.
///
/// Comes from the descriptor (`wave_amplitude`), NOT from the volume's vertical
/// extent — deepening a volume must not make its waves taller. Clamped to the
/// headroom on either side of the rest height so the displaced surface can never
/// leave the volume bounds.

/// Convert frame-relative coordinates into each FFT patch's world phase. CPU
/// preparation reduces the f64 world origin independently by each patch length,
/// so camera-relative rebases cannot jump any of the four spectra.
fn water_tiling_xz(world_xz: vec2f, cascade: u32) -> vec2f {
    return world_xz + water.phase[cascade];
}

/// The wind on the water at hand, m/s: between the gusts, and here. A volume
/// may have its own, with no gusts in it. Set by `water_blow`.
struct WaterWind {
    mean: f32,
    here: f32,
}
var<private> water_wind: WaterWind;
/// How much of a gust there is in the mean of a wide water (`WindAir::gust`,
/// over many of them).
const WATER_MEAN_GUST: f32 = 0.24;

/// Finds the wind at `place`, where a pixel is `footprint` metres wide on the
/// water. One that is as wide as the gusts has the mean of them.
fn water_blow(vol: WaterVolume, place: vec3f, footprint: f32) {
    water_wind = WaterWind(vol.wind_params.z, vol.wind_params.z);
    if vol.wind_params.w != 0.0 { return; }
    let speed = length(frame_wind.velocity);
    let wide = smoothstep(0.25, 1.0, footprint / max(frame_wind.scales[0].size, 1.0));
    let over_all = speed * (1.0 + WATER_MEAN_GUST * frame_wind.gusts);
    var here = over_all;
    if wide < 1.0 { here = mix(length(wind_at(frame_wind, place)), over_all, wide); }
    water_wind = WaterWind(over_all, here);
    // The short waves (the 2.1 m cascade) answer to it within seconds: their
    // energy goes with the wind's speed. A gust is a dark patch of them that
    // crosses the water.
    water_ripple = sqrt(clamp(here / max(over_all, 0.1), 0.0, 4.0));
}

/// Cox–Munk unresolved variance: the wind's total mean-square slope minus what
/// the four FFT cascades carry of it, `resolved`. A gust raises the ripples
/// that are too short for them too.
fn water_unresolved_variance(resolved: f32) -> f32 {
    let between = max(0.003 + 0.00512 * water_wind.mean - resolved, 0.0);
    return max(between + 0.00512 * (water_wind.here - water_wind.mean), 0.0);
}

/// The slope variance in the cascades' 1x1 mip.
fn water_wave_variance() -> f32 {
    var resolved = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let moments = textureSampleLevel(
            ocean_slope_moments, water_samp, vec2f(0.5), i, 8.0);
        resolved += moments.z + moments.w;
    }
    return resolved;
}

/// What the shores make of the sea at `world_xz`, as a pixel sees it.
fn water_sea_seen(world_xz: vec2f) -> WaterSea {
    let across = array<vec2f, 2>(dpdx(world_xz), dpdy(world_xz));
    var sea = water_sea(world_xz);
    let way = sea.wave.direction;
    sea.wave = shore_seen(sea.wave, abs(dot(across[0], way)) + abs(dot(across[1], way)));
    return sea;
}

/// The surface's normal in the world at the place `world_xz` of its map.
/// Fragment-stage slope sampling follows the true screen-space footprint, as
/// in Ultra-Water's implicit texture() lookups. The displaced mesh cell size
/// only controls geometric displacement; using it here overfilters fine waves
/// across large triangles. `sea`: what `water_sea` says of that place.
/// (`cell_size` tells only how much the mesh there shows of a crest's curl.)
fn water_total_normal_fragment(world_xz: vec2f, sea: WaterSea, cell_size: f32) -> vec3f {
    var total_slope = vec2f(0.0);
    for (var i = 0u; i < 4u; i++) {
        let patch_size = OCEAN_PATCH_SIZES[i];
        let uv = water_tiling_xz(world_xz, i) / patch_size;
        total_slope += textureSample(ocean_slope_moments, water_samp, uv, i).xy
            * sea.damp[i];
    }
    total_slope += water_change_slope(world_xz);
    total_slope += sea.wave.slope;
    let curled = shore_curl_slope(sea.wave, cell_size, total_slope);
    return water_turn(world_xz) * normalize(vec3f(-curled.x, curled.z, -curled.y));
}

/// How much of the surface is under a crust that has cooled on a fluid that
/// gives light by itself, 0 to 1: plates with cracks between them, carried by
/// the flow as the ripples are and broken up by it. `footprint`: metres from one
/// pixel to the next.
fn water_crust(vol: WaterVolume, world_xz: vec2f, flow: vec2f, footprint: f32) -> f32 {
    if vol.shadow_params.y <= 0.0 { return 0.0; }
    let seconds = cameras[helio_view].jitter_frame.z * 0.016;
    var cracks = 0.0;
    for (var phase = 0u; phase < 2u; phase++) {
        let p = fract(seconds / WATER_RIVER_FLOW_CYCLE + 0.5 * f32(phase));
        let weight = 1.0 - abs(2.0 * p - 1.0);
        let carried = world_xz - flow * (p - 0.5) * WATER_RIVER_FLOW_CYCLE;
        cracks += water_cracks(carried, footprint) * weight;
    }
    return vol.shadow_params.y * exp(-length(flow) / WATER_CRUST_BREAKS) * (1.0 - cracks);
}

/// The slope of a mesh surface's ripples: the two short FFT cascades (12 m and
/// 2.1 m) carried downstream along `flow` (m/s, on the map) by two phases half a
/// cycle apart, each weighted to zero as it resets, so the pattern travels with
/// the water without stretching.
fn water_ripples(vol: WaterVolume, world_xz: vec2f, flow: vec2f) -> vec2f {
    let seconds = cameras[helio_view].jitter_frame.z * 0.016;
    var slope = vec2f(0.0);
    for (var phase = 0u; phase < 2u; phase++) {
        let p = fract(seconds / WATER_RIVER_FLOW_CYCLE + 0.5 * f32(phase));
        let weight = 1.0 - abs(2.0 * p - 1.0);
        let carried = world_xz - flow * (p - 0.5) * WATER_RIVER_FLOW_CYCLE
            + vec2f(0.37, 0.61) * f32(phase) * OCEAN_PATCH_SIZES[2];
        for (var i = 2u; i < 4u; i++) {
            let uv = water_tiling_xz(carried, i) / OCEAN_PATCH_SIZES[i];
            slope += textureSample(ocean_slope_moments, water_samp, uv, i).xy * weight;
        }
    }
    let rough = mix(1.0, WATER_RIVER_ROUGH, saturate(length(flow) / WATER_RIVER_ROUGH_SPEED));
    return slope * WATER_RIVER_RIPPLE * rough * saturate(vol.wave_params.x / WATER_RIVER_RIPPLE_FULL);
}

// ── Medium ───────────────────────────────────────────────────────────────────

/// How far a view ray travels through water before it hits something.
///
/// Distance to opaque scene depth, capped by an extinction-based open-water
/// distance. The legacy volume AABB does not bound a continuous ocean.
fn water_path_length(
    screen_uv:   vec2f,
    surface_pos: vec3f,
    vol:         WaterVolume,
) -> f32 {
    // This is a continuous ocean, so the old water-volume AABB cannot act as
    // its floor or path-length limit. Use opaque scene depth when available;
    // open-water rays use a bounded path long enough to saturate the medium.
    let weakest_extinction = max(min(vol.extinction.r, min(vol.extinction.g, vol.extinction.b)), 1e-4);
    let max_path = clamp(6.0 / weakest_extinction, 100.0, 10000.0);

    // Distance to the opaque scene behind the surface.
    var t_scene = max_path;
    let depth = textureSampleLevel(depth_texture, depth_sampler, screen_uv, 0);
    if !helio_is_sky(depth) {
        let scene_pos = helio_world_from_depth(cameras[helio_view].view_proj_inv, screen_uv, depth);
        t_scene = distance(scene_pos, surface_pos);
    }

    return clamp(t_scene, 0.0, max_path);
}

/// Whether the opaque scene hides the water at a pixel. The scene's depth is
/// not this pass's attachment (the surface's own is, `water_surface_depth`),
/// so the pass compares with a copy of it, in the depths both store.
fn water_surface_occluded(position: vec4f) -> bool {
    let pixel = clamp(vec2i(position.xy), vec2i(0), vec2i(viewport.xy) - vec2i(1));
    let scene_depth = textureLoad(depth_texture, pixel, 0);
    if helio_is_sky(scene_depth) {
        return false;
    }
    return water_behind(helio_view_depth(cameras[helio_view].proj, position.z),
        helio_view_depth(cameras[helio_view].proj, scene_depth));
}

/// The displaced surface's height above the water at rest, at any place of its
/// map (not just the shaded vertex), for working out how deep a submerged point
/// sits.
fn water_surface_at(world_xz: vec2f) -> f32 {
    return water_surface_height_at(world_xz, 1.0, false, 4u);
}

/// Whether the surface adds the caustics: where what lies under it was lit
/// before the frame's `transmission` was there to read (forward).
override ADD_CAUSTICS: bool = false;

/// Caustic light landing on a submerged point.
///
/// Sample the shared 12 m FFT caustics fields at the receiver's world position.
/// Near and deep targets have isolated repeat/mip chains, so their depth slices
/// filter independently. LOD follows the projected receiver footprint.
fn water_caustics(scene_pos: vec3f, vol: WaterVolume, screen_uv: vec2f) -> vec3f {
    if vol.caustics_params.x <= 0.5 {
        return vec3f(0.0);
    }

    let at = water_at(scene_pos);
    let depth_below = water_surface_at(at.xz) - at.y;
    if depth_below <= 0.0 {
        return vec3f(0.0);
    }

    let away = scene_pos - cameras[helio_view].position_near.xyz;
    let far = length(away);
    let footprint = water_caustic_footprint(far, away / max(far, 1e-4), water_up_here, viewport.y,
        cameras[helio_view].proj[1][1]);
    let gain = water_caustic_gain(caustics_tex, caustics_deep_tex, caustics_samp,
        at.xz + water.phase[2], depth_below, footprint) * max(vol.caustics_params.y, 0.0);

    let recv_n = helio_gbuffer_normal(
        textureLoad(gbuffer_normal, vec2i(screen_uv * vec2f(textureDimensions(gbuffer_normal))), 0));
    let facing = clamp(dot(recv_n, water_up_here), 0.0, 1.0);

    return vec3f(gain) * facing * exp(-depth_below * 0.12);
}

/// Beer-Lambert transmittance over a path.
fn water_transmittance(path: f32, vol: WaterVolume) -> vec3f {
    return exp(-max(vol.extinction.rgb, vec3f(1e-4)) * path);
}

/// Ultra-Water's roughness-aware Fresnel (Lagarde): unresolved slope variance
/// lowers F90 in the far field, avoiding an unnaturally white horizon.
fn water_fresnel(normal: vec3f, view_dir: vec3f, alpha: f32) -> f32 {
    let no_v = max(dot(normal, -view_dir), 0.0);
    let f0 = 0.02;
    let f90 = max(1.0 - 0.7 * sqrt(clamp(alpha, 0.0, 1.0)), f0);
    return f0 + (f90 - f0) * pow(1.0 - no_v, 5.0);
}

/// The surface from below: the way a ray along `view_dir` goes on in the air
/// (xyz), and the share of light that leaves with it (w). Schlick's form takes
/// the angle in the air, the thinner medium, so the share falls to nothing at
/// the critical angle and is nothing past it (total internal reflection). A
/// surface as rough as `alpha` has facets on both sides of that angle: the
/// edge of Snell's window is as wide as they are spread. `normal` faces the
/// water, `eta` is water's index over the air's.
fn water_escape(normal: vec3f, view_dir: vec3f, alpha: f32, eta: f32) -> vec4f {
    let cos_in = clamp(dot(normal, -view_dir), 0.0, 1.0);
    // The squared cosine in the air; negative past the critical angle.
    let out2 = 1.0 - eta * eta * (1.0 - cos_in * cos_in);
    let spread = 2.0 * eta * eta * max(cos_in, 0.05) * alpha;
    let cos_out = sqrt(clamp(0.5 * (out2 + sqrt(out2 * out2 + spread * spread)), 0.0, 1.0));
    let ray = eta * view_dir + (eta * cos_in - sqrt(max(out2, 0.0))) * normal;
    let share = 0.98 * (1.0 - pow(1.0 - cos_out, 5.0)) * smoothstep(-spread, spread, out2);
    return vec4f(normalize(ray), share);
}

/// Beckmann-style slope variance encoded alongside the FFT slopes. The
/// cascade mips already filter unresolved waves; subtracting the local mean
/// slope leaves variance suitable for specular anti-aliasing.
fn ocean_slope_variance(world_xz: vec2f, damp: vec4f) -> vec2f {
    var variance = vec2f(0.0);
    for (var i = 0u; i < 4u; i++) {
        let patch_size = OCEAN_PATCH_SIZES[i];
        let uv = water_tiling_xz(world_xz, i) / patch_size;
        let moments = textureSample(ocean_slope_moments, water_samp, uv, i);
        let slope = moments.xy * damp[i];
        let second = moments.zw * damp[i] * damp[i];
        variance += max(second - slope * slope, vec2f(0.0));
    }
    return variance;
}

fn poisson_facet_count(lambda: f32, random_value: f32) -> f32 {
    let u = clamp(random_value, 1e-4, 0.9999);
    if lambda > 6.0 {
        return max(0.0, lambda + sqrt(lambda) * log(u / (1.0 - u)) / 1.702);
    }
    var probability = exp(-lambda);
    var cumulative = probability;
    var count = 0.0;
    for (var k = 0u; k < 14u; k++) {
        if u <= cumulative { break; }
        count += 1.0;
        probability *= lambda / count;
        cumulative += probability;
    }
    return count;
}

/// GGX sun lobe with Smith's height-correlated visibility term, for a sun of
/// radiance 1. Alpha includes the FFT slope variance and geometric-normal
/// variance across the pixel; `footprint` is how far `world_xz` goes from one
/// pixel to the next.
fn water_sun_specular(
    normal: vec3f,
    view_dir: vec3f,
    light_dir: vec3f,
    alpha: f32,
    world_xz: vec2f,
    footprint: f32,
    camera_distance: f32,
) -> vec3f {
    let no_l = max(dot(normal, light_dir), 0.0);
    if no_l <= 0.0 { return vec3f(0.0); }
    let a = max(alpha, 0.015);
    let alpha2 = vec2f(a);
    let surf = surface_data(vec3f(0.0), normal, sqrt(a), 0.0, vec3f(0.0));
    let frame = bsdf_frame(surf);
    let lo = bsdf_local_view(frame, -view_dir);
    let li = bsdf_to_local(frame, light_dir);
    if li.z <= 0.0 { return vec3f(0.0); }
    let h = normalize(lo + li);
    let no_h = max(h.z, 0.0);
    let vo_h = max(dot(lo, h), 0.0);
    let distribution = bsdf_ggx_d(h, alpha2);
    let visibility = bsdf_ggx_v(lo, li, alpha2);
    let fresnel = bsdf_fresnel(vo_h, vec3f(0.02));
    var specular = fresnel * (distribution * visibility * li.z * HELIO_PI);

    // Finite-facet glints: a Poisson draw estimates the number of sun-mirroring
    // microfacets in each pixel footprint. Dividing by the expected count
    // preserves the smooth GGX lobe's energy while letting sparse facets
    // sparkle at distance. Two adjacent spatial LODs and two temporal draws
    // crossfade to avoid grid and frame-boundary popping.
    if dot(specular, vec3f(1.0)) > 0.02 {
        let facet_density = 2.0e4;
        let screen_lod = log2(max(footprint, 1e-3)) + 1.0;
        let lod0 = floor(screen_lod);
        let lod_blend = fract(screen_lod);
        let expected_per_area = facet_density * distribution * no_h * 6.8e-5
                              / (4.0 * max(vo_h, 0.05));
        var multiplier = 0.0;
        for (var lod_offset = 0u; lod_offset < 2u; lod_offset++) {
            let lod = lod0 + f32(lod_offset);
            let cell_size = exp2(lod);
            let cell = floor(world_xz / cell_size);
            let lambda = expected_per_area * cell_size * cell_size;
            let temporal = cameras[helio_view].jitter_frame.z * 0.048
                         + hash21(cell + vec2f(lod * 17.17)) * 64.0;
            let tick0 = floor(temporal);
            let tick_blend = smoothstep(0.0, 1.0, fract(temporal));
            let count0 = poisson_facet_count(lambda, hash21(cell * 1.31 + vec2f(tick0 * 3.7)));
            let count1 = poisson_facet_count(lambda, hash21(cell * 1.31 + vec2f((tick0 + 1.0) * 3.7)));
            let sampled_count = mix(count0, count1, tick_blend);
            let spatial_weight = select(1.0 - lod_blend, lod_blend, lod_offset == 1u);
            multiplier += spatial_weight * min(sampled_count / max(lambda, 1e-4), 300.0);
        }
        let glint_strength = 0.6 * smoothstep(4.0, 30.0, camera_distance);
        specular *= mix(1.0, multiplier, glint_strength);
    }
    return specular;
}

/// How much of the sun toward `light_dir` reaches the surface at `world_pos`:
/// what the scene's casters and the terrain let through, tinted by glass.
fn water_sun_visibility(world_pos: vec3f, normal: vec3f, light_dir: vec3f) -> vec3f {
    let reach = water_sun_reach(world_pos, light_dir);
    if all(reach <= vec3f(0.0)) { return reach; }
    return reach * water_sun_occlusion(world_pos, normal, light_dir);
}

fn water_sun_reach(world_pos: vec3f, light_dir: vec3f) -> vec3f {
    let h = light_zbin_header();
    for (var i = 0u; i < h.dir_count; i++) {
        let light = lights[light_zbin_dir_index(i)];
        if light.color_intensity.w <= 0.0 { continue; }
        let arrival = light_arrival(light, world_pos);
        if dot(arrival.L, normalize(light_dir)) > 0.9999 {
            return water_light_reach(light, arrival, world_pos);
        }
    }
    return vec3f(1.0);
}

fn water_sun_occlusion(world_pos: vec3f, normal: vec3f, light_dir: vec3f) -> f32 {
    // (The maps lie round the frame's eye, not a portal's.)
    if sun_occlusion_frame.info.x <= 0.0 || helio_view != 0u {
        return 1.0;
    }
    let epoch_sun = -sun_occlusion_frame.epochs[0].forward.xyz;
    if dot(normalize(light_dir), epoch_sun) <= 0.99 {
        return 1.0;
    }
    let p_rel = world_pos - cameras[helio_view].position_near.xyz;
    let footprint = max(length(p_rel) * 0.002, 0.05);
    return sun_occlusion(p_rel, normal, footprint);
}

struct WaterLocalLighting {
    specular: vec3f,
    diffuse: vec3f,
}

fn water_light_shows(light: GpuLight) -> bool {
    return light.color_intensity.w > 0.0 && helio_camera_sees_space(cameras[helio_view], light_space(light));
}

/// What a light adds that comes from `to_light` with `radiance`.
fn water_eval_light(
    to_light: vec3f,
    radiance: vec3f,
    foam_normal: vec3f,
    frame: BsdfFrame,
    lo: vec3f,
    alpha2: vec2f,
    acc: WaterLocalLighting,
) -> WaterLocalLighting {
    var out = acc;
    out.diffuse += radiance * max(dot(foam_normal, to_light), 0.0) / HELIO_PI;
    let li = bsdf_to_local(frame, to_light);
    if li.z <= 0.0 { return out; }
    let h = normalize(lo + li);
    let fresnel = bsdf_fresnel(max(dot(lo, h), 0.0), vec3f(0.02));
    out.specular += radiance * bsdf_specular(alpha2, lo, li, fresnel);
    return out;
}

/// The lights that stand somewhere (`water_suns` has the others).
fn water_local_lighting(
    frag_xy: vec2f,
    view_z: f32,
    world_pos: vec3f,
    normal: vec3f,
    foam_normal: vec3f,
    view_dir: vec3f,
    alpha: f32,
) -> WaterLocalLighting {
    var result = WaterLocalLighting(vec3f(0.0), vec3f(0.0));
    let a = max(alpha, 0.015);
    let alpha2 = vec2f(a);
    let frame = bsdf_frame(surface_data(vec3f(0.0), normal, sqrt(a), 0.0, vec3f(0.0)));
    let lo = bsdf_local_view(frame, -view_dir);
    let h = light_zbin_header();
    if helio_view != 0u {
        // The lights' tiles are the frame's own view.
        for (var i = 0u; i < h.remapped_count; i++) {
            let light = lights[light_zbin_remapped_light(h, i)];
            if !water_light_shows(light) { continue; }
            let arrival = light_arrival(light, world_pos);
            result = water_eval_light(arrival.L, arrival.radiance, foam_normal, frame, lo, alpha2, result);
        }
        return result;
    }
    if h.local_count == 0u || h.num_tiles_x == 0u || h.words_per_tile == 0u {
        return result;
    }
    let range = light_zbin_range(light_zbin_of(h, view_z));
    if range.x > range.y || range.x >= h.local_count {
        return result;
    }
    let max_s = min(range.y, h.local_count - 1u);
    let tile = light_zbin_tile(h, frag_xy);
    let w_first = range.x >> 5u;
    let w_last = max_s >> 5u;
    for (var w = w_first; w <= w_last; w++) {
        var mask = light_zbin_tile_word(h, tile, w, range.x, max_s);
        while mask != 0u {
            let bit = countTrailingZeros(mask);
            mask &= mask - 1u;
            let light = lights[light_zbin_sorted_light(h, w * 32u + bit)];
            if !water_light_shows(light) { continue; }
            let arrival = light_arrival(light, world_pos);
            result = water_eval_light(arrival.L, arrival.radiance, foam_normal, frame, lo, alpha2, result);
        }
    }
    return result;
}

/// The foam as light meets it.
struct FoamLook {
    normal: vec3f,
    // How open to the sky its lumps are.
    ao:     f32,
    // From 0 where it is lace, that light shines through, to 1.
    solid:  f32,
}

/// What the suns give the water at a pixel, less what is in their way.
struct WaterSuns {
    // Scattered to the eye by the water under the surface, and by its crests:
    // both of a medium that is white.
    in_water: vec3f,
    crests:   vec3f,
    glare:    vec3f,
    // On foam that is white.
    foam:     vec3f,
    // What the lights without a place add that are not the sky's.
    others:   WaterLocalLighting,
}

/// Every sun's light, one after the other. This is the one place that asks what
/// is in a sun's way: over rays that is the whole of the traversal, which the
/// driver compiles again for each place that asks.
///
/// `under` is the surface from below: the sky's suns are in what is seen
/// through it.
fn water_suns(
    world_pos: vec3f,
    normal: vec3f,
    view_dir: vec3f,
    sun_dir: vec3f,
    alpha: f32,
    foam: FoamLook,
    crest: f32,
    glint_xz: vec2f,
    footprint: f32,
    under: bool,
) -> WaterSuns {
    var suns: WaterSuns;
    let a = max(alpha, 0.015);
    let frame = bsdf_frame(surface_data(vec3f(0.0), normal, sqrt(a), 0.0, vec3f(0.0)));
    let lo = bsdf_local_view(frame, -view_dir);
    let camera_distance = distance(world_pos, cameras[helio_view].position_near.xyz);
    let n_dot_v = max(dot(normal, -view_dir), 1e-4);

    // The sky's suns, or without a sky the water's own, and then the lights
    // that no sky has.
    let has_sky = sky_frame.planet.w >= 0.5;
    let h = light_zbin_header();
    let sky_suns = select(1u, sky_frame.directional_light_count.x, has_sky);
    let count = sky_suns + select(h.dir_count, 0u, has_sky);
    for (var i = select(0u, sky_suns, under); i < count; i++) {
        var to_sun = sun_dir;
        var radiance = vec3f(0.0);
        let is_other = i >= sky_suns;
        if is_other {
            let light = lights[light_zbin_dir_index(i - sky_suns)];
            if !water_light_shows(light) { continue; }
            let arrival = light_arrival(light, world_pos);
            to_sun = arrival.L;
            if dot(to_sun, sun_dir) > 0.9999 { continue; }
            radiance = arrival.radiance;
        } else {
            if has_sky { to_sun = sky_frame.directional_lights[i * 3u].xyz; }
            radiance = water_sun_radiance(to_sun);
        }
        radiance *= water_sun_visibility(world_pos, normal, to_sun);
        if all(radiance <= vec3f(0.0)) { continue; }
        if is_other {
            suns.others = water_eval_light(to_sun, radiance, foam.normal, frame, lo, vec2f(a), suns.others);
            continue;
        }

        // The HG term is normalized so 1.0 is isotropic: it brightens the water
        // when looking toward the sun and darkens it looking away, which is what
        // makes the medium read as lit rather than as a flat tint.
        let phase = clamp(helio_hg_phase(dot(view_dir, to_sun), 0.35) * 4.0 * HELIO_PI, 0.4, 2.0);
        suns.in_water += radiance * (0.3 + 0.7 * phase) * max(dot(to_sun, water_up_here), 0.0);

        // Ultra-Water's SSS (uSSS = 1.6, 0.06, 0.05): sunlight glowing through
        // the crests (k1, strongest looking into the sun on lit-from-behind
        // peaks), a view-facing term (k2) and a small diffuse lift.
        let n_dot_l = dot(normal, to_sun);
        let into_sun = pow(clamp(dot(to_sun, -view_dir), 0.0, 1.0), 4.0);
        let k1 = 1.6 * crest * into_sun * pow(0.5 - 0.5 * n_dot_l, 3.0);
        let k2 = 0.06 * pow(n_dot_v, 2.0);
        suns.crests += radiance * (k1 + k2 + 0.05 * max(n_dot_l, 0.0));

        suns.glare += radiance
            * water_sun_specular(normal, view_dir, to_sun, alpha, glint_xz, footprint, camera_distance);

        // On the lumpy normal, and through thin foam from behind the crest.
        suns.foam += radiance
            * ((0.15 + 0.85 * clamp(dot(foam.normal, to_sun) * 0.8 + 0.2, 0.0, 1.0)) * mix(foam.ao, 1.0, 0.4)
                + into_sun * 0.4 * (1.0 - foam.solid));
    }
    return suns;
}

// ── Foam ─────────────────────────────────────────────────────────────────────

/// How much the water has softened into the shoreline: 0 at the contact line,
/// 1 once there is a useful depth of water underneath.
///
/// The colour already resolves correctly on its own — at zero path length the
/// transmittance is 1 and the medium returns the scene behind it untouched.
/// What produced the hard line was the Fresnel *reflection*, which persisted at
/// full strength right up to the contact. Fading it is what removes the edge,
/// and it keeps the surface opaque so no alpha blending is needed.
fn water_shore_factor(path: f32, vol: WaterVolume) -> f32 {
    // A mesh surface (a river) is shallow nearly everywhere: fading over half
    // a metre removed its reflection from the whole river. Its edge fades as
    // a whole instead (`WATER_MESH_EDGE_FADE`, in `fs_above`).
    if water_volume_is_mesh(vol) {
        return 1.0;
    }
    let fade = max(water_wave_amplitude(vol) * 3.0, 0.5);
    return smoothstep(0.0, fade, path);
}

/// How much of the water is there to see at a pixel `pixel` metres wide, over
/// ground `depth` metres under it: 1 up close.
///
/// Waves run up and down whatever ground lies no higher than they reach. Up
/// close that is the wet edge of a beach. Where a pixel is wider than their
/// reach it holds all of it, wet and dry, and the ground there is drawn no
/// finer than the pixel either: which of its pixels lie under a crest is
/// chance, and each would be a white speck on dry land. So with distance the
/// ground is shown as it is until the water is deeper than the waves reach.
/// A lake deeper than that keeps its water at any distance. `kept`: the share of
/// their height that the waves have there (`WaterSea::damp`).
fn water_shown(depth: f32, pixel: f32, kept: f32) -> f32 {
    let reach = max(ocean_phase.waves.y * kept, 0.5);
    let deep = smoothstep(0.5 * reach, 1.5 * reach, depth);
    return mix(1.0, deep, smoothstep(0.25, 1.0, pixel / reach));
}

/// The depth (m) of water a shore's contact foam reaches, and how steeply a
/// shore usually goes down.
const WATER_CONTACT_FOAM: f32 = 0.35;
const WATER_SHORE_SLOPE: f32 = 0.2;
/// How high (m) waves run up a beach at the most with no more than a film of
/// water, and the share of the contact foam that such a film has: lace.
const WATER_RUN_UP: f32 = 0.5;
const WATER_FILM_FOAM: f32 = 0.35;

/// How much of the contact foam there is over ground `depth` metres under the
/// water at rest.
///
/// The foam is a line where water meets something that stands in it. On a flat
/// beach a wave leaves a film on the whole of the sand it ran up. All of that is
/// contact, and would be one white sheet. Waves that do not run up leave the
/// line at the water's edge. A shore map's beach is wetted by its own swash
/// (`shoreline.rs`).
fn water_film_foam(depth: f32) -> f32 {
    if water_has_shore() { return 1.0; }
    let run = min(ocean_phase.waves.y * water_calm, WATER_RUN_UP);
    return mix(WATER_FILM_FOAM, 1.0, smoothstep(run, 2.0 * run + 1e-3, depth));
}

/// Foam coverage from Ultra-Water's combined damped Jacobian field plus
/// independent shoreline contact foam. `pixel` is how wide the pixel is at the
/// water (m).
fn water_foam(
    view_depth_difference: f32,
    pixel: f32,
    world_xz: vec2f,
    sea: WaterSea,
    vol: WaterVolume,
) -> f32 {
    // Match OceanSurface's uFoam.z (.35 m) contact film. Use view-depth
    // separation rather than slant ray length, and gate it to the bathymetric
    // shallows so props and deep water do not acquire a white frill.
    let depth_below = max(sea.depth, 0.0);
    let shallow = 1.0 - smoothstep(2.0, 6.0, depth_below);
    // Far off a pixel is wider than the film. It then holds the film's share
    // of all the depths it covers, spread over them: one pixel in several, as
    // white as foam up close, would be a row of specks.
    let reach = max(WATER_CONTACT_FOAM, WATER_SHORE_SLOPE * pixel);
    let contact = (1.0 - smoothstep(0.0, reach, view_depth_difference))
        * (WATER_CONTACT_FOAM / reach) * shallow * 0.9 * water_film_foam(sea.depth);

    if ocean_phase.waves.x > 0.0 { return contact; }
    var jacobian = 0.0;
    // Ultra-Water aggregates each cascade around the neutral Jacobian value
    // 1.0, weighting it by the same depth damping as its geometric spectrum.
    // Cascade 3 is capillary-only: retain it in the normal/roughness path,
    // but exclude it from this three-cascade foam source.
    for (var cascade = 0u; cascade < 3u; cascade++) {
        let patch_size = OCEAN_PATCH_SIZES[cascade];
        let uv = water_tiling_xz(world_xz, cascade) / patch_size;
        let band_jacobian = textureSample(ocean_displacement, water_samp, uv, cascade).w;
        jacobian += mix(1.0, band_jacobian, sea.damp[cascade]);
    }
    jacobian -= 2.0;
    let spectral_foam = clamp((vol.water_color.w - jacobian) * vol.extinction.w, 0.0, 1.0);
    return max(contact, spectral_foam);
}

/// The share of a sea that is white in a wind of `speed` (Monahan &
/// O'Muircheartaigh, 1980).
fn water_whitecaps(speed: f32) -> f32 {
    return min(3.84e-6 * pow(max(speed, 0.0), 3.41), 0.4);
}

/// The chance that a normal value is under `x` deviations from its mean. (Good
/// to a few hundredths of itself where it is small.)
fn normal_share(x: f32) -> f32 {
    let far = abs(x);
    let beyond = 0.5 * exp(-far * (0.717 + 0.416 * far));
    return select(beyond, 1.0 - beyond, x > 0.0);
}

/// The standard deviations from its mean that a normal value is under with the
/// chance `p`, up to a half (Abramowitz & Stegun, 26.2.22).
fn normal_under(p: f32) -> f32 {
    let t = sqrt(-2.0 * log(clamp(p, 1e-9, 0.5)));
    return (2.30753 + 0.27061 * t) / (1.0 + t * (0.99229 + 0.04481 * t)) - t;
}

/// Where the waves of the wind break: white water per pixel (x), and how much
/// of that is of waves too small for it (y).
///
/// How far the surface folds is as good as normal about 1, with the slope's
/// deviation times how far the waves lean over. So the wind's own share of
/// whitecaps says where to cut it. What a pixel does not resolve of it varies
/// within the pixel, and the cut goes as far through that (Dupuy & Bruneton,
/// "Real-time Animation and Rendering of Ocean Whitecaps", 2012): the far sea is
/// as white as the near one.
fn water_breaking(world_xz: vec2f, damp: vec4f) -> vec2f {
    var folded = 1.0;
    var all = 0.0;
    var within = 0.0;
    for (var i = 0u; i < 3u; i++) {
        let uv = water_tiling_xz(world_xz, i) / OCEAN_PATCH_SIZES[i];
        folded += (textureSample(ocean_displacement, water_samp, uv, i).w - 1.0) * damp[i];
        let moments = textureSample(ocean_slope_moments, water_samp, uv, i);
        let whole = textureSampleLevel(ocean_slope_moments, water_samp, vec2f(0.5), i, 8.0);
        let slope = moments.xy;
        within += max(moments.z + moments.w - dot(slope, slope), 0.0) * damp[i] * damp[i];
        all += (whole.z + whole.w) * damp[i] * damp[i];
    }
    let leans = ocean_phase.waves.x;
    let varies = leans * leans * max(all, 1e-10);
    // White water has an edge of its own, a fifth of the deviation wide.
    let edge = 0.04 * varies;
    let cut = 1.0 + sqrt(varies + edge) * normal_under(water_whitecaps(water_wind.here));
    let white = normal_share((cut - folded) / sqrt(leans * leans * within + edge));
    return vec2f(white, smoothstep(0.3, 0.9, within / max(all, 1e-10)));
}

struct FoamMaterial {
    coverage: f32,
    billow: f32,
    gradient: vec2f,
    density: f32,
    pattern: f32,
}

/// Erode sparse/aged foam into the tileable lace pattern and recover the
/// prebaked cauliflower billow and slope detail. Dense fresh foam fills in;
/// weaker remnants break into foam filaments and open water.
fn water_foam_material(
    world_xz: vec2f,
    source_strength: f32,
    shore: ShoreWave,
    footprint: f32,
) -> FoamMaterial {
    // Where a pixel is wider than the pattern it finds only its mean, which no
    // threshold tells anything of: there the waves' foam is the share that the
    // pattern leaves white on the whole.
    let wide = smoothstep(0.3, 2.0, footprint);
    let t = cameras[helio_view].jitter_frame.z * 0.016;
    let flow = vec2f(0.11, -0.075) * t;
    let primary = textureSample(foam_material_tex, foam_material_samp, (world_xz + flow) * 0.11);
    let broad = textureSample(foam_material_tex, foam_material_samp, (world_xz - flow * 0.43) * 0.031 + vec2f(0.37));
    let pattern = primary.r * 0.65 + broad.r * 0.35;
    var coverage = smoothstep(1.05 - source_strength, 1.3 - source_strength, pattern)
                  * sqrt(max(source_strength, 0.0));
    var billow = primary.g;
    var gradient = (primary.ba - vec2f(0.5)) * 64.0 * 0.11;
    var density = source_strength;
    var foam_pattern = pattern;

    // Fresh breaker foam rides shoreward with the bore. Crossfading two
    // travelling phases avoids a hard reset every 2.5 seconds.
    let breaker = clamp(shore.foam, 0.0, 1.0);
    if breaker > 0.0 {
        let flow_time = 2.5;
        let speed = shore.first_train.z / max(shore.first_train.y, 1e-3);
        let velocity = shore.direction * speed;
        let f0 = fract(shore_params.state.y / flow_time);
        let f1 = fract(f0 + 0.5);
        let blend = abs(2.0 * f0 - 1.0);
        let b0 = textureSample(
            foam_material_tex,
            foam_material_samp,
            (world_xz - velocity * (f0 * flow_time)) * 0.15,
        );
        let b1 = textureSample(
            foam_material_tex,
            foam_material_samp,
            (world_xz - velocity * (f1 * flow_time)) * 0.15 + vec2f(0.43),
        );
        let shore_billow = mix(b0.g, b1.g, blend);
        let shore_pattern = mix(b0.r, b1.r, blend) * 0.3
            + shore_billow * 0.45
            + textureSample(
                foam_material_tex,
                foam_material_samp,
                world_xz * 0.023 + vec2f(0.5),
            ).r * 0.25;
        let told = smoothstep(
            1.0 - breaker * 1.1,
            1.2 - breaker * 1.1,
            shore_pattern,
        ) * sqrt(breaker);
        let shore_coverage = mix(told, 0.85 * breaker * breaker, wide);
        if shore_coverage >= coverage {
            billow = shore_billow;
            gradient = (mix(b0.ba, b1.ba, blend) - vec2f(0.5)) * 64.0 * 0.15;
            density = breaker;
            foam_pattern = shore_pattern;
        }
        coverage = max(coverage, shore_coverage);
    }

    // The breaker leaves a slower, thinner lace trail. Positive phase wrapping
    // is handled when the residual source is formed in shore_wave; this flow
    // uses fract so negative times also remain in [0, 1).
    let residual = clamp(shore.residual, 0.0, 1.0);
    if residual > 0.0 {
        let flow_time = 8.0;
        let f0 = fract(shore_params.state.y / flow_time);
        let f1 = fract(f0 + 0.5);
        let blend = abs(2.0 * f0 - 1.0);
        let drift = shore.direction * 2.8;
        let r0 = textureSample(
            foam_material_tex,
            foam_material_samp,
            (world_xz - drift * f0) * 0.06,
        ).r;
        let r1 = textureSample(
            foam_material_tex,
            foam_material_samp,
            (world_xz - drift * f1) * 0.06 + vec2f(0.5),
        ).r;
        let residual_pattern = mix(r0, r1, blend);
        let told = smoothstep(
            1.2 - residual,
            1.35 - residual,
            residual_pattern,
        ) * residual;
        let residual_coverage = mix(told, 0.8 * residual * residual * residual, wide);
        if residual_coverage >= coverage {
            billow = 0.5;
            gradient = vec2f(0.0);
            density = residual * 0.5;
            foam_pattern = residual_pattern;
        }
        coverage = max(coverage, residual_coverage);
    }

    return FoamMaterial(coverage, billow, gradient, density, foam_pattern);
}

// ── Screen-space reflection ──────────────────────────────────────────────────
// Marches the shared `hiz_nearest` pyramid via `helio_hiz_march` — the same
// traversal helio-pass-ssr uses, rather than a second implementation living
// here (#147).
//
// The pyramid is built from the opaque depth buffer, which does not contain the
// water surface, so the ray cannot self-intersect and water does not reflect
// water. That is the expected limitation of this approach.

const SSR_MAX_DIST:    f32 = 100.0;
const SSR_NORMAL_BIAS: f32 = 0.002;
/// How far under a mesh surface a hit may be, in metres, and for each metre the
/// ray went when that is more.
const SSR_WATERLINE: f32 = 0.05;
const SSR_START_LEVEL: i32 = 2;
const SSR_MAX_LEVEL:   i32 = 8;

struct SsrResult {
    color:      vec3f,
    confidence: f32,
    /// From the ray's start to what it met, m.
    distance:   f32,
}

fn trace_ssr(origin: vec3f, dir: vec3f, normal: vec3f, vol: WaterVolume, above_water: bool) -> SsrResult {
    var result: SsrResult;
    result.color      = vec3f(0.0);
    result.confidence = 0.0;
    result.distance   = 0.0;

    let near = cameras[helio_view].position_near.w;

    // Build the ray in view space so it can be clipped against the near plane
    // before projection — a ray crossing w = 0 projects to nonsense.
    var start_view  = (cameras[helio_view].view * vec4f(origin, 1.0)).xyz;
    let dir_view    = normalize((cameras[helio_view].view * vec4f(dir, 0.0)).xyz);
    let normal_view = (cameras[helio_view].view * vec4f(normal, 0.0)).xyz;
    start_view += normal_view * (-start_view.z * SSR_NORMAL_BIAS);

    var ray_len = SSR_MAX_DIST;
    if start_view.z + dir_view.z * ray_len > -near {
        ray_len = (-near - start_view.z) / dir_view.z;
    }
    if ray_len <= 0.0 {
        return result;
    }
    let end_view = start_view + dir_view * ray_len;

    let clip0 = cameras[helio_view].proj * vec4f(start_view, 1.0);
    let clip1 = cameras[helio_view].proj * vec4f(end_view, 1.0);
    if clip0.w <= 0.0 || clip1.w <= 0.0 {
        return result;
    }
    let p0 = vec3f(helio_ndc_to_uv(clip0.xy / clip0.w), clip0.z / clip0.w);
    let p1 = vec3f(helio_ndc_to_uv(clip1.xy / clip1.w), clip1.z / clip1.w);

    let march = helio_hiz_march(
        hiz_nearest, p0, p1,
        SSR_START_LEVEL, SSR_MAX_LEVEL,
        u32(clamp(vol.ssr_params.y, 8.0, 128.0)),
    );
    if !march.hit {
        return result;
    }

    let hit_uv = march.pos.xy;
    let hit_depth = textureSampleLevel(depth_texture, depth_sampler, hit_uv, 0);
    let hit_world = helio_world_from_depth(cameras[helio_view].view_proj_inv, hit_uv, hit_depth);
    if above_water {
        // Match the planar capture's water-plane clipping. The opaque scene
        // contains the seabed too; reflecting it would bypass Beer-Lambert
        // absorption and make deep water look transparent. Underwater rays
        // intentionally retain submerged hits.
        // A mesh surface has no rest height, and no ray goes down from it: a
        // hit below where the ray began is a bank met at the waterline, as far
        // off as the march is coarse.
        let waterline = water_at(origin).y - max(SSR_WATERLINE * distance(hit_world, origin), SSR_WATERLINE);
        if water_at(hit_world).y < select(0.0, waterline, water_volume_is_mesh(vol)) {
            return result;
        }
    }

    // Thickness: the pyramid says the ray reached this surface, but a hit far
    // behind it is the ray having tunnelled past a thin object.
    let thickness = max(vol.ssr_params.w, 1e-3);
    let ray_z     = helio_view_depth(cameras[helio_view].proj, march.pos.z);
    let scene_z   = helio_view_depth(
        cameras[helio_view].proj, hit_depth);
    if ray_z > scene_z * (1.0 + thickness) {
        return result;
    }

    // Fade at the screen border and as the ray runs out of its budget, so
    // reflections dissolve instead of cutting off.
    let border    = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
    let edge_fade = smoothstep(0.0, 0.1, border);

    let travelled  = length(hit_uv - p0.xy) / max(length(p1.xy - p0.xy), 1e-6);
    let dist_fade  = 1.0 - smoothstep(0.6, 1.0, travelled);

    result.color      = textureSampleLevel(scene_color, shared_samp, hit_uv, 0.0).rgb;
    result.confidence = clamp(edge_fade * dist_fade, 0.0, 1.0);
    result.distance   = distance(hit_world, origin);
    return result;
}

/// How far inside the visible sky `uv` is: 0 on anything opaque and at its
/// outline, 1 from a tile of 32 pixels away. The sky on screen and the sky
/// table differ (clouds, the sun's glow), so a hard switch between them would
/// print the outline of every wall on the water.
fn sky_openness(uv: vec2f) -> f32 {
    let level = min(5, i32(textureNumLevels(hiz_nearest)) - 1);
    let size  = vec2i(textureDimensions(hiz_nearest, level));
    let at    = uv * vec2f(size) - 0.5;
    let first = floor(at);
    let part  = at - first;
    var open  = 0.0;
    for (var i = 0; i < 4; i++) {
        let corner = vec2i(i & 1, i >> 1);
        let tile   = clamp(vec2i(first) + corner, vec2i(0), size - 1);
        // The nearest depth of the tile: sky only when all of it is.
        if helio_is_sky(textureLoad(hiz_nearest, tile, level).r) {
            let near = mix(1.0 - part, part, vec2f(corner));
            open += near.x * near.y;
        }
    }
    // The tile that holds `uv` weighs at least a quarter.
    return saturate((open - 0.75) * 4.0);
}

/// The sky on screen where a reflected ray would reach it, and how much to
/// trust it: 0 when the ray leaves the screen or lands on opaque geometry.
fn sky_from_screen(ray: vec3f) -> vec4f {
    // (Round an opening the screen shows another sky than the water's.)
    if helio_view != 0u { return vec4f(0.0); }
    let dir  = normalize(water_ray_up(ray));
    let clip = cameras[helio_view].view_proj * vec4f(cameras[helio_view].position_near.xyz + dir * 10000.0, 1.0);
    if clip.w <= 1e-3 {
        return vec4f(0.0);
    }
    var uv = helio_ndc_to_uv(clip.xy / clip.w);
    // With no sky in the level there is no table to fall back on: a ray that
    // leaves the screen takes the background at its edge (black, or the fog's
    // own colour), or the stand-in sky would show as pale bands down the sides.
    let lost = sky_frame.planet.w < 0.5;
    if lost {
        uv = clamp(uv, vec2f(0.001), vec2f(0.999));
    }
    let border = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    if border <= 0.0 {
        return vec4f(0.0);
    }
    let open = sky_openness(uv);
    if open <= 0.0 {
        return vec4f(0.0);
    }
    let rgb = textureSampleLevel(scene_color, shared_samp, uv, 0.0).rgb;
    return vec4f(rgb, open * select(smoothstep(0.0, 0.08, border), 1.0, lost));
}

/// Whether the planar capture is the reflection of `vol`'s surface. There is
/// one capture about one plane (`capture_schedule`): it is the flat volumes'
/// whose rest height is nearest that plane (all of them that share a height);
/// the others, and round water, reflect the sky and the screen.
fn water_reflects_capture(vol: WaterVolume) -> bool {
    if water_volume_is_mesh(vol) || water_is_round() {
        return false;
    }
    let plane = 0.5 * (cameras[0].position_near.y + reflection_cameras[helio_view].position_near.y);
    let mine = abs(vol.bounds_max.w - plane);
    for (var i = 0u; i < water_volume_rows(arrayLength(&volumes)); i++) {
        let other = volumes[i];
        if water_volume_live(other) && !water_volume_is_mesh(other)
            && water_round(other) == WATER_MAX_VOLUMES
            && abs(other.bounds_max.w - plane) + 0.01 < mine {
            return false;
        }
    }
    return true;
}

/// Reflected radiance for a ray leaving the surface. Sky is the baseline; a
/// screen-space hit refines it. A miss must never resolve to black.
fn water_reflection(
    world_pos: vec3f,
    ray:       vec3f,
    normal:    vec3f,
    light_dir: vec3f,
    vol:       WaterVolume,
) -> vec3f {
    // The sky the camera actually sees (clouds, sun disc) where the reflected
    // ray lands on screen over sky pixels; the cloudless LUT elsewhere.
    let screen_sky = sky_from_screen(ray);
    // With no sky in the level the frame behind everything is black, and so
    // is what a ray that finds nothing reflects: the stand-in sky would show
    // only where the ray leaves the screen, as pale bands down its sides.
    var unseen_sky = sky_color(ray, light_dir);
    if sky_frame.planet.w < 0.5 {
        unseen_sky = vec3f(0.0);
    }
    let sky = mix(unseen_sky, screen_sky.rgb, screen_sky.a);

    // The mirrored capture is invalid underwater (or before the first above-
    // water frame). Do not sample a stale prior view; retain the analytic sky
    // baseline and let screen-space hits refine it when enabled.
    // The capture is a mirrored view (`helio_core::view`); a camera left
    // without the flag means none rendered this frame.
    // A mesh surface has no one plane: the capture (mirrored about the flat
    // surface's rest height) is not its reflection.
    // Nor was it made for what a portal shows.
    let capture_valid = helio_view == 0u
        && (reflection_cameras[helio_view].view_info.y & HELIO_VIEW_MIRRORED) != 0u
        && water_reflects_capture(vol);
    var behind = sky;
    if capture_valid {
        let planar = water_captured(world_pos, normal, sky);
        if planar.a <= 0.0 { return sky; }
        behind = planar.rgb;
    }
    if vol.ssr_params.x <= 0.5 {
        return behind;
    }
    // Blend by confidence rather than switching, so a partial hit near the
    // screen edge dissolves into sky instead of popping.
    let hit = trace_ssr(world_pos, ray, normal, vol, true);
    return mix(behind, hit.color, hit.confidence);
}

/// What the planar capture holds for the surface at `world_pos`, over `sky`;
/// its alpha is 0 where the surface is out of the capture.
fn water_captured(world_pos: vec3f, normal: vec3f, sky: vec3f) -> vec4f {
    let capture_clip = reflection_cameras[helio_view].view_proj * vec4f(world_pos, 1.0);
    if capture_clip.w <= 1e-5 {
        return vec4f(0.0);
    }
    let capture_ndc = capture_clip.xyz / capture_clip.w;
    let capture_uv = vec2f(capture_ndc.x * 0.5 + 0.5, 0.5 - capture_ndc.y * 0.5);
    if any(capture_uv < vec2f(0.0)) || any(capture_uv > vec2f(1.0))
        || capture_ndc.z < 0.0 || capture_ndc.z > 1.0 {
        return vec4f(0.0);
    }
    // The prefiltered half-resolution capture softens reflected detail in
    // proportion to the resolved spectral slope, while preserving sharp calm
    // water and keeping high-frequency FFT chop stable.
    let lean = normal - water_up_here * dot(normal, water_up_here);
    let reflection_lod = clamp(length(lean) * 1.7, 0.0, 8.0);
    let planar_raw = textureSampleLevel(planar_reflection_tex, shared_samp, capture_uv, reflection_lod);
    // The capture is the frame's lit view, its sky included where the frame
    // composites one; where it holds nothing (no sky feature, or past its
    // clip plane) it stays black, and the sky fills it (Ultra-Water
    // composites its premultiplied planar target over the sky cube the same
    // way).
    let coverage = smoothstep(0.0, 0.03, dot(planar_raw.rgb, vec3f(1.0)));
    return vec4f(mix(sky, planar_raw.rgb, coverage), 1.0);
}

// ── Vertex ───────────────────────────────────────────────────────────────────

@vertex
fn vs_main(
    @location(0) position: vec4f,
    @builtin(vertex_index) vertex_idx: u32,
    // The draw's row (`surface_draws::vertex_buffers`), which `instance_index`
    // is not on DX12: the volume's, after those of the views before.
    @location(15) flat_index: u32,
    @location(14) eye_surface: f32,
) -> VertexOutput {
    var out: VertexOutput;
    helio_view = flat_index / WATER_MAX_VOLUMES;
    out.view = helio_view;
    out.eye_surface = eye_surface;
    out.vol_index = flat_index % WATER_MAX_VOLUMES;
    let vol = volumes[out.vol_index];
    water_take(vol);

    // Polar grid centred on the camera. Its inner rings expand with camera
    // height; the far skirt stays fixed so distant ocean coverage is stable.
    let radius = length(position.xy);
    let eye = water_at(cameras[helio_view].position_near.xyz);
    let camera_height = eye.y;
    let half_density = camera_height > 60.0;
    var local_xz = position.xy;
    // Ultra-Water rebuilds the polar mesh at half angular resolution above
    // 60 m. Collapse every odd angular column onto its preceding even
    // column here, preserving the same camera-height transition while
    // keeping one static vertex/index allocation. Degenerate triangles
    // vanish and each surviving angular cell spans the 192-column grid.
    if half_density && vertex_idx > 0u {
        let angle_index = ((vertex_idx - 1u) % OCEAN_GRID_ANGULAR) & ~1u;
        let angle = f32(angle_index) * (2.0 * HELIO_PI / f32(OCEAN_GRID_ANGULAR));
        local_xz = radius * vec2f(cos(angle), sin(angle));
    }
    let grid_scale = max(1.0, abs(camera_height) * 0.5);
    var scale = select(grid_scale, 1.0, radius > OCEAN_GRID_SKIRT);
    var cell_scale = scale;
    if water.reach > 0.0 {
        // A round sea ends at its horizon: the rings close to the eye stay as
        // they are and the outer ones open, by the square of their radius, so
        // that the last one before the skirt is there. The skirt joins it.
        let whole = min(grid_scale, water.reach / OCEAN_GRID_OUTER);
        let open = water.reach / (OCEAN_GRID_OUTER * whole) - 1.0;
        let out = min(radius / OCEAN_GRID_OUTER, 1.0);
        scale = whole * (1.0 + open * out * out) * out * OCEAN_GRID_OUTER / max(radius, 1e-6);
        cell_scale = whole * (1.0 + 3.0 * open * out * out);
    }
    let density_scale = select(1.0, 2.0, half_density);
    var xz = eye.xz + local_xz * scale;
    // A lake or pool: vertices outside its box come in to it, past any
    // triangle that reaches the box (`position.w` bounds its edges), so the
    // raster covers the box rather than the screen. `fs_main` cuts the edge.
    if water.bounded {
        let margin = vec2f(position.w * grid_scale);
        xz = clamp(xz, water.lo - margin, water.hi + margin);
    }
    let cell_size = max(position.z, 1.0 / 16.0) * cell_scale * density_scale;
    var sea = water_sea(xz);
    sea.wave = shore_seen(sea.wave, cell_size);
    let change = water_change(xz);
    let moved = sea.wave.displacement + shore_curl(sea.wave, cell_size)
        + water_wind_displacement(xz, sea.damp, cell_size, false);
    let world = water_out(xz + moved.xz, moved.y + change.height);
    out.position  = cameras[helio_view].view_proj * vec4f(world, 1.0);
    out.world_pos = world;
    out.cell_size = cell_size;
    out.surface_xz = xz;
    out.wave_variance = water_wave_variance();
    out.foam = change.foam;
    return out;
}

/// Vertex `pool_index` of the surface meshes' index pool: the volume whose
/// range holds it, and its vertex placed at the volume's owner (the centre of
/// the placed box, frame-relative), upright there. An index no volume's range
/// holds (the pool's free space, or a volume no longer placed) is outside the
/// clip volume.
@vertex
fn vs_mesh(
    @builtin(vertex_index) pool_index: u32,
    // As in `vs_main`, of the view's first row.
    @location(15) first_row: u32,
) -> VertexOutput {
    var out: VertexOutput;
    helio_view = first_row / WATER_MAX_VOLUMES;
    out.view = helio_view;
    out.position = vec4f(0.0, 0.0, 2.0, 1.0);
    out.vol_index = 0u;
    let count = water_volume_rows(arrayLength(&volumes));
    for (var i = 0u; i < count; i++) {
        let vol = volumes[i];
        if !water_volume_is_mesh(vol) {
            continue;
        }
        let row = u32(vol.shape.w + 0.5) - 1u;
        if row >= arrayLength(&surface_index_handles) || row >= arrayLength(&surface_vertex_handles) {
            continue;
        }
        let indices = surface_index_handles[row];
        if pool_index < indices.x || pool_index >= indices.x + indices.y {
            continue;
        }
        let vertices = surface_vertex_handles[row];
        let local = surface_indices[pool_index];
        if local >= vertices.y {
            return out;
        }
        let v = surface_vertices[vertices.x + local];
        let owner = 0.5 * (vol.bounds_min.xyz + vol.bounds_max.xyz);
        // As it was `fog_params.w` seconds ago: lower by what it rose since.
        water_take(vol);
        let place = owner + water.axes * v.place;
        let world = place - water_up(place) * (v.rise * vol.fog_params.w);
        let distance_to_eye = distance(world, cameras[helio_view].position_near.xyz);
        out.vol_index = i;
        out.position = cameras[helio_view].view_proj * vec4f(world, 1.0);
        out.world_pos = world;
        // About a pixel's footprint: what the slope cascades are band-limited to.
        out.cell_size = max(distance_to_eye * 2.0 / (cameras[helio_view].proj[1][1] * 1000.0), 1.0 / 16.0);
        out.surface_xz = water_at(world).xz;
        out.wave_variance = water_wave_variance();
        out.depth = v.depth;
        out.flow = unpack2x16snorm(v.flow) * SURFACE_FLOW_MOST;
        out.slope = unpack2x16snorm(v.slope) * SURFACE_SLOPE_MOST;
        out.foam = v.foam;
        return out;
    }
    return out;
}

// ── Fragment: above water ────────────────────────────────────────────────────

// The most a river's shallows feed the foam material: below its fill point
// (about 0.75 with the shipped pattern), so shallow foam stays lace.
const WATER_SHALLOW_FOAM_PEAK: f32 = 0.6;
// Water depth (m, straight down to the scene behind the pixel) over which a
// mesh surface fades in from the bank: its edge is where the ground rises
// through it, at pixel resolution, and dissolves rather than cuts.
const WATER_MESH_EDGE_FADE: f32 = 0.05;
// A mesh surface's ripple strength (scale on the short cascades' slopes), the
// wave amplitude (m) from which it has all of it (a thick fluid has none), how
// much rougher fast water is and the speed (m/s) at which it is, and the flow
// map's cycle (s).
const WATER_RIVER_RIPPLE: f32 = 0.6;
const WATER_RIVER_RIPPLE_FULL: f32 = 0.3;
const WATER_RIVER_ROUGH: f32 = 1.6;
const WATER_RIVER_ROUGH_SPEED: f32 = 4.0;
const WATER_RIVER_FLOW_CYCLE: f32 = 2.0;
// Where a mesh surface is too steep to run and falls: a sheet from the lip
// down, whose vertices' depth is its thickness. The upward part of the face's
// normal at which it wholly falls, and at which it starts to (56 degrees).
const WATER_FALL_FULL: f32 = 0.3;
const WATER_FALL_NONE: f32 = 0.55;
// Its speed (m/s), and how much longer its pattern is than wide.
const WATER_FALL_SPEED: f32 = 5.0;
const WATER_FALL_STRETCH: f32 = 0.22;
// What churned water (a vertex's foam of 1) feeds the foam material: just past
// its fill point.
const WATER_CHURN_FOAM: f32 = 0.95;

/// The normal of the triangle at a pixel, on its upper side.
fn water_face(world_pos: vec3f) -> vec3f {
    let face = cross(dpdy(world_pos), dpdx(world_pos));
    let upper = select(face, -face, dot(face, water_up_here) < 0.0);
    return upper / max(length(upper), 1e-20);
}

/// A rippled normal as the eye can see it. A ripple that leans further away
/// than this is hidden behind the one before it, and would mirror what is
/// under the water: `surface` is the normal without ripples, and where that
/// faces the eye by `g`, a mirrored ray stays above the water from `g / 2`.
fn water_seen(normal: vec3f, surface: vec3f, to_eye: vec3f) -> vec3f {
    let least = 0.5 * max(dot(surface, to_eye), 0.0);
    return normalize(normal + to_eye * max(least - dot(normal, to_eye), 0.0));
}

/// How much of a mesh surface with this normal falls rather than runs.
fn water_falling(face: vec3f) -> f32 {
    return 1.0 - smoothstep(WATER_FALL_FULL, WATER_FALL_NONE, dot(face, water_up_here));
}

/// How the water bends the ray of a pixel, in the camera's frame.
struct WaterBend {
    /// Where the ray enters the water.
    enters: vec3f,
    /// Its way, had it gone straight on.
    straight: vec3f,
    /// How far it comes off that way, for each metre along it.
    off: vec3f,
}

/// The bend by Snell's law of a ray along `view_dir` that enters at `world_pos`
/// a surface of this normal. `strength`: the share of it that is drawn, 1 being
/// what water does. The off-course way is measured where the bent ray is as deep
/// under the surface as the straight one: over even ground both are at the ground.
fn water_bend(vol: WaterVolume, world_pos: vec3f, view_dir: vec3f, normal: vec3f, strength: f32) -> WaterBend {
    let bent = refract(view_dir, normal, IOR_AIR / max(vol.sim_params.x, IOR_AIR));
    let straight_down = max(-dot(view_dir, water_up_here), 0.0);
    let bent_down = max(-dot(bent, water_up_here), 1e-3);
    let off = bent * (straight_down / bent_down) - view_dir;
    let view = cameras[helio_view].view;
    return WaterBend((view * vec4f(world_pos, 1.0)).xyz, (view * vec4f(view_dir, 0.0)).xyz,
        (view * vec4f(off * strength, 0.0)).xyz);
}

/// Where on screen the ray that enters the water at the pixel `uv` is, once it
/// went as deep as the straight one is `along` metres in.
fn water_refracted_uv(uv: vec2f, bend: WaterBend, along: f32) -> vec2f {
    let straight = bend.enters + bend.straight * along;
    var off = bend.off * along;
    off *= min(1.0, REFRACTION_MAX_OFFSET / max(length(off), 1e-4));
    let bent = straight + off;
    let least = cameras[helio_view].position_near.w;
    let moved = bent.xy / max(-bent.z, least) - straight.xy / max(-straight.z, least);
    // View-space Y is up and UV Y is down.
    let lens = vec2f(cameras[helio_view].proj[0][0], -cameras[helio_view].proj[1][1]) * 0.5;
    return clamp(uv + moved * lens, vec2f(0.001), vec2f(0.999));
}

/// How much water there is to look through at the lip of a wave, of its amplitude.
const WATER_LIP_BODY: f32 = 6.0;

fn fs_above(in: VertexOutput) -> vec4f {
    let vol       = volumes[in.vol_index];
    let light_dir = normalize(vol.sun_direction.xyz);

    let view_dir  = normalize(in.world_pos - cameras[helio_view].position_near.xyz);
    let sea       = water_sea_seen(in.surface_xz);
    var normal    = water_total_normal_fragment(in.surface_xz, sea, in.cell_size);
    var falling   = 0.0;
    // Where the foam's pattern and the sun's glints are read: on the sheet,
    // where the water falls. (From above it is a line, all in one cell.)
    var pattern_xz = in.surface_xz;
    if water_volume_is_mesh(vol) {
        // The vertices' slope, not the triangle's: a flat triangle would
        // show its edges in what it reflects.
        let slope = in.slope + water_ripples(vol, in.surface_xz, in.flow);
        let turn = water_turn(in.surface_xz);
        normal = turn * normalize(vec3f(-slope.x, 1.0, -slope.y));
        var surface = turn * normalize(vec3f(-in.slope.x, 1.0, -in.slope.y));
        let face = water_face(in.world_pos);
        falling = water_falling(face);
        if falling > 0.0 {
            // The side that is looked at. (Not the upper one: on an upright
            // sheet that is either, from one pixel to the next.)
            let out = select(face, -face, dot(face, view_dir) > 0.0);
            let away = out - water_up_here * dot(out, water_up_here);
            let across = cross(away, water_up_here) / max(length(away), 1e-6);
            let seconds = cameras[helio_view].jitter_frame.z * 0.016;
            // (A planet's middle is far from the frame's origin: from there up
            // is another way at every pixel.)
            let from_here = in.world_pos - select(vec3f(0.0), water.start, water_is_round());
            pattern_xz = vec2f(
                dot(from_here, across),
                (dot(from_here, water_up_here) + WATER_FALL_SPEED * seconds) * WATER_FALL_STRETCH,
            );
            // The same ripples on the sheet.
            let ripple = water_ripples(vol, pattern_xz, vec2f(0.0));
            let on_sheet = normalize(out - across * ripple.x - cross(across, out) * ripple.y);
            normal = normalize(mix(normal, on_sheet, falling));
            surface = normalize(mix(surface, out, falling));
        }
        normal = water_seen(normal, surface, -view_dir);
    }
    let footprint = max(length(dpdx(pattern_xz)), length(dpdy(pattern_xz)));
    let screen_uv = in.position.xy * viewport.zw;
    let cascade_damp = sea.damp;
    let slope_variance = ocean_slope_variance(in.surface_xz, cascade_damp);
    let normal_dx = dpdx(normal);
    let normal_dy = dpdy(normal);
    let geometric_variance = min(0.25 * (dot(normal_dx, normal_dx) + dot(normal_dy, normal_dy)), 0.18);
    let alpha = sqrt(max(0.02 * 0.02 + slope_variance.x + slope_variance.y + sea.wave.unseen.x
        + water_unresolved_variance(in.wave_variance) * cascade_damp.z * cascade_damp.z + geometric_variance, 1e-4));

    // Path through the medium straight down the view ray, before refraction.
    // Used to size the refraction offset; the offset then changes which pixel
    // we are looking through, so absorption is re-evaluated against that.
    let path_direct = water_path_length(screen_uv, in.world_pos, vol);

    // ── Refraction ───────────────────────────────────────────────────────────
    // A ray that enters the water turns toward the surface's normal, so what is
    // seen through it lies nearer than straight on: the water looks shallower
    // than it is. How far off that is grows with the way through the water, so
    // it is worked out in metres and then taken to the screen.
    let view_z = max(-(cameras[helio_view].view * vec4f(in.world_pos, 1.0)).z, cameras[helio_view].position_near.w);
    let bend = water_bend(vol, in.world_pos, view_dir, normal, vol.reflection_refraction.y);

    // The ray is that far off only after `path_direct` metres. What the first
    // look finds nearer than that (a leg of a pier beside open water) the ray
    // passed before it had come so far: look again where it was by then.
    let first_uv = water_refracted_uv(screen_uv, bend, path_direct);
    let first_path = water_path_length(first_uv, in.world_pos, vol);
    var refract_uv = water_refracted_uv(screen_uv, bend, min(path_direct, first_path));

    // Foreground rejection: if the offset landed on something nearer than the
    // water surface — a rock breaking the waterline, a hull, a character — that
    // object is in front of the water and must not be dragged into it.
    let refr_depth = textureSampleLevel(depth_texture, depth_sampler, refract_uv, 0);
    let refr_z     = helio_view_depth(cameras[helio_view].proj, refr_depth);
    // Smoothly reject offset samples that landed on foreground geometry. This
    // avoids a hard refractive outline at rocks, hulls, and shoreline edges.
    let valid_refract = smoothstep(view_z - 0.3, view_z + 0.3, refr_z);
    refract_uv = mix(screen_uv, refract_uv, valid_refract);
    let scene_depth = textureSampleLevel(depth_texture, depth_sampler, refract_uv, 0);
    let path_offset = water_path_length(refract_uv, in.world_pos, vol);
    // Through a falling sheet the light passes its thickness, not all that is
    // between it and the wall.
    var path = mix(mix(path_direct, path_offset, valid_refract), in.depth, falling);
    // A lip is water over the wave's own face, not over the sand that the frame has
    // behind it: what comes through it is the light of a wave's body.
    let lip = shore_lip(sea.wave, in.cell_size);
    path = max(path, lip * WATER_LIP_BODY * sea.wave.first_train.x);
    // How far its underside looks down, where the sky does not light it.
    let hangs = lip * smoothstep(0.1, -0.4, dot(normal, water_up_here));

    var refracted = textureSampleLevel(scene_color, shared_samp, refract_uv, 0.0).rgb;
    // The sky laid the air over what lies under the water as far as the bed
    // itself. The water gets its own, as far as the surface, so the bed's is
    // taken out again first: or it is hazed twice.
    if sky_frame.planet.w >= 0.5 && !helio_is_sky(scene_depth) {
        let bed = helio_world_from_depth(cameras[helio_view].view_proj_inv, refract_uv, scene_depth);
        let km = distance(bed, cameras[helio_view].position_near.xyz) * 0.001;
        let air = aerial_perspective_at(sky_aerial, shared_samp, refract_uv, km, sky_aerial_reach(sky_frame));
        let through = aerial_transmittance_at(sky_aerial_transmittance, shared_samp, refract_uv, km, sky_aerial_reach(sky_frame));
        refracted = max(refracted - air.rgb, vec3f(0.0)) / max(through, vec3f(0.05));
    }

    // Caustics land on the submerged surface being looked at through the water,
    // so they are added before absorption attenuates the whole lot. Kept at
    // half strength: the field is a direct-light multiplier in Ultra-Water
    // (mean 1), and added on top of the already fully lit seabed it reads as a
    // bright web far harder than the reference does.
    if ADD_CAUSTICS && !helio_is_sky(scene_depth) {
        let scene_pos = helio_world_from_depth(cameras[helio_view].view_proj_inv, refract_uv, scene_depth);
        refracted += water_caustics(scene_pos, vol, refract_uv) * 0.5;
    }

    // ── Where there is foam ──────────────────────────────────────────────────
    var shore = sea.wave;
    // A lip is water that is thrown: little of the white lies on it, and less
    // under it, so that it stands off the foam below.
    let thrown = shore_lip(sea.wave, in.cell_size);
    shore.foam *= 1.0 - thrown * select(0.55, 0.85, dot(normal, water_up_here) < 0.0);
    let pixel = 2.0 * view_z * viewport.w / cameras[helio_view].proj[1][1];
    var foam_source = water_foam(max(refr_z - view_z, 0.0), pixel, in.surface_xz, sea, vol);
    // The wind's own whitecaps. Far off they are a share of each pixel.
    var far_white = 0.0;
    if ocean_phase.waves.x > 0.0 && !water_volume_is_mesh(vol) {
        let breaks = water_breaking(in.surface_xz, cascade_damp);
        let white = breaks.x * saturate(vol.extinction.w);
        foam_source = max(foam_source, white * (1.0 - breaks.y));
        far_white = white * breaks.y;
    }
    let shallow_depth = vol.shadow_params.w;
    // A mesh surface's depth at this pixel: straight down to the scene behind
    // it (the bed or the bank), so shallows and the edge follow the ground at
    // pixel resolution rather than the surface's cells.
    var mesh_depth = 1e4;
    if water_volume_is_mesh(vol) {
        let behind = textureSampleLevel(depth_texture, depth_sampler, screen_uv, 0);
        if !helio_is_sky(behind) {
            let bed = helio_world_from_depth(cameras[helio_view].view_proj_inv, screen_uv, behind);
            mesh_depth = max(water_at(in.world_pos).y - water_at(bed).y, 0.0);
        }
    }
    if water_volume_is_mesh(vol) && shallow_depth > 0.0 {
        // White water where a river runs shallow (riffles, its edges).
        // Aeration falls off with depth as (1 - d/threshold)^2, and the source
        // stays under the foam material's fill point, so even at the waterline
        // it is lace and filaments over open water, never a solid band.
        let shallow_t = 1.0 - smoothstep(0.0, shallow_depth, mesh_depth);
        foam_source = max(foam_source, WATER_SHALLOW_FOAM_PEAK * shallow_t * shallow_t);
    }
    // White water where it falls, fell or flows met, as the vertices tell.
    // Falling water has no bed: its edge is the lip.
    let churned = in.foam * WATER_CHURN_FOAM;
    foam_source = max(foam_source * (1.0 - falling), churned * saturate(vol.extinction.w));
    mesh_depth = mix(mesh_depth, max(in.depth, WATER_MESH_EDGE_FADE), falling);
    var foam = water_foam_material(pattern_xz, foam_source, shore, footprint);
    foam.coverage = max(foam.coverage, max(far_white, shore.unseen.y));
    let foam_look = FoamLook(
        normalize(normal - water_turn(in.surface_xz) * vec3f(foam.gradient.x, 0.0, foam.gradient.y)
            * (0.03 + 0.12 * foam.density)),
        mix(0.45, 1.0, smoothstep(0.15, 0.75, foam.billow)),
        smoothstep(0.2, 0.9, foam.density * (0.55 + 0.7 * foam.billow)),
    );

    // ── Medium ───────────────────────────────────────────────────────────────
    let transmittance = water_transmittance(path, vol);
    let crust         = water_crust(vol, pattern_xz, in.flow, footprint);
    let own_light     = water_own_light(vol, max(vol.extinction.rgb, vec3f(1e-4))) * (1.0 - crust);
    // (A mesh surface has no rest height to rise above: no crests.)
    let crest = select(max(water_at(in.world_pos).y, 0.0), 0.0, water_volume_is_mesh(vol));
    let suns  = water_suns(in.world_pos, normal, view_dir, light_dir, alpha, foam_look, crest,
        pattern_xz, footprint, false);
    // Ultra-Water weights the medium colour by ambient sky radiance and direct
    // sunlight.
    let inscatter     = vol.water_color.rgb * (water_sky_ambient(light_dir) + suns.in_water) + own_light;
    let sss = vol.water_color.rgb * suns.crests;
    let body = (inscatter * (1.0 - 0.6 * hangs) + sss * (1.0 - 0.5 * hangs)) * (1.0 - transmittance);
    let through_water = refracted * transmittance * (1.0 - hangs) + body;

    // ── Reflection ───────────────────────────────────────────────────────────
    var reflected_ray = reflect(view_dir, normal);
    // The sky's tables end at the horizon, and a sheet or a ripple at a slant
    // can mirror below it.
    if water_volume_is_mesh(vol) || shore_curls(shore, in.cell_size) > 0.0 {
        let under = max(0.02 - dot(reflected_ray, water_up_here), 0.0);
        reflected_ray = normalize(reflected_ray + water_up_here * under);
    }
    // (From under the lip it is the wave's face that is mirrored.)
    let reflected     = mix(water_reflection(in.world_pos, reflected_ray, normal, light_dir, vol), body, hangs);

    // Fade the reflection into the shoreline, otherwise the contact with
    // geometry reads as a hard analytic line.
    // A crust is too rough to mirror anything.
    let mirrors = 1.0 - crust;
    let strength = saturate(vol.reflection_refraction.x);
    let fresnel = water_fresnel(normal, view_dir, alpha) * water_shore_factor(path, vol) * mirrors
        * strength;
    var color   = mix(through_water, reflected, fresnel)
                + mirrors * (1.0 - hangs) * suns.glare;

    // ── Foam ─────────────────────────────────────────────────────────────────
    let local_lighting = water_local_lighting(
        in.position.xy, view_z, in.world_pos, normal, foam_look.normal, view_dir, alpha);
    color += (local_lighting.specular + suns.others.specular) * mirrors;
    let foam_tint_mix = max(foam_look.solid, smoothstep(0.3, 0.9, foam.pattern) * 0.6);
    let foam_albedo = mix(vec3f(0.62, 0.78, 0.82), vec3f(0.95), foam_tint_mix);
    // Lit as Ultra-Water does: the suns, and the sky as ambient.
    let foam_light = water_sky_ambient(light_dir) * 1.1 * foam_look.ao + suns.foam
        + (local_lighting.diffuse + suns.others.diffuse) * foam_look.ao;
    // Zero is the legacy value of this formerly-unused lane; interpret it as
    // Ultra-Water's default brightness so older volume rows remain visible.
    let foam_brightness = select(0.85, vol.reflection_refraction.w, vol.reflection_refraction.w > 0.0);
    let foam_color = foam_albedo * foam_brightness * foam_light * (0.94 + foam.billow * 0.12);
    color = mix(color, foam_color, foam.coverage * mix(0.8, 1.0, foam_look.solid));
    // The air between the eye and the surface, as the ground beside it has.
    if sky_frame.planet.w >= 0.5 {
        // (Through a portal, the air before its opening.)
        let in_air = portal_media_depth(helio_view, vec2i(in.position.xy), view_z) / view_z;
        let km = distance(in.world_pos, cameras[helio_view].position_near.xyz) * in_air * 0.001;
        let air = aerial_perspective_at(sky_aerial, shared_samp, screen_uv, km, sky_aerial_reach(sky_frame));
        let through = aerial_transmittance_at(sky_aerial_transmittance, shared_samp, screen_uv, km, sky_aerial_reach(sky_frame));
        color = color * through + air.rgb;
    }

    // Where the water ends it gives way to the scene behind it, unrefracted and
    // unlit by the water (that has its own air already): a mesh surface over
    // the last few centimetres of its depth, so the shoreline is where the
    // ground meets it, with no edge, and any other as `water_shown` says.
    var shown = smoothstep(0.0, WATER_MESH_EDGE_FADE, mesh_depth);
    if !water_volume_is_mesh(vol) {
        shown = water_shown(path_direct * max(-dot(view_dir, water_up_here), 0.0), pixel, cascade_damp.x);
    }
    if shown < 1.0 {
        let behind = textureSampleLevel(scene_color, shared_samp, screen_uv, 0.0).rgb;
        color = mix(behind, color, shown);
    }

    return vec4f(color, 1.0);
}

// ── Fragment: underwater ─────────────────────────────────────────────────────
// Looking UP at the surface from below. The refracted ray escapes into the sky
// through Snell's window; outside that cone the surface is a mirror onto the
// submerged scene.

fn fs_under(in: VertexOutput) -> vec4f {
    let vol       = volumes[in.vol_index];
    let light_dir = normalize(vol.sun_direction.xyz);
    let ior_water = max(vol.sim_params.x, 1.0);

    let sea       = water_sea_seen(in.surface_xz);
    let normal    = -water_total_normal_fragment(in.surface_xz, sea, in.cell_size);
    let view_dir  = normalize(in.world_pos - cameras[helio_view].position_near.xyz);

    let cascade_damp = sea.damp;
    let slope_variance = ocean_slope_variance(in.surface_xz, cascade_damp);
    let normal_dx = dpdx(normal);
    let normal_dy = dpdy(normal);
    let geometric_variance = min(0.25 * (dot(normal_dx, normal_dx) + dot(normal_dy, normal_dy)), 0.18);
    let alpha = sqrt(max(0.02 * 0.02 + slope_variance.x + slope_variance.y + sea.wave.unseen.x
        + water_unresolved_variance(in.wave_variance) * cascade_damp.z * cascade_damp.z + geometric_variance, 1e-4));

    let escape = water_escape(normal, view_dir, alpha, ior_water / IOR_AIR);
    var above_color = vec3f(0.0);
    if escape.w > 0.0 {
        above_color = sky_color(escape.xyz, light_dir);
    }

    // Reflected back down: what it meets on screen through the water between,
    // and the water itself where it meets nothing known.
    let reflected_ray = reflect(view_dir, normal);
    var below_color   = water_glow(vol, light_dir, dot(reflected_ray, water_up_here), 0.0);
    if vol.ssr_params.x > 0.5 {
        let hit = trace_ssr(in.world_pos, reflected_ray, normal, vol, false);
        let through = exp(-water_extinction(vol) * hit.distance) * hit.confidence;
        below_color = mix(below_color, hit.color, through);
    }

    let under_view_z = max(-(cameras[helio_view].view * vec4f(in.world_pos, 1.0)).z, cameras[helio_view].position_near.w);
    let local_lighting = water_local_lighting(
        in.position.xy, under_view_z, in.world_pos, normal, normal, view_dir, alpha);
    let suns = water_suns(in.world_pos, normal, view_dir, light_dir, alpha,
        FoamLook(normal, 1.0, 1.0), 0.0, in.surface_xz, 0.0, true);
    return vec4f(mix(below_color, above_color, escape.w)
        + local_lighting.specular + suns.others.specular, 1.0);
}

// ── Combined entry point ─────────────────────────────────────────────────────

// What the surface leaves its pass with: a channel that is not finite (a
// NaN or an infinity from a degenerate input) becomes 0 here, one dark
// pixel, instead of reaching the frame's reductions (exposure, bloom, the
// temporal history) and spreading over the whole picture.
fn water_finite(c: vec4f) -> vec4f {
    let exponent = bitcast<vec4<u32>>(c) & vec4<u32>(0x7f800000u);
    return select(c, vec4f(0.0), exponent == vec4<u32>(0x7f800000u));
}

/// Takes up the water of a fragment, and discards it where it shows none.
/// Whether it is seen from above.
fn water_shows(in: VertexOutput, front: bool) -> bool {
    helio_view = in.view;
    water_take(volumes[in.vol_index]);
    water_up_here = water_up(in.world_pos);
    if water_is_round() {
        // (Flat ground is lit all alike, and so is flat water.)
        water_from_eye = (in.world_pos - cameras[helio_view].position_near.xyz) * 0.001;
    }
    // (Asked for here: derivatives need every pixel to come by.)
    let across = max(length(dpdx(in.world_pos)), length(dpdy(in.world_pos)));
    water_blow(volumes[in.vol_index], in.world_pos, across);
    // Which side of the sea the camera is on is a property of the camera, not
    // of the fragment (Ultra-Water's `uCamSide`). Deciding it per fragment from
    // `camera.y > fragment.y` shaded every crest taller than the camera with
    // the underwater look. Far from the surface the answer is obvious; near
    // it, compare with the exact displaced height at the camera.
    let vol = volumes[in.vol_index];
    let mesh = water_volume_is_mesh(vol);
    let face = water_face(in.world_pos);
    if !portal_view_shows(helio_view, in.world_pos, vec2i(in.position.xy), in.position.z) { discard; }
    // A lake or pool draws inside its box only; a mesh is its own extent.
    if !mesh && !water_covers(in.surface_xz) { discard; }
    // Nor where it was dug away. (Less than half: what falls in from here is
    // drawn too, by who moves it, and begins at that edge.)
    if !mesh && water_change(in.surface_xz).hole > WATER_HOLE { discard; }
    // Resolve opaque occlusion before evaluating waves, normals and optics.
    if water_surface_occluded(in.position) { discard; }
    // (A portal is looked out of: its opening is on that side, wherever the eye
    // would stand behind it.)
    let cam = portal_view_enters(helio_view, cameras[helio_view].position_near.xyz, in.world_pos);
    // A mesh surface (a river falling along its course) has no one rest
    // height and no medium the camera can be in: it is seen from above.
    // (Either winding: a file's triangles may face either way.) Only a view
    // ray coming down meets it, as in the references (`main.rgen`: water only
    // where the ray goes down): a river on a hillside above the eye is seen through
    // its banks, from under its surface, where the sky's tables have no
    // answer for the downward mirrored ray.
    // Falling water has no underside: it is seen from any height.
    if mesh {
        let comes_down = dot(cam - in.world_pos, water_up_here) > 1e-3;
        if !comes_down && water_falling(face) <= 0.0 { discard; }
    }
    let eye = water_at(cam);
    var cam_above = eye.y > 0.0 || !water_contains(eye);
    if !mesh && abs(eye.y) < WATER_EYE_NEAR {
        // The frame's own view has one eye, so its surface was found once. Each
        // sight line through a portal comes in at a place of its own.
        var surface = in.eye_surface;
        if helio_view != 0u { surface = water_surface_for_eye(eye.xz, eye.y, 4u); }
        cam_above = eye.y > surface;
    }
    cam_above |= water_is_dry(eye);
    // Folded crests flip triangles: drop faces that cannot face the camera's
    // side (the top face is the front face, under a lip too).
    if !mesh && cam_above != front { discard; }
    return mesh || cam_above;
}

@fragment
fn fs_main(in: VertexOutput, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    if water_shows(in, front) {
        return water_finite(fs_above(in));
    }
    return water_finite(fs_under(in));
}

// ── Debug views ──────────────────────────────────────────────────────────────
// `debug_views.rs` lists them and has their scales, five colours each: those are
// `WATER_VIEW_COLOURS`.

override WATER_VIEW: u32 = 0u;
const WATER_VIEW_DEPTH: u32 = 0u;
const WATER_VIEW_FLOW: u32 = 1u;
const WATER_VIEW_WAVES: u32 = 2u;

/// `metres` on a scale of 0, 1, `step`, `step` squared and so on.
fn water_view_scale(metres: f32, step: f32) -> f32 {
    if metres < 1.0 { return max(metres, 0.0); }
    return 1.0 + log2(metres) / log2(step);
}

/// Which of the bounds' colours a flat water has at a place where a pixel is
/// `across` metres wide.
fn water_view_bounds(xz: vec2f, across: f32) -> f32 {
    let edge = min(xz - water.lo, water.hi - xz);
    if water.bounded && min(edge.x, edge.y) < max(3.0 * across, 0.05) { return 4.0; }
    let change = water_change(xz);
    if abs(change.height) > 0.005 || change.foam > 0.01 || change.hole > 0.01 { return 3.0; }
    if water_sea(xz).damp.x < 0.98 * water_calm { return 1.0; }
    return select(0.0, 2.0, water_change_level(xz) >= 0);
}

fn water_view(in: VertexOutput, view_dir: vec3f, above: bool, across: f32) -> f32 {
    let mesh = water_volume_is_mesh(volumes[in.vol_index]);
    if WATER_VIEW == WATER_VIEW_DEPTH {
        var depth = in.depth;
        if !mesh && above {
            let path = water_path_length(in.position.xy * viewport.zw, in.world_pos, volumes[in.vol_index]);
            depth = path * max(-dot(view_dir, water_up_here), 0.0);
        } else if !mesh {
            depth = water_sea(in.surface_xz).depth;
        }
        return water_view_scale(depth, 4.0);
    }
    if WATER_VIEW == WATER_VIEW_FLOW {
        return water_view_scale(select(0.0, length(in.flow), mesh), 2.0);
    }
    if WATER_VIEW == WATER_VIEW_WAVES {
        return 2.0 + select(water_at(in.world_pos).y, 0.0, mesh);
    }
    return select(water_view_bounds(in.surface_xz, across), 0.0, mesh);
}

@fragment
fn fs_view(in: VertexOutput, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let across = max(length(fwidth(in.surface_xz)), 1e-4);
    let above = water_shows(in, front);
    let view_dir = normalize(in.world_pos - cameras[helio_view].position_near.xyz);
    let at = clamp(water_view(in, view_dir, above, across), 0.0, 4.0);
    let first = min(u32(at), 3u);
    let colours = WATER_VIEW_COLOURS;
    let colour = mix(colours[5u * WATER_VIEW + first], colours[5u * WATER_VIEW + first + 1u], at - f32(first));
    // A little shape, so that the waves are told apart.
    let facing = abs(dot(water_face(in.world_pos), view_dir));
    return vec4f(colour * mix(0.75, 1.0, facing), 1.0);
}
