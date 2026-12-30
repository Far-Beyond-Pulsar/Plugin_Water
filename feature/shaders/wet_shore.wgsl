//!use helio_prelude
//!use frame_surface
//!use water_volume
//!use water_place
//!use water_surf

// The ground by the water where waves run up it: a film of water that comes with
// each wave and drains, the foam along its front, and the damp ground it leaves.
// Drawn over the G-buffer once every surface is in it, so sand, rocks and
// whatever stands there get wet alike, and the frame's lighting does the rest.

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<storage, read> volumes: array<WaterVolume>;
@group(0) @binding(2) var<uniform> ocean_phase: WaterPlaces;
// `helio_frame_api::lighting::VIEW_REMAPS`: a remapped pixel's ground is where
// its content really is.
@group(0) @binding(3) var<uniform> view_remaps: array<mat4x4<f32>, 1024>;
@group(0) @binding(4) var gbuf_depth: texture_depth_2d;
@group(0) @binding(5) var gbuf_surface_tag: texture_2d<f32>;
@group(0) @binding(6) var gbuf_specular: texture_2d<u32>;

/// How wet a place is.
struct Wet {
    // How much water is on it, how much foam, and how damp it is: 0 to 1.
    film: f32,
    foam: f32,
    damp: f32,
    // How much of its shine it still has since the water drained.
    shine: f32,
}

/// How high above the sea at rest its waves run up, m: 2 in 100 come higher.
/// (Stockdon et al. 2006, of waves `high` metres from trough to crest and `long`
/// in deep water, on a beach that rises 1 in 20.)
fn wet_run_up(high: f32, long: f32) -> f32 {
    return 0.06 * sqrt(high * long);
}

/// The part of a wave's time in which the water runs up; then it drains.
const WET_RISES: f32 = 0.3;
/// Seconds in which drained ground loses most of its shine.
const WET_DRIES: f32 = 5.0;

/// The breakers of the water at hand by the ground at `xz` of its map.
fn wet_surf(xz: vec2f) -> Surf {
    if water_has_shore() { return surf_authored(xz, shore_field(xz, 0)); }
    var surf = surf_told(xz, vec4f(water_out(xz, 0.0), 1.0));
    surf.share *= water_calm;
    return surf;
}

/// How wet ground is `height` metres above the water at rest, over the place `xz`
/// of its map, seen from `far` metres.
fn wet_ground(xz: vec2f, height: f32, far: f32) -> Wet {
    let dry = Wet(0.0, 0.0, 0.0, 0.0);
    let surf = wet_surf(xz);
    if surf.share <= 1e-4 { return dry; }
    let turn = 2.0 * HELIO_PI;
    let long = turn * 9.81 / (surf.often * surf.often);
    // Behind the coast `travel` counts on at the speed of a wave in 0.3 m of water:
    // what lies as low 60 m inland, in a cave say, stays dry.
    let inland = 1.0 - smoothstep(35.0, 60.0, -1.7155 * surf.travel);
    let runup = wet_run_up(2.0 * surf.high * surf.share * surf_group(surf) * surf.swell, long) * inland;
    if runup < 0.02 || height > 1.5 * runup { return dry; }
    // The front is ragged.
    let near = 1.0 - smoothstep(40.0, 120.0, far);
    let ragged = 0.12 * runup * (value_noise(surf.fine * 0.45) - 0.5);
    let over = height + ragged;
    let damp = 1.0 - smoothstep(runup, 1.5 * runup, height);
    let phase = fract((surf.often * max(surf.travel, 0.0) + surf.phases.x + surf_bend(surf)) / turn);
    var wet = Wet(0.0, 0.0, damp, 0.0);
    if over < runup {
        let stands = runup * select(
            cos((phase - WET_RISES) / (1.0 - WET_RISES) * 0.5 * HELIO_PI),
            sin(phase / WET_RISES * 0.5 * HELIO_PI),
            phase < WET_RISES,
        );
        let film = stands - over;
        wet.film = saturate(film / 0.08);
        if film > 0.0 {
            wet.shine = 1.0;
            // Foam along the front as it comes, then lace that thins out.
            let front = 1.0 - smoothstep(0.0, max(0.05, 0.12 * runup), film);
            let comes = 1.0 - smoothstep(0.9 * WET_RISES, 1.6 * WET_RISES, phase);
            let holes = value_noise(surf.fine * 1.7) * 0.6 + value_noise(surf.fine * 4.3) * 0.4;
            let lace = mix(0.25, smoothstep(0.5, 0.7, holes), near) * (1.0 - phase) * smoothstep(0.2, 0.5, runup);
            wet.foam = max(front * comes * mix(1.0, 0.6 + 0.4 * holes, near), 0.6 * lace);
        } else {
            // Since when it is bare.
            let left = WET_RISES + (1.0 - WET_RISES) * acos(clamp(over / runup, 0.0, 1.0)) / (0.5 * HELIO_PI);
            let since = fract(phase - left + 1.0) * turn / surf.often;
            wet.shine = exp(-since / WET_DRIES);
        }
    }
    // What is under the water at rest is seen through it.
    let under = smoothstep(-0.6, -0.1, height);
    return Wet(wet.film * under, wet.foam * under, wet.damp * under, wet.shine * under);
}

/// The same at `point` in the world: by the first water whose waves reach it.
fn wet_at(point: vec3f, far: f32) -> Wet {
    for (var i = 0u; i < water_volume_rows(arrayLength(&volumes)); i++) {
        let vol = volumes[i];
        if !water_volume_live(vol) || water_volume_is_mesh(vol) { continue; }
        water_take(vol);
        if water.surf < 0 && !water_has_shore() { continue; }
        let at = water_at(point);
        // (The highest of seas runs up 4 m.)
        if at.y < -0.6 || at.y > 6.0 || !water_covers(at.xz) { continue; }
        let wet = wet_ground(at.xz, at.y, far);
        if wet.damp > 0.0 { return wet; }
    }
    return Wet(0.0, 0.0, 0.0, 0.0);
}

/// Covers the picture where any water has breakers, and nothing else.
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    if shore_params.state.x < 0.5 && ocean_phase.surf[0].row.x == 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 0.0, 1.0);
}

/// What the target keeps of itself is in `a`, what it gets in the rest.
struct Over {
    @location(0) albedo: vec4<f32>,
    // Of the ORM only the roughness is written.
    @location(1) orm: vec4<f32>,
}

@fragment
fn fs_main(@builtin(position) clip_pos: vec4<f32>) -> Over {
    let pix = vec2<i32>(clip_pos.xy);
    let depth = textureLoad(gbuf_depth, pix, 0);
    if helio_is_sky(depth) { discard; }
    let uv = clip_pos.xy / vec2<f32>(textureDimensions(gbuf_depth));
    let world_h = cameras[0].view_proj_inv * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    var point = world_h.xyz / world_h.w;
    let far = distance(point, cameras[0].position_near.xyz);
    let chain = gbuffer_remap_of(textureLoad(gbuf_surface_tag, pix, 0).rg);
    if chain >= 0 { point = (view_remaps[chain] * vec4<f32>(point, 1.0)).xyz; }
    let wet = wet_at(point, far);
    if wet.damp <= 0.0 { discard; }
    if (textureLoad(gbuf_specular, pix, 0).x & GBUFFER_SPECULAR_NO_OVERLAYS) != 0u { discard; }
    let dark = mix(1.0, 0.62, max(wet.film, max(0.6 * wet.damp, 0.8 * wet.shine)));
    let foam = 0.8 * wet.foam;
    let smooth_share = max(wet.film, 0.8 * max(wet.shine, 0.3 * wet.damp)) * (1.0 - foam);
    return Over(
        vec4<f32>(vec3<f32>(0.78, 0.84, 0.84) * foam, dark * (1.0 - foam)),
        vec4<f32>(0.0, 0.09 * smooth_share + 0.6 * foam, 0.0, (1.0 - smooth_share) * (1.0 - foam)),
    );
}
