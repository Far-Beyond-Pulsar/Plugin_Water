//!use helio_prelude
//!use water_volume
//!use water_place
//!use water_change
//!use water_pick
//!use water_surf
//!use water_shore_surface
//!use frame_sky
//!use water_sky
//!use frame_media

// Camera-facing breaker spray and impact droplets. The places that throw spray
// are fixed ones where waves break (`spray.rs`), over the authored map and over
// the maps of round waters. Each vertex asks what the waves do there
// (`water_sea`), so spray leaves the crest that the surface draws. No per-frame
// CPU emitter simulation is required.

struct SprayParams {
    amount: f32,
    size: f32,
    max_distance: f32,
    emitter_count: u32,
    // The first emitter of each water of `WaterPlaces::surf`; those before are
    // of the authored map.
    waters: vec4<u32>,
    // x = the share of those waters' emitters that throw any.
    share: vec4f,
}
struct Impact { position_age: vec4f, radius_strength: vec4f }
struct SprayEmitter { position_seed: vec4f }
struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) alpha: f32,
    @location(2) seed: f32,
    @location(3) view_z: f32,
    // Its light, seen through the medium before it, and that medium's.
    @location(4) light: vec3f,
    @location(5) veil: vec3f,
    // The share of its life that is over.
    @location(6) spent: f32,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<storage, read> spray_emitters: array<SprayEmitter>;
// The surface over the eye of each water's row (`surface_draws.wgsl`).
@group(0) @binding(2) var<storage, read> eye_surfaces: array<f32>;
@group(0) @binding(4) var<storage, read> impacts: array<Impact>;
@group(0) @binding(5) var<storage, read> volumes: array<WaterVolume>;
@group(0) @binding(6) var ocean_displacement: texture_2d_array<f32>;
@group(0) @binding(7) var water_samp: sampler;
@group(0) @binding(8) var<uniform> ocean_phase: WaterPlaces;
@group(0) @binding(9) var<uniform> spray_params: SprayParams;
@group(0) @binding(10) var scene_depth: texture_depth_2d;
@group(0) @binding(11) var water_changes: texture_2d_array<f32>;
@group(0) @binding(12) var surface_depth: texture_depth_2d;
@group(0) @binding(13) var medium: texture_3d<f32>;
@group(0) @binding(14) var<uniform> medium_parameters: array<vec4f, 2>;
@group(0) @binding(20) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(21) var sky_view_lut: texture_2d<f32>;
fn water_sky_lut(uv: vec2f) -> vec3f {
    return textureSampleLevel(sky_view_lut, water_samp, uv, 0.0).rgb;
}

const PI: f32 = 3.141592653589793;

/// The light that droplets round `point` scatter to the eye: the sky's from all
/// sides, and the suns', the most of it onward.
fn spray_light(point: vec3f, sun_dir: vec3f) -> vec3f {
    water_up_here = water_up(point);
    let from_eye = point - cameras[0].position_near.xyz;
    if water_is_round() { water_from_eye = from_eye * 0.001; }
    let ray = normalize(from_eye);
    var light = water_sky_ambient(sun_dir);
    let has_sky = sky_frame.planet.w >= 0.5;
    let count = select(1u, sky_frame.directional_light_count.x, has_sky);
    for (var i = 0u; i < count; i++) {
        let to_sun = select(sun_dir, sky_frame.directional_lights[i * 3u].xyz, has_sky);
        light += water_sun_radiance(to_sun) * (0.8 + 0.6 * pow(max(dot(ray, to_sun), 0.0), 4.0));
    }
    return light;
}

/// The droplets at `point` as the eye sees them: lit, through the medium in front.
fn spray_seen(out: ptr<function, VertexOutput>, point: vec3f, sun_dir: vec3f) {
    (*out).light = spray_light(point, sun_dir);
    let far = medium_parameters[1].y;
    if far <= MEDIA_NEAR || (*out).view_z <= MEDIA_NEAR { return; }
    let clip = cameras[0].view_proj * vec4f(point, 1.0);
    let uv = helio_ndc_to_uv(clip.xy / clip.w - cameras[0].jitter_frame.xy);
    let w = media_grid_w((*out).view_z, far, textureDimensions(medium).z);
    let seen = textureSampleLevel(medium, water_samp, vec3f(uv, w), 0.0);
    (*out).light *= clamp(seen.a, 0.0, 1.0);
    (*out).veil = max(seen.rgb, vec3f(0.0));
}

/// Where an emitter of the breakers of `surf` is on the map of the water at hand:
/// at the point `at` of their depths. (The map lies on a ball, and tells only how
/// far along its two ways a place is: from the place under the eye it goes there
/// in steps, each of which misses by as much as the ball bends over it.)
fn spray_place(surf: WaterSurfMap, at: vec2f) -> vec2f {
    var xz = vec2f(0.0);
    for (var i = 0; i < 3; i++) {
        let place = water_out(xz, 0.0);
        let turn = water_turn(xz);
        // The two ways along the water there.
        let x = (surf.points[0].xyz * turn).xz;
        let y = (surf.points[1].xyz * turn).xz;
        let left = at - vec2f(dot(surf.points[0], vec4f(place, 1.0)), dot(surf.points[1], vec4f(place, 1.0)));
        let det = x.x * y.y - x.y * y.x;
        if abs(det) < 1e-12 { return xz; }
        xz += vec2f(left.x * y.y - left.y * x.y, left.y * x.x - left.x * y.x) / det;
    }
    return xz;
}

/// The volume whose breakers `surf` has, or `WATER_MAX_VOLUMES`.
fn spray_volume(surf: WaterSurf) -> u32 {
    for (var i = 0u; i < water_volume_rows(arrayLength(&volumes)); i++) {
        if water_volume_holds(volumes[i]) && volumes[i].glow_source.w == surf.row.x { return i; }
    }
    return WATER_MAX_VOLUMES;
}

/// The volume whose surface lies nearest to `point`, or `WATER_MAX_VOLUMES`.
fn spray_water(point: vec3f) -> u32 {
    var nearest = WATER_MAX_VOLUMES;
    var off = 1e30;
    for (var i = 0u; i < water_volume_rows(arrayLength(&volumes)); i++) {
        if !water_volume_holds(volumes[i]) { continue; }
        water_take(volumes[i]);
        let to = abs(water_at(point).y);
        if to < off {
            nearest = i;
            off = to;
        }
    }
    return nearest;
}

fn emitter_vertex(vertex: u32, instance: u32) -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4f(2.0, 2.0, 2.0, 1.0);
    if arrayLength(&volumes) == 0u || spray_params.amount <= 0.0
        || instance >= spray_params.emitter_count || instance >= arrayLength(&spray_emitters) { return out; }
    let emitter = spray_emitters[instance].position_seed;
    var its = -1;
    for (var i = 0; i < 4; i++) {
        if instance >= spray_params.waters[i] { its = i; }
    }
    // The water this emitter breaks on: none, no spray.
    var under = WATER_MAX_VOLUMES;
    var world_xz = shore_params.center_extent.xy + emitter.xy;
    if its < 0 {
        if shore_params.state.x < 0.5 { return out; }
        under = water_volume_covering(world_xz);
        if under >= WATER_MAX_VOLUMES { return out; }
        water_take(volumes[under]);
    } else {
        if fract(emitter.z * 97.0) >= spray_params.share.x { return out; }
        let surf = ocean_phase.surf[its];
        // (Only the narrower map has spray.)
        if distance(emitter.xy, surf.maps[0].about.xy) * surf.maps[0].its.y > spray_params.max_distance { return out; }
        under = spray_volume(surf);
        if under >= WATER_MAX_VOLUMES { return out; }
        water_take(volumes[under]);
        world_xz = spray_place(surf.maps[0], emitter.xy);
    }
    let dist = distance(water_out(world_xz, 0.0), cameras[0].position_near.xyz);
    if dist > spray_params.max_distance { return out; }

    // What the wave there does, and when its crest came by.
    let sea = water_sea(world_xz);
    if sea.depth < 0.3 || sea.wave.breaking <= 0.0 { return out; }
    let amplitude = sea.wave.first_train.x;
    let omega = sea.wave.first_train.z;
    let phase = sea.wave.first_train.w;
    // On a map of depths only a crest well into its break throws any. The
    // authored shore has its emitters in the surf zone only, and lower waves.
    var breaking = sea.wave.breaking;
    if its >= 0 { breaking = smoothstep(0.35, 0.8, breaking); }
    let strength = breaking * smoothstep(0.08, 0.35, amplitude);
    if strength <= 0.01 { return out; }
    let random_a = emitter.z;
    let random_b = emitter.w;
    // The white of a crest begins before its top does (`shore_wave`).
    let begins = mix(-0.35, 0.1, random_a);
    let age = (atan2(sin(phase), cos(phase)) - begins) / max(omega, 1e-3);
    let life = 0.7 + 1.3 * random_b;
    if age < 0.0 || age > life { return out; }

    // It leaves the lip of the crest as fast as the wave goes, and the air holds
    // it back.
    let wind = water_wind_displacement(world_xz, sea.damp, 0.0, true).y + water_change(world_xz).height;
    let crest = wind + SPRAY_CREST * amplitude;
    let dir = sea.wave.direction;
    let drag = 0.9;
    let gravity = 9.81;
    let ex = (1.0 - exp(-drag * age)) / drag;
    let k = max(sea.wave.first_train.y, 1e-4);
    let celerity = omega / k;
    // (Where the crest curls, it is the lip that throws spray, wherever that is.)
    let curls = shore_curls(sea.wave, 0.0);
    let thrown = shore_curl_at(sea.wave, curls, SHORE_LIP);
    let lip = shore_pitch(amplitude, amplitude / max(sea.depth, 0.05), k) + thrown.x;
    let side = vec2f(-dir.y, dir.x) * (fract(random_a * 31.7) - 0.5) * 1.6;
    let xz = world_xz + side + dir * (lip + celerity * (0.8 + 0.4 * fract(random_b * 17.3)) * ex);
    let throws = fract(random_a * 7.9);
    let vy = (0.8 + 5.0 * throws * throws) * sqrt(max(amplitude, 0.0));
    let y = crest + thrown.y + (vy + gravity / drag) * ex - gravity * age / drag;
    // How high the water stands where it left.
    let height = wind + max(sea.wave.displacement.y + thrown.y, min(sea.wave.displacement.y, 0.0));
    if y < height - 0.3 { return out; }
    // Nor is there any under the water where it is by now, or before an eye that
    // is under it.
    let over = y - water_surface_height_at(xz, 0.0, true, 1u);
    if over < -0.3 { return out; }
    let eye = water_at(cameras[0].position_near.xyz);
    if eye.y < 0.5 + 2.0 * amplitude && eye.y < eye_surfaces[under] { return out; }

    let quad = array<vec2f, 6>(vec2f(-1.0,-1.0), vec2f(1.0,-1.0), vec2f(1.0,1.0), vec2f(-1.0,-1.0), vec2f(1.0,1.0), vec2f(-1.0,1.0));
    let q = quad[vertex % 6u];
    // Large, and mostly empty: what lies in it is torn (`spray_covers`), and that of
    // one place runs into that of the next.
    let size = (0.42 + 0.5 * age) * (0.6 + 0.8 * fract(random_b * 5.3)) * spray_params.size * sqrt(max(amplitude / 0.5, 0.0));
    let world_pos = water_out(xz, y);
    let view_pos = cameras[0].view * vec4f(world_pos, 1.0);
    let billboard = view_pos + vec4f(q * size, 0.0, 0.0);
    out.position = cameras[0].proj * billboard;
    out.uv = q;
    out.seed = random_a;
    out.view_z = -view_pos.z;
    out.spent = age / life;
    spray_seen(&out, world_pos, normalize(volumes[under].sun_direction.xyz));
    let thick = select(1.0, SPRAY_AUTHORED_THICK, its < 0);
    out.alpha = thick * strength * spray_params.amount * smoothstep(0.0, 0.08, age) * (1.0 - out.spent)
        * smoothstep(-0.3, 0.2, min(y - height, over))
        * (1.0 - smoothstep(spray_params.max_distance * 0.7, spray_params.max_distance, dist))
        * smoothstep(2.5, 10.0, out.view_z);
    return out;
}

/// How high the top of a crest stands above the rest, of its amplitude
/// (`shore_wave`, where the phase is 0).
const SPRAY_CREST: f32 = 1.22;
/// How much thicker the spray of the authored shore is than its waves make it:
/// they are low, and of a sprite that is mostly empty (`spray_covers`) so little
/// would be left that nobody saw it.
const SPRAY_AUTHORED_THICK: f32 = 2.5;

@vertex
fn vs_breaker(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> VertexOutput {
    return emitter_vertex(vertex, instance);
}

@vertex
fn vs_impact(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4f(2.0, 2.0, 2.0, 1.0);
    out.uv = vec2f(0.0); out.alpha = 0.0; out.seed = 0.0; out.view_z = 0.0;
    if spray_params.amount <= 0.0 || arrayLength(&volumes) == 0u { return out; }
    let impact_index = instance / 64u;
    let particle = instance % 64u;
    if impact_index >= arrayLength(&impacts) { return out; }
    let e = impacts[impact_index];
    let age = e.position_age.w;
    let energy = e.radius_strength.y;
    if energy <= 0.0 || age < 0.0 || age > 1.6 { return out; }
    let seed = f32(particle + impact_index * 67u);
    let r1 = hash21(vec2f(seed, 1.7));
    let r2 = hash21(vec2f(seed, 8.3));
    let r3 = hash21(vec2f(seed, 4.1));
    let life = 0.5 + 1.1 * r2;
    if age > life { return out; }
    let drag = 1.2; let gravity = 9.81;
    let ex = (1.0 - exp(-drag * age)) / drag;
    let angle = r1 * 2.0 * PI;
    let outward = vec2f(cos(angle), sin(angle));
    let strength = sqrt(max(energy / 0.2, 0.0));
    let vy = (1.5 + 4.0 * r3 * r3) * strength;
    let xz = e.position_age.xz + outward * (e.radius_strength.x * (0.6 + 0.5 * r2) + (0.5 + 2.0 * r3) * strength * ex);
    let y = e.position_age.y + (vy + gravity / drag) * ex - gravity * age / drag;
    if y < e.position_age.y - 0.2 { return out; }
    let q = array<vec2f, 6>(vec2f(-1.0,-1.0), vec2f(1.0,-1.0), vec2f(1.0,1.0), vec2f(-1.0,-1.0), vec2f(1.0,1.0), vec2f(-1.0,1.0))[vertex % 6u];
    let size = (0.1 + 0.35 * age) * (0.5 + r2) * spray_params.size;
    let world_pos = vec3f(xz.x, y, xz.y);
    let view_pos = cameras[0].view * vec4f(world_pos, 1.0);
    // Up, and the light, are those of the water that it fell into.
    let under = spray_water(e.position_age.xyz);
    if under >= WATER_MAX_VOLUMES { return out; }
    water_take(volumes[under]);
    out.position = cameras[0].proj * (view_pos + vec4f(q * size, 0.0, 0.0));
    out.uv = q; out.seed = r1; out.view_z = -view_pos.z; out.spent = age / life;
    spray_seen(&out, world_pos, normalize(volumes[under].sun_direction.xyz));
    out.alpha = spray_params.amount * 0.6 * smoothstep(0.0, 0.05, age) * (1.0 - out.spent)
        * smoothstep(-0.2, 0.1, y - e.position_age.y) * smoothstep(1.0, 4.0, out.view_z);
    return out;
}

/// Droplets across half of a sprite.
const SPRAY_DROPS: f32 = 16.0;
/// The share of a sprite that they cover.
const SPRAY_DROPS_COVER: f32 = 0.07;

/// How much of the pixel at `uv` droplets cover: at most one in each cell, few of
/// them large, drawn out as they fly. They shrink as `spent` goes to 1. Those
/// smaller than a pixel are their share of it.
fn spray_drops(uv: vec2f, seed: f32, spent: f32) -> f32 {
    let angle = (seed - 0.5) * 1.6;
    let turned = vec2f(cos(angle), sin(angle));
    let at = vec2f(dot(uv, turned), 0.6 * dot(uv, vec2f(-turned.y, turned.x))) * SPRAY_DROPS
        + vec2f(seed * 61.0, seed * 23.0);
    let pixel = max(length(dpdx(at)), length(dpdy(at)));
    let cell = floor(at);
    let one = hash21(cell);
    let other = hash21(cell + vec2f(17.3, 5.1));
    let radius = (0.07 + 0.33 * one * one * one) * (1.0 - 0.6 * spent);
    let off = at - cell - 0.5 - (vec2f(other, fract(other * 13.7)) - 0.5) * (1.0 - 2.0 * radius);
    let there = step(fract(other * 71.3), 0.65);
    let drop = there * clamp((radius - length(off)) / max(pixel, 0.05) + 0.5, 0.0, 1.0);
    return mix(drop, SPRAY_DROPS_COVER, smoothstep(0.3, 0.8, pixel));
}

/// How much of the pixel the spray hides.
fn spray_covers(in: VertexOutput) -> f32 {
    let r = length(in.uv);
    let drops = spray_drops(in.uv, in.seed, in.spent);
    if in.alpha <= 0.0 || r >= 1.0 { return 0.0; }
    let round = 1.0 - r * r;
    // Shreds of mist with droplets in and round them, another in each sprite, that
    // tear on as they thin. They end before the sprite does, so it has no edge.
    let angle = in.seed * 2.0 * PI;
    let turned = vec2f(cos(angle), sin(angle));
    let at = vec2f(dot(in.uv, turned), dot(in.uv, vec2f(-turned.y, turned.x))) + in.seed * vec2f(31.0, 17.0);
    let torn = 0.5 * value_noise(at * 2.7) + 0.3 * value_noise(at * 6.1 + vec2f(5.0, 0.0))
        + 0.2 * value_noise(at * 14.3 + vec2f(0.0, 9.0));
    let thick = 1.5 * torn + 0.55 * round - 1.0 - 0.35 * in.spent;
    let ends = in.alpha * smoothstep(0.0, 0.35, round);
    let covers = ends * (0.5 * smoothstep(0.0, 0.5, thick) + 0.9 * drops * smoothstep(-0.35, 0.1, thick));

    // Softly into what stands behind it, the water too.
    let pixel = vec2i(in.position.xy);
    let behind = helio_depth_nearest(
        textureLoad(scene_depth, min(pixel, vec2i(textureDimensions(scene_depth)) - 1), 0),
        textureLoad(surface_depth, min(pixel, vec2i(textureDimensions(surface_depth)) - 1), 0),
    );
    if helio_is_sky(behind) { return min(covers, 1.0); }
    return min(covers, 1.0) * smoothstep(0.0, 0.6, helio_view_depth(cameras[0].proj, behind) - in.view_z);
}

fn spray_colour(in: VertexOutput, covers: f32) -> vec4f {
    let light = (vec3f(0.94, 0.97, 1.0) * in.light + in.veil) * covers;
    return vec4f(helio_scene_color(light, cameras[0].view_info.z), covers);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    return spray_colour(in, spray_covers(in));
}

struct Reactive {
    @location(0) colour: vec4f,
    // Droplets tell no motion of their own: the temporal resolve keeps that much
    // less of the pixel's past.
    @location(1) mask: f32,
}

@fragment
fn fs_reactive(in: VertexOutput) -> Reactive {
    let covers = spray_covers(in);
    return Reactive(spray_colour(in, covers), covers);
}
