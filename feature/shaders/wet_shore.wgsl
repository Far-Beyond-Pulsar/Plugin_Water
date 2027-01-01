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
    // How much the ground shows that it was wet, once the film is off it: little
    // where the waves run up no more than a hand's breadth, as on a lake, whose
    // band would otherwise lie there dark and never move.
    marks: f32,
}

/// How high above the sea at rest its waves run up, m: 2 in 100 come higher.
/// (Stockdon et al. 2006, of waves `high` metres from trough to crest and `long`
/// in deep water, on a beach that rises 1 in 20.)
fn wet_run_up(high: f32, long: f32) -> f32 {
    return 0.06 * sqrt(high * long);
}

/// The part of a wave's time in which the water runs up; then it drains.
const WET_RISES: f32 = 0.45;
/// Seconds in which drained ground loses most of its shine.
const WET_DRIES: f32 = 9.0;

/// How far up its reach the water stands `phase` (0 to 1) of a wave's time after
/// its crest came: slower and slower up, and then faster and faster back.
fn wet_stands(phase: f32) -> f32 {
    let off = (phase - WET_RISES) / select(1.0 - WET_RISES, WET_RISES, phase < WET_RISES);
    return 1.0 - off * off;
}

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
    let dry = Wet(0.0, 0.0, 0.0, 0.0, 0.0);
    let surf = wet_surf(xz);
    if surf.share <= 1e-4 { return dry; }
    let turn = 2.0 * HELIO_PI;
    let long = turn * 9.81 / (surf.often * surf.often);
    let runup = wet_run_up(2.0 * surf.high * surf.share * surf_group(surf) * surf.swell, long);
    if runup < 0.02 { return dry; }
    // On a flat beach the water has no time to get so high: it runs up no farther
    // than its speed at the coast takes it until it turns.
    let period = turn / surf.often;
    let reach = 0.5 * sqrt(2.0 * 9.81 * runup) * WET_RISES * period;
    // (Behind the coast `travel` counts on at the speed of a wave in 0.3 m of water.)
    let inland = max(-1.7155 * surf.travel, 0.0);
    // Where the place is, of all that the waves reach. The front is ragged.
    let place = max(height / runup, inland / reach) + 0.2 * (value_noise(surf.fine * 0.45) - 0.5);
    if place > 1.4 { return dry; }
    let near = 1.0 - smoothstep(40.0, 120.0, far);
    let waves = (surf.often * max(surf.travel, 0.0) + surf.phases.x + surf_bend(surf)) / turn;
    let phase = fract(waves);
    var wet = Wet(0.0, 0.0, 1.0 - smoothstep(0.75, 1.4, place), 0.0,
        mix(0.25, 1.0, smoothstep(0.1, 0.4, runup)));
    // This wave, and what the last one left.
    for (var ago = 0; ago < 2; ago++) {
        // Not every one comes as far.
        let wave = floor(waves) - f32(ago);
        let comes = mix(0.45, 1.0, value_noise(surf.place * 0.02 + vec2f(wave * 7.3, wave * 3.1)));
        if place >= comes { continue; }
        let film = comes * wet_stands(phase) - place;
        // A wave that only just gets here leaves little: nothing has an edge
        // where one place is reached and the next is not.
        let got = smoothstep(0.0, 0.1, comes - place);
        if ago == 0 && film > 0.0 {
            wet.film = saturate(film / 0.12);
            wet.shine = got;
            // Foam along the front as it comes, then lace that thins out.
            let front = 1.0 - smoothstep(0.0, 0.15, film);
            let rises = 1.0 - smoothstep(0.9 * WET_RISES, 1.4 * WET_RISES, phase);
            let holes = value_noise(surf.fine * 1.7) * 0.6 + value_noise(surf.fine * 4.3) * 0.4;
            let lace = mix(0.1, smoothstep(0.5, 0.7, holes), near) * (1.0 - phase) * smoothstep(0.2, 0.5, runup);
            wet.foam = max(front * rises * mix(1.0, smoothstep(0.25, 0.65, holes), near), 0.6 * lace)
                * smoothstep(0.0, 0.02, film);
            break;
        }
        // Since when it is bare.
        let left = WET_RISES + (1.0 - WET_RISES) * sqrt(1.0 - max(place, 0.0) / comes);
        let since = phase - left + f32(ago);
        if since > 0.0 { wet.shine = max(wet.shine, got * exp(-since * period / WET_DRIES)); }
    }
    // What is under the water at rest is seen through it.
    let under = smoothstep(-0.6, -0.1, height);
    // A wave that runs up no more than that hand's breadth leaves a film too
    // thin to darken or smooth the ground much: on a nearly level step it would
    // lie over the whole of it.
    let thin = mix(0.25, 1.0, smoothstep(0.1, 0.25, runup));
    return Wet(wet.film * thin * under, wet.foam * under, wet.damp * under, wet.shine * under, wet.marks);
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
    return Wet(0.0, 0.0, 0.0, 0.0, 0.0);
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
    // Sand that a wave was on lately is dark, up to where it came; what only the
    // highest reach is a little darker than the dry. It shines under the film.
    let dark = mix(1.0, 0.55, max(wet.film, wet.marks * (0.25 * wet.damp + 0.75 * wet.shine)));
    let foam = 0.8 * wet.foam;
    // (A thin film follows what it lies on: as smooth as open water, each face of
    // blocky ground would mirror the sky by itself.)
    let smooth_share = max(0.75 * wet.film, wet.marks * max(0.4 * wet.shine, 0.1 * wet.damp)) * (1.0 - foam);
    return Over(
        vec4<f32>(vec3<f32>(0.78, 0.84, 0.84) * foam, dark * (1.0 - foam)),
        vec4<f32>(0.0, 0.22 * smooth_share + 0.6 * foam, 0.0, (1.0 - smooth_share) * (1.0 - foam)),
    );
}
