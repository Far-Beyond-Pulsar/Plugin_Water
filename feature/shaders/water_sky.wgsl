// The sky as the water sees it, shared by the surface and the underwater
// medium so the underside and the fog are one colour. Needs the `atmosphere`
// snippet, `water_volume`, an `atmosphere: SkyFrame` binding, and
// `fn water_sky_lut(uv: vec2f) -> vec3f` sampling the sky-view LUT.

/// The place whose water is lit: up there, and where it is from the eye (km).
/// Over a planet both change across the view.
var<private> water_up_here: vec3f = vec3f(0.0, 1.0, 0.0);
var<private> water_from_eye: vec3f = vec3f(0.0);

/// `ray`, mirrored up where it goes down.
fn water_ray_up(ray: vec3f) -> vec3f {
    return ray + water_up_here * max(-2.0 * dot(ray, water_up_here), 0.0);
}

/// Sky radiance along `ray` (sun-illuminance units, as the scene is lit in):
/// the sky-view LUT the sky itself is drawn from. Downward rays mirror up, as
/// Ultra-Water's `R.y = abs(R.y)` does, so a tilted facet never reflects
/// black ground.
fn sky_color(ray: vec3f, light_dir: vec3f) -> vec3f {
    if sky_frame.planet.w >= 0.5 {
        let dir = normalize(water_ray_up(ray));
        let angles = sky_view_direction_angles(sky_frame, dir);
        let uv = sky_view_uv(sky_frame.params, length(sky_frame.eye.xyz), angles.x, angles.y);
        // The sky-view LUT already contains the summed radiance of all
        // directional lights in the atmosphere.
        return water_sky_lut(uv);
    }
    let up      = clamp(dot(ray, water_up_here), 0.0, 1.0);
    let horizon = vec3f(0.80, 0.90, 1.00);
    let zenith  = vec3f(0.10, 0.30, 0.80);
    let sky     = mix(horizon, zenith, up * up);
    let spec    = pow(max(0.0, dot(normalize(light_dir), ray)), 5000.0);
    return sky + vec3f(spec) * vec3f(10.0, 8.0, 6.0);
}

/// The sun's radiance at the sea (Ultra-Water's `uSunColor`: ground
/// illuminance / pi), reddened by the air it crosses at a low sun.
fn water_sun_radiance(sun_dir: vec3f) -> vec3f {
    if sky_frame.planet.w >= 0.5 {
        let light_direction = normalize(sun_dir);
        var energy = vec3f(0.0);
        for (var i = 0u; i < sky_frame.directional_light_count.x; i++) {
            let base = i * 3u;
            let light_dir = normalize(sky_frame.directional_lights[base].xyz);
            if dot(light_direction, light_dir) > 0.9999 {
                energy += sky_frame.directional_lights[base + 1u].rgb;
            }
        }
        return energy * sky_transmittance_towards(sky_frame, water_from_eye, light_direction) / HELIO_PI;
    }
    return vec3f(3.0, 2.82, 2.46) / HELIO_PI;
}

/// The sky's mean radiance over the whole sphere: what Ultra-Water reads from
/// the lowest mip of its sky cube to light the water column. The sky pass
/// already integrates it: its irradiance SH, for a surface facing up, is the
/// cosine-weighted upper-hemisphere radiance in scene units, and the lower
/// hemisphere is unlit, so the sphere mean is half of it. (Averaging a few
/// samples by hand over-weighted the sun's aureole several times over.)
fn water_sky_ambient(sun_dir: vec3f) -> vec3f {
    if sky_frame.planet.w >= 0.5 {
        return 0.5 * sky_irradiance(sky_frame, water_up_here);
    }
    return 0.5 * sky_color(water_up_here, sun_dir);
}

/// What a ray without end sees in the water from `depth` metres under its
/// surface: the deep water's colour, darker with the depth and brighter looking
/// up to the light, and the light it gives by itself. `climb` is the ray's
/// share upwards.
fn water_glow(vol: WaterVolume, sun_dir: vec3f, climb: f32, depth: f32) -> vec3f {
    return vol.water_color.rgb * water_murk(vol)
        * (water_sky_ambient(sun_dir)
            + water_sun_radiance(sun_dir) * max(dot(sun_dir, water_up_here), 0.0))
        * exp(-max(vol.extinction.rgb, vec3f(1e-4)) * depth * 0.5)
        * mix(0.55, 1.35, climb * 0.5 + 0.5)
        + water_own_light(vol, water_extinction(vol));
}
