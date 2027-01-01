// A water volume's row (`helio_pass_water_sim::WATER_VOLUME_SNIPPET`,
// marker `water_volume`): `GpuWaterVolume` (gpu_types.rs) field for field,
// 16 vec4s, 256 bytes. Every water shader that reads the volumes' rows (the
// surface, caustics, simulation, spray, underwater passes, transmission)
// declares its own binding of `array<WaterVolume>` and takes the row from
// here; it never declares the row.

struct WaterVolume {
    bounds_min:            vec4f,  // xyz = min corner
    bounds_max:            vec4f,  // xyz = max corner, w = surface (rest) height
    wave_params:           vec4f,  // x = amplitude (metres), y = frequency, z = speed, w = steepness
    wave_direction:        vec4f,  // xy = direction (XZ)
    water_color:           vec4f,  // xyz = medium colour, w = Jacobian foam bias
    extinction:            vec4f,  // xyz = absorption per metre (Beer-Lambert), w = Jacobian foam scale
    reflection_refraction: vec4f,  // x = reflection, y = refraction, z = fresnel power, w = foam brightness
    caustics_params:       vec4f,  // x = enabled, y = intensity, z = scale, w = speed
    fog_params:            vec4f,  // x = density, y = god rays intensity, of a mesh surface: z = its reach
                                   // (m), w = how long ago it is drawn (s)
    sim_params:            vec4f,  // x = ior, y = caustic intensity, z = fresnel min, w = density
    shadow_params:         vec4f,  // x = rim, y = how much of its own light a crust keeps, z = ambient occlusion,
                                   // w = shallow white-water depth (m, mesh surfaces; 0 = none)
    sun_direction:         vec4f,  // xyz = toward the sun, w = 1 when the scene has one
    ssr_params:            vec4f,  // x = enable, y = max steps, z = step size, w = thickness
    glow_source:           vec4f,  // xyz = the light it gives by itself a metre, w = the source row + 1
    wind_params:           vec4f,  // xy = direction (XZ), z = strength, w = own wind
    shape:                 vec4f,  // z = 1 bounded,
                                   // w = the source row + 1 of a volume whose surface is a mesh (0: flat)
}

// The volume rows a shader may walk (`helio_pass_water_sim::MAX_SIM_VOLUMES`).
// A host's buffer can be longer than that (rows indexed by entity), and no
// pass draws or simulates a row past it.
const WATER_MAX_VOLUMES: u32 = 8u;

// The bound of every loop over the rows, of a buffer `length` rows long.
fn water_volume_rows(length: u32) -> u32 {
    return min(length, WATER_MAX_VOLUMES);
}

// Whether the surface of `vol` is a mesh (`helio_water_api::surface`): a
// river or lake following the land, drawn from its own triangles, never the
// flat surface at the rest height.
fn water_volume_is_mesh(vol: WaterVolume) -> bool {
    return vol.shape.w > 0.5;
}

// Whether `vol` is a placed volume: the rows past the placed ones are zero
// (no extent), and a zero row would otherwise read as an unbounded ocean at
// the frame origin's height, putting every eye below that height under water.
fn water_volume_live(vol: WaterVolume) -> bool {
    return any(vol.bounds_max.xyz - vol.bounds_min.xyz > vec3f(1e-4));
}

/// What the water scatters a metre, 1/m: the volume's fog density (its
/// default, 0.03, is Ultra-Water's UnderwaterPass).
fn water_scattering(vol: WaterVolume) -> f32 {
    return max(vol.fog_params.x, 0.0);
}

/// The light the water takes from a ray a metre, 1/m.
fn water_extinction(vol: WaterVolume) -> vec3f {
    return max(vol.extinction.rgb, vec3f(1e-4)) + vec3f(water_scattering(vol));
}

/// The scattering the look of water seen from above is tuned with.
const WATER_DEFAULT_SCATTERING: f32 = 0.03;

/// The light the water takes a metre from a ray that looks in from above:
/// its absorption, plus what it scatters beyond the default, so that water at
/// the default looks as it was tuned.
fn water_body_extinction(vol: WaterVolume) -> vec3f {
    return max(vol.extinction.rgb + vec3f(water_scattering(vol) - WATER_DEFAULT_SCATTERING),
        vec3f(1e-4));
}

/// How much brighter the water's own colour is than at the default
/// scattering: the share of the light taken that is scattered rather than
/// absorbed, against that share at the default. Never darker.
fn water_murk(vol: WaterVolume) -> vec3f {
    let share = vec3f(water_scattering(vol)) / water_extinction(vol);
    let absorbed = max(vol.extinction.rgb, vec3f(1e-4));
    let usual = vec3f(WATER_DEFAULT_SCATTERING) / (absorbed + vec3f(WATER_DEFAULT_SCATTERING));
    return max(share / usual, vec3f(1.0));
}

/// What a ray without end meets of the light the water gives by itself: each
/// metre gives as much, less what the water before it takes, `extinction` a
/// metre.
fn water_own_light(vol: WaterVolume, extinction: vec3f) -> vec3f {
    return vol.glow_source.rgb / extinction;
}
