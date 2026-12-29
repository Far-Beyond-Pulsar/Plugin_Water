//! A water volume's row as the shaders read it.

use bytemuck::{Pod, Zeroable};

/// [`GpuWaterVolume`] in WGSL (`//!use water_volume`): `struct WaterVolume`,
/// field for field. Every water shader that reads the volumes' rows (the
/// surface, caustics, maps of its changes, spray, underwater fog
/// and shafts, transmission) takes the row from here and declares only its
/// own binding of it; so do the snippets that read a row
/// ([`crate::pipeline::WATER_SHORE_SNIPPET`]) through
/// the shaders that compose them.
pub const WATER_VOLUME_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use water_volume", "../shaders/water_volume.wgsl");

/// The crust on a fluid that gives light by itself
/// ([`helio_water_api::SurfaceLook::crust`]). Needs `helio_prelude`.
pub const WATER_CRUST_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use water_crust", "../shaders/water_crust.wgsl");

/// Which volume's row an effect takes at a place: the picks the caustics,
/// transmission, shafts and spray shaders share. A shader that includes it
/// binds the rows as `volumes`.
pub const WATER_PICK_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use water_pick", "../shaders/water_volume_pick.wgsl");

/// The light that waves focus on the ground under them, read from its field:
/// the surface and the transmission shaders share it.
pub const WATER_CAUSTIC_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use water_caustic", "../shaders/water_caustic.wgsl");

/// GPU water volume descriptor (256 bytes, 16-byte aligned).
///
/// Defines a water volume's bounds, wave parameters, visual properties,
/// and rendering settings. Stored in GPU storage buffers for efficient
/// access by water rendering shaders.
///
/// # Memory Layout
/// - Total size: 256 bytes (16 × vec4<f32>)
/// - Alignment: 16 bytes
///
/// # Field layout (slot → name → WGSL vec4 index)
/// 0  bounds_min              → vec4 containing (x,y,z,_)
/// 1  bounds_max              → vec4 containing (x,y,z,_)
/// 2  wave_params             → (amplitude, frequency, speed, steepness)
/// 3  wave_direction          → (dx, dz, _, _)
/// 4  water_color             → (r, g, b, Jacobian foam bias)
/// 5  extinction              → (r, g, b, Jacobian foam scale) [rgb absorption is Beer-Lambert]
/// 6  reflection_refraction   → (refl_strength, refr_strength, fresnel_power, foam brightness)
/// 7  caustics_params         → (enabled, intensity, scale, speed)
/// 8  fog_params              → (density, god_rays, mesh surface reach in metres, seconds ago it is drawn)
/// 9  sim_params              → (ior, caustic_intensity, fresnel_min, density)
/// 10 shadow_params           → (rim, how much of its own light a crust keeps, ao, shallow white-water depth)
/// 11 sun_direction           → (dx, dy, dz, found)  [toward the sun]
/// 12 ssr_params              → (enable, max_steps, step_size, thickness)
/// 13 glow_source             → (r, g, b light it gives by itself a metre, source row + 1)
/// 14 wind_params             → (dir_x, dir_z, strength, own_wind)
/// 15 shape                   → (unused, unused, bounded, source row + 1 of a mesh surface)  [bounded 1: a lake or pool, clipped to its XZ box]
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuWaterVolume {
    /// Minimum bounds (xyz) + padding
    pub bounds_min: [f32; 4],

    /// Maximum bounds (xyz) + surface height in w component
    pub bounds_max: [f32; 4],

    /// Wave parameters: (amplitude, frequency, speed, steepness)
    pub wave_params: [f32; 4],

    /// Wave direction (dx, dz) + padding
    pub wave_direction: [f32; 4],

    /// Water base color (rgb) + Jacobian foam bias (w; Ultra-Water default 0.05).
    pub water_color: [f32; 4],

    /// Color absorption per meter (rgb) + Jacobian foam scale (w; Ultra-Water default 1.3).
    /// `w` is independent of Beer-Lambert absorption and does not scale shoreline foam.
    pub extinction: [f32; 4],

    /// Reflection strength, refraction strength, fresnel power, foam brightness.
    /// A zero `w` retains compatibility with older rows and selects brightness 0.85.
    pub reflection_refraction: [f32; 4],

    /// Caustics: enabled (0/1), intensity, scale, speed
    pub caustics_params: [f32; 4],

    /// Fog density, god rays intensity; of a mesh surface its reach in metres
    /// and how many seconds ago it is drawn
    pub fog_params: [f32; 4],

    /// Heightfield simulation surface params: (ior, caustic_intensity, fresnel_min, density)
    pub sim_params: [f32; 4],

    /// Shadow parameters: (rim_light, how much of its own light a
    /// crust keeps, ambient_occlusion, shallow
    /// white-water depth in metres on a mesh surface; 0 = none)
    pub shadow_params: [f32; 4],

    /// Direction toward the sun (dx, dy, dz) and 1 in `w` when the scene
    /// has one. Water's row join writes the lights' primary sun here (the
    /// first of `helio_light_api::DIRECTIONAL_LIGHTS`); hosts that write
    /// rows themselves author it.
    pub sun_direction: [f32; 4],

    /// SSR parameters: (enable 0/1, max_steps, step_size, thickness)
    pub ssr_params: [f32; 4],
    /// The light the water gives by itself in every metre of it (rgb: lava, a
    /// glowing slime), and in `w` the source row + 1, which the row join writes
    /// (`crate::places`).
    pub glow_source: [f32; 4],
    /// Wind parameters: (dir_x, dir_z, strength, own_wind). `own_wind` is 1
    /// when the volume opts out of the level's global wind, which the
    /// environment join otherwise writes over the first three.
    pub wind_params: [f32; 4],
    /// `z`: 1 bounded, a lake or pool that ends at its box. `w`: the source row
    /// + 1 of a volume whose surface is a mesh.
    pub shape: [f32; 4],
}

impl GpuWaterVolume {
    /// The source row this one was placed from (`glow_source.w` less 1).
    /// `u32::MAX` for a row its host wrote itself.
    pub(crate) fn source_row(&self) -> u32 {
        (self.glow_source[3] as u32).wrapping_sub(1)
    }

    /// Ocean preset with heightfield sim defaults.
    pub fn default_ocean() -> Self {
        Self {
            bounds_min: [-100.0, -10.0, -100.0, 0.0],
            bounds_max: [100.0, 50.0, 100.0, 0.0],
            wave_params: [0.5, 0.3, 1.5, 0.5],
            wave_direction: [1.0, 0.0, 0.0, 0.0],
            water_color: [0.0, 0.2, 0.4, 0.05],
            extinction: [0.1, 0.05, 0.02, 1.3],
            reflection_refraction: [0.8, 0.2, 5.0, 0.85],
            caustics_params: [1.0, 1.5, 5.0, 0.5],
            fog_params: [0.03, 1.0, 0.0, 0.0],
            // ior=1.333, caustic_intensity=1.5, fresnel_min=0.02 (water's F0), density=0.03
            sim_params: [1.333, 1.5, 0.02, 0.03],
            // rim=1.0, ao=1.0
            shadow_params: [1.0, 0.0, 1.0, 0.0],
            // normalized sun direction
            sun_direction: [0.408_248_3, 0.816_496_6, 0.408_248_3, 0.0],
            // SSR: enabled, 32 steps, 0.05 world-space step size, 0.02 thickness
            ssr_params: [1.0, 32.0, 0.05, 0.02],
            glow_source: [0.0; 4],
            wind_params: [0.0; 4],
            shape: [0.0; 4],
        }
    }

    /// Lake/pool preset with heightfield sim defaults.
    pub fn default_lake() -> Self {
        Self {
            bounds_min: [-50.0, -5.0, -50.0, 0.0],
            bounds_max: [50.0, 20.0, 50.0, 0.0],
            wave_params: [0.2, 0.5, 0.8, 0.3],
            wave_direction: [1.0, 0.0, 0.0, 0.0],
            water_color: [0.1, 0.3, 0.2, 0.05],
            extinction: [0.2, 0.1, 0.08, 1.3],
            reflection_refraction: [0.6, 0.3, 4.0, 0.85],
            caustics_params: [1.0, 1.2, 4.0, 0.4],
            fog_params: [0.05, 0.5, 0.0, 0.0],
            sim_params: [1.333, 1.2, 0.1, 0.05],
            shadow_params: [1.0, 0.0, 1.0, 0.0],
            sun_direction: [0.408_248_3, 0.816_496_6, 0.408_248_3, 0.0],
            // SSR: enabled, 32 steps, 0.05 world-space step size, 0.02 thickness
            ssr_params: [1.0, 32.0, 0.05, 0.02],
            glow_source: [0.0; 4],
            wind_params: [0.0; 4],
            shape: [0.0; 4],
        }
    }
}

// Compile-time size verification
const _: () = assert!(
    std::mem::size_of::<GpuWaterVolume>() == 256,
    "GpuWaterVolume must be exactly 256 bytes"
);

const _: () = assert!(
    std::mem::align_of::<GpuWaterVolume>() <= 16,
    "GpuWaterVolume alignment must be 16 bytes or less for GPU compatibility"
);
