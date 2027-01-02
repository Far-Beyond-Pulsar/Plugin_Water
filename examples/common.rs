//! What the water plugin's examples add to the shared example scene:
//! the atmosphere, water volumes, moving objects, and the preset with its features.
#![allow(dead_code)]

pub use example_scene::*;

use glam::Mat4;
use helio::Renderer;
use helio_mesh_host::StaticObjectComponent;
use helio_pass_sky::host_rows::AtmosphereComponent;
use pulsar_scenedb::{Entity, World};
use std::sync::Arc;

/// [`example_scene::new_scene_db`] with this plugin's columns.
pub fn new_scene_db_with_gpu_mirror(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
) -> pulsar_scenedb::SceneDb {
    new_scene_db_with_gpu_mirror_and(device, queue, |_| {})
}

/// [`new_scene_db_with_gpu_mirror`] plus extra column registrations made
/// before the mirror is attached (registration needs the store mutably).
pub fn new_scene_db_with_gpu_mirror_and(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    register_extra: impl FnOnce(&mut pulsar_scenedb::gpu::SceneGpuStore),
) -> pulsar_scenedb::SceneDb {
    new_scene_db(device, queue, |gpu_store| {
        helio_pass_sky::host_rows::AtmosphereComponent::register_gpu_columns_growable(
            gpu_store, 4, device,
        );
        register_extra(gpu_store);
    })
}

pub use helio_capture::SurfaceCapture;

/// Insert the scene's atmosphere: Earth's air, its Rayleigh scattering
/// tinted towards `tint` (each channel scaled by `tint` over its largest
/// channel). The sky is scene content too: the renderer only receives the
/// keyed SceneDB buffer, and the scene's first directional light is its sun;
/// without one the sky is black.
pub fn spawn_sky(world: &mut World, tint: [f32; 3]) -> Entity {
    let mut sky = AtmosphereComponent::from(helio_pass_sky::AtmosphereRow::earth());
    let peak = tint[0].max(tint[1]).max(tint[2]).max(f32::EPSILON);
    for (scattering, channel) in sky.rayleigh_scattering.iter_mut().zip(tint) {
        *scattering *= channel / peak;
    }
    let entity = world.spawn();
    world.insert(entity, sky);
    entity
}

/// CPU-friendly description of a water volume's static appearance, packed
/// into the raw `[f32; 4]` slots `helio_pass_water_sim::host_rows::WaterVolumeComponent`
/// stores GPU-side. Field-to-slot mapping mirrors the `WaterVolume` struct
/// documented in that pass's WGSL shaders (`surface.wgsl`, `caustics.wgsl`,
/// `underwater_fog.wgsl`) -- this is the removed
/// `helio::WaterVolumeDescriptor`/`.to_gpu()` pair reconstructed from the
/// shader-documented layout, since neither survived the SceneDB migration.
#[derive(Clone, Copy, Debug)]
pub struct WaterVolumeDescriptor {
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub surface_height: f32,
    /// Only inside its box: a pool or a lake, not a sea.
    pub bounded: bool,
    pub wave_amplitude: f32,
    pub wave_frequency: f32,
    pub wave_speed: f32,
    pub wave_direction: [f32; 2],
    pub wave_steepness: f32,
    pub water_color: [f32; 3],
    pub extinction: [f32; 3],
    pub foam_threshold: f32,
    pub foam_amount: f32,
    pub reflection_strength: f32,
    pub refraction_strength: f32,
    pub fresnel_power: f32,
    pub caustics_enabled: bool,
    pub caustics_intensity: f32,
    pub caustics_scale: f32,
    pub caustics_speed: f32,
    pub fog_density: f32,
    pub god_rays_intensity: f32,
    pub ssr_enabled: bool,
    pub ssr_steps: u32,
    pub ssr_step_size: f32,
    pub ssr_thickness: f32,
    /// Index of refraction; 1.333 for water.
    pub ior: f32,
    /// Base (minimum) Fresnel reflectance at normal incidence; water's real
    /// F0 is ~0.02. `surface.wgsl`'s `sim_params.z`.
    pub fresnel_min: f32,
    /// `surface.wgsl`'s `sim_params.w` -- declared there as "density" but not
    /// yet read by any shader in this pass; carried through for forward
    /// compatibility.
    pub density: f32,
    /// Sun direction used by the underwater fog/caustics shading (points
    /// *from* the sun, same convention as every other light direction in
    /// this file). `shader`'s `sun_direction.xyz`.
    pub sun_direction: [f32; 3],
    /// `surface.wgsl`'s `shadow_params.x` ("rim"); not yet read by any
    /// shader in this pass, carried through for forward compatibility.
    pub shadow_rim: f32,
    /// `shadow_params.z`; not yet read by any shader in this pass.
    pub shadow_ao: f32,
}

impl Default for WaterVolumeDescriptor {
    fn default() -> Self {
        Self {
            bounds_min: [-1.0, -1.0, -1.0],
            bounds_max: [1.0, 1.0, 1.0],
            surface_height: 0.0,
            bounded: false,
            wave_amplitude: 0.1,
            wave_frequency: 1.0,
            wave_speed: 1.0,
            wave_direction: [1.0, 0.0],
            wave_steepness: 0.3,
            water_color: [0.02, 0.08, 0.12],
            extinction: [0.15, 0.08, 0.04],
            foam_threshold: 0.5,
            foam_amount: 0.5,
            reflection_strength: 0.6,
            refraction_strength: 1.0,
            fresnel_power: 5.0,
            caustics_enabled: false,
            caustics_intensity: 1.0,
            caustics_scale: 4.0,
            caustics_speed: 0.5,
            fog_density: 0.0,
            god_rays_intensity: 0.0,
            ssr_enabled: false,
            ssr_steps: 32,
            ssr_step_size: 0.05,
            ssr_thickness: 0.02,
            ior: 1.333,
            fresnel_min: 0.02,
            density: 0.0,
            sun_direction: [0.0, -1.0, 0.0],
            shadow_rim: 0.0,
            shadow_ao: 0.0,
        }
    }
}

impl WaterVolumeDescriptor {
    pub fn to_component(&self) -> helio_pass_water_sim::host_rows::WaterVolumeComponent {
        helio_pass_water_sim::host_rows::WaterVolumeComponent {
            bounds_min: [
                self.bounds_min[0],
                self.bounds_min[1],
                self.bounds_min[2],
                0.0,
            ],
            bounds_max: [
                self.bounds_max[0],
                self.bounds_max[1],
                self.bounds_max[2],
                self.surface_height,
            ],
            wave_params: [
                self.wave_amplitude,
                self.wave_frequency,
                self.wave_speed,
                self.wave_steepness,
            ],
            wave_direction: [self.wave_direction[0], self.wave_direction[1], 0.0, 0.0],
            water_color: [
                self.water_color[0],
                self.water_color[1],
                self.water_color[2],
                self.foam_threshold,
            ],
            extinction: [
                self.extinction[0],
                self.extinction[1],
                self.extinction[2],
                self.foam_amount,
            ],
            reflection_refraction: [
                self.reflection_strength,
                self.refraction_strength,
                self.fresnel_power,
                0.0,
            ],
            caustics_params: [
                if self.caustics_enabled { 1.0 } else { 0.0 },
                self.caustics_intensity,
                self.caustics_scale,
                self.caustics_speed,
            ],
            fog_params: [self.fog_density, self.god_rays_intensity, 0.0, 0.0],
            sim_params: [
                self.ior,
                self.caustics_intensity,
                self.fresnel_min,
                self.density,
            ],
            shadow_params: [self.shadow_rim, 0.0, self.shadow_ao, 0.0],
            sun_direction: [
                self.sun_direction[0],
                self.sun_direction[1],
                self.sun_direction[2],
                0.0,
            ],
            ssr_params: [
                if self.ssr_enabled { 1.0 } else { 0.0 },
                self.ssr_steps as f32,
                self.ssr_step_size,
                self.ssr_thickness,
            ],
            glow_source: [0.0; 4],
            wind_params: [0.0; 4],
            shape: [0.0, 0.0, if self.bounded { 1.0 } else { 0.0 }, 0.0],
        }
    }
}

/// Spawn a water volume row from its CPU-side descriptor.
pub fn spawn_water_volume(world: &mut World, descriptor: WaterVolumeDescriptor) -> Entity {
    let entity = world.spawn();
    world.insert(entity, descriptor.to_component());
    entity
}

/// Spawn the atmosphere shared by the indoor-cathedral demo family: a dim,
/// blue-tinted air. (Its
/// cloud layer went with the procedural sky pass; clouds will return as
/// part of the atmosphere.)
pub fn spawn_indoor_cathedral_sky(world: &mut World) -> Entity {
    spawn_sky(world, [0.05, 0.05, 0.1])
}

pub fn spawn_object_with_movability(
    world: &mut World,
    mesh: Entity,
    material: Entity,
    transform: Mat4,
    radius: f32,
    movability: Option<helio::Movability>,
) -> SceneResult<Entity> {
    let entity = spawn_object(world, mesh, material, transform, radius)?;
    if let Some(movability) = movability {
        set_object_movability(world, entity, movability)?;
    }
    Ok(entity)
}

/// Keep the CPU mobility promise and the GPU shadow partition flag in sync.
pub fn set_object_movability(
    world: &mut World,
    entity: Entity,
    movability: helio::Movability,
) -> SceneResult<()> {
    {
        let Some(mut object) = world.get_mut::<StaticObjectComponent>(entity) else {
            return Err("object entity has no StaticObjectComponent");
        };
        let flag = helio_mesh_api::INSTANCE_FLAG_MOVABLE;
        if movability.can_move() {
            object.flags |= flag;
        } else {
            object.flags &= !flag;
        }
    }
    world.insert(entity, movability);
    Ok(())
}

/// Move a previously spawned object by updating its authoritative SceneDB row.
pub fn update_object_transform(
    world: &mut World,
    _renderer: &mut Renderer,
    entity: Entity,
    transform: Mat4,
) -> SceneResult<()> {
    let Some(mut object) = world.get_mut::<StaticObjectComponent>(entity) else {
        return Err("object entity has no StaticObjectComponent");
    };
    let bounds = [
        transform.w_axis.x,
        transform.w_axis.y,
        transform.w_axis.z,
        object.bounds[3],
    ];
    *object = object.with_transform(transform, bounds);
    Ok(())
}

// ── The water plugin ─────────────────────────────────────────────────────

/// The plugin's features (Helio's presets do not list them: water is a
/// Pulsar plugin's).
pub fn features() -> helio_feature_api::FeatureSet {
    helio_feature_api::FeatureSet::new()
        .with(helio_pass_water_sim::WaterFeature)
        // The lighting plugins' (Helio's presets list neither).
        .with(helio_pass_sky::SkyFeature)
        .with(helio_pass_gi::GiFeature)
}

/// The deferred preset with the plugin's features.
pub fn preset() -> helio_presets::PresetGraph {
    helio_mesh_host::presets::with(helio_presets::Preset::Deferred, &features())
}
