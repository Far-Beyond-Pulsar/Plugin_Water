//! The water volume row as a SceneDB component, for standalone hosts
//! (examples, tests): it carries its contract row's exact fields
//! (`same_layout!`), so SceneDB mirrors it into the buffer the passes read.
//! Engines derive these rows from their own components instead. Behind the
//! `host-rows` feature.

use helio_components::same_layout;
use pulsar_scenedb_derive::SceneStore;

#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "water_volumes")]
pub struct WaterVolumeComponent {
    #[gpu]
    pub bounds_min: [f32; 4],
    #[gpu]
    pub bounds_max: [f32; 4],
    #[gpu]
    pub wave_params: [f32; 4],
    #[gpu]
    pub wave_direction: [f32; 4],
    #[gpu]
    pub water_color: [f32; 4],
    #[gpu]
    pub extinction: [f32; 4],
    #[gpu]
    pub reflection_refraction: [f32; 4],
    #[gpu]
    pub caustics_params: [f32; 4],
    #[gpu]
    pub fog_params: [f32; 4],
    #[gpu]
    pub sim_params: [f32; 4],
    #[gpu]
    pub shadow_params: [f32; 4],
    #[gpu]
    pub sun_direction: [f32; 4],
    #[gpu]
    pub ssr_params: [f32; 4],
    #[gpu]
    pub glow_source: [f32; 4],
    #[gpu]
    pub wind_params: [f32; 4],
    #[gpu]
    pub shape: [f32; 4],
}

same_layout!(WaterVolumeComponent, crate::WaterVolumeRow, crate::WATER_VOLUMES, "water_volumes"; bounds_min, bounds_max, wave_params, wave_direction, water_color, extinction, reflection_refraction, caustics_params, fog_params, sim_params, shadow_params, sun_direction, ssr_params, glow_source, wind_params, shape);

impl From<crate::GpuWaterVolume> for WaterVolumeComponent {
    fn from(value: crate::GpuWaterVolume) -> Self {
        crate::WaterVolumeRow::from(value).into()
    }
}

impl From<WaterVolumeComponent> for crate::GpuWaterVolume {
    fn from(value: WaterVolumeComponent) -> Self {
        crate::WaterVolumeRow::from(value).into()
    }
}
