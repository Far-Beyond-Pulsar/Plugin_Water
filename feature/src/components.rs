//! SceneDB-owned water inputs.

#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct WaterVolumeRow {
    pub bounds_min: [f32; 4],
    pub bounds_max: [f32; 4],
    pub wave_params: [f32; 4],
    pub wave_direction: [f32; 4],
    pub water_color: [f32; 4],
    pub extinction: [f32; 4],
    pub reflection_refraction: [f32; 4],
    pub caustics_params: [f32; 4],
    pub fog_params: [f32; 4],
    pub sim_params: [f32; 4],
    pub shadow_params: [f32; 4],
    pub sun_direction: [f32; 4],
    pub ssr_params: [f32; 4],
    pub glow_source: [f32; 4],
    pub wind_params: [f32; 4],
    pub shape: [f32; 4],
}

// SAFETY: a `#[repr(C)]` bytemuck `Pod` row: no padding bytes, any bit
// pattern valid. Lets an engine's SceneDB component embed it.
unsafe impl pulsar_scenedb::Pod for WaterVolumeRow {}

/// The buffer the renderer reads [`WaterVolumeRow`]s from. Engines produce it
/// (a SceneDB component stored under this key, or a scene derivation).
pub const WATER_VOLUMES: helio_core::BufferContract<WaterVolumeRow> =
    helio_core::BufferContract::new("water_volumes");

impl From<crate::GpuWaterVolume> for WaterVolumeRow {
    fn from(v: crate::GpuWaterVolume) -> Self {
        bytemuck::cast(v)
    }
}
impl From<WaterVolumeRow> for crate::GpuWaterVolume {
    fn from(v: WaterVolumeRow) -> Self {
        bytemuck::cast(v)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layout_matches_gpu_abi() {
        assert_eq!(std::mem::size_of::<WaterVolumeRow>(), 256);
    }
}
#[cfg(test)]
mod lifecycle_tests {}
