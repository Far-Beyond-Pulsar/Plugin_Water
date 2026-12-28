//! Water's scene rows (a row join, see `helio_scene_join::RowJoin`):
//!
//! - Water volumes, packed into [`MAX_WATER_VOLUMES`] rows: bounds from the
//!   owner-oriented box, the surface height following the owner's Y, the
//!   sun the lights' primary sun (the first of `helio_light_api::
//!   DIRECTIONAL_LIGHTS`, which this join names; `w` 0 without one), the
//!   level's global wind (the foliage api's wind rows) unless the volume opts
//!   out (`wind_params.w`).
use helio_scene_join::{placement::*, BufferKey, Placement, RowJoin, RowJoinKeys, RowTable};

use helio_foliage_api::{GLOBAL_WIND_MARK_WORD, WIND_SOURCE_ROW_BYTES};

/// `WaterVolumeSourceRow`: local size (`w`: surface height above the
/// owner), then the water volume row after its two bound vec4s.
pub const WATER_VOLUME_SOURCE_ROW_BYTES: u64 = size_of::<crate::WaterVolumeRow>() as u64 - 32 + 16;
/// Rows the water passes read: placed water volumes beyond these are not
/// drawn.
pub const MAX_WATER_VOLUMES: u32 = crate::MAX_SIM_VOLUMES;
/// A water row's wind strength per m/s of the global wind's speed
/// (`row_join.wgsl`'s `WATER_WIND_PER_SPEED`): a 2 m/s breeze makes gentle
/// ripples (1), 10 m/s a choppy surface (5).
pub const WATER_WIND_STRENGTH_PER_SPEED: f32 = 0.5;

/// A volume: its surface height and sun (`rows_volumes.wgsl`), with
/// the sun the lights' directional light.
const VOLUMES_PLACEMENT: Placement = Placement::new(
    crate::WATER_VOLUMES.name(),
    include_str!("../shaders/rows_volumes.wgsl"),
)
.from_owner()
.lit();
/// The global wind over the volumes (`rows_wind.wgsl`).
const WIND_PLACEMENT: Placement =
    Placement::new("water_wind", include_str!("../shaders/rows_wind.wgsl"));
pub const WATER_VOLUMES_KEY: BufferKey = crate::WATER_VOLUMES.key();

/// Where water's source rows live.
#[derive(Clone, Copy, Debug)]
pub struct WaterRowSources {
    pub water_volumes: BufferKey,
    /// The level's wind rows (the foliage api's `WIND_SOURCE_ROW_BYTES`).
    pub wind: BufferKey,
}

/// Water's row join. Its sun is the lights' directional light, whatever
/// the host's keys say.
pub fn scene_rows(device: &wgpu::Device, keys: RowJoinKeys, sources: WaterRowSources) -> RowJoin {
    let keys = RowJoinKeys {
        directional_light: Some(helio_light_api::DIRECTIONAL_LIGHTS_ROW.key()),
        ..keys
    };
    RowJoin::new(
        device,
        "WaterRows",
        keys,
        vec![RowTable::new(
            "Water Rows Volumes",
            WATER_VOLUMES_KEY,
            sources.water_volumes,
            WATER_VOLUME_SOURCE_ROW_BYTES,
            (size_of::<crate::WaterVolumeRow>() / 4) as u32,
            OWNER_AABB | GATE_HIDDEN,
        )
        .placed_by(VOLUMES_PLACEMENT)
        .packed(MAX_WATER_VOLUMES)
        .over(
            RowTable::new(
                "Water Rows Global Wind",
                WATER_VOLUMES_KEY,
                sources.wind,
                WIND_SOURCE_ROW_BYTES,
                (size_of::<crate::WaterVolumeRow>() / 4) as u32,
                0,
            )
            .placed_by(WIND_PLACEMENT)
            .gated_on(GLOBAL_WIND_MARK_WORD),
        )],
    )
}
