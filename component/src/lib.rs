//! Water (`pulsar.water`): the component crate of the plugin that owns
//! simulated water.
//!
//! - The component ([`component`]): [`WaterVolumeComponent`], a water body
//!   centred on its owner.
//! - Its row ([`WaterVolumeSourceRow`]): the water volume row SceneDB
//!   derives from the authored value; the plugin's row join places it at
//!   the owner, writes the lights' directional light as its sun and the
//!   level's wind over it, and bounds the bodies physics marks as pushing
//!   water (`helio_pass_water_sim::scene_rows`).
//! - Where its water is, for what floats or swims in it ([`waters`]).
//! - The surfaces other plugins simulate, each drawn as such a body
//!   ([`live`]).
//! - What the engine runs for them, each through a generic registration
//!   (the engine names no water type): the plugin's Helio feature
//!   ([`render_features`]: `helio_pass_water_sim::WaterFeature`, the
//!   simulation, the surface, and the caustics published as the frame's
//!   transmission), its scene rows ([`register_columns`], [`derivation`])
//!   and its animated content ([`watch_water`], [`water_live`]: water
//!   simulates on the frame clock, so a realtime viewport keeps drawing
//!   while a volume is enabled).
//!
//! This crate registers nothing itself: the plugin's root crate
//! (`water_plugin`) submits every registration above, in one place.

#[cfg(feature = "gpu")]
mod rows;
#[cfg(feature = "gpu")]
pub use rows::*;

pub mod component;
pub mod waters;
#[cfg(feature = "gpu")]
pub mod live;

pub use component::*;
