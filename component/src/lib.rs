//! Water (`pulsar.water`): the component crate of the plugin that owns
//! simulated water.
//!
//! - The component ([`component`]): [`WaterVolumeComponent`], a water body
//!   centred on its owner.
//! - Its row ([`WaterVolumeSourceRow`]): the water volume row SceneDB
//!   derives from the authored value; the plugin's row join places it at
//!   the owner, writes the lights' directional light as its sun and the
//!   level's wind over it (`helio_pass_water_sim::scene_rows`).
//! - Where its water is, for what floats or swims in it ([`waters`]), and how
//!   deep ([`depths`]).
//! - The waves on it as they are now, for what floats ([`swell`]), the time they go by
//!   ([`clock`]) and how the players of a game get the server's ([`online`]).
//! - The surfaces other plugins simulate, each drawn as such a body
//!   ([`live`]), and what they did to a body's own water
//!   ([`waters::publish_changes`]).
//! - What the engine runs for them, each through a generic registration
//!   (the engine names no water type): the plugin's Helio feature
//!   ([`render_features`]: `helio_pass_water_sim::WaterFeature`, the
//!   surface and the caustics published as the frame's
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

pub mod clock;
pub mod component;
pub mod depths;
#[cfg(feature = "gpu")]
mod findings;
#[cfg(feature = "gpu")]
pub mod live;
pub mod online;
mod script;
pub mod sea;
pub mod swell;
pub mod waters;

pub use component::*;
