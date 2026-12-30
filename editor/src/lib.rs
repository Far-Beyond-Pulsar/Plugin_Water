//! Water (`pulsar.water`): the editor crate -- the level editor's water
//! entries ([`level_editor`]) and the Water tool mode ([`mode`], rivers
//! along splines in [`river`]), over the plugin's component crate. It
//! registers nothing itself: the plugin's root crate (`water_plugin`, with
//! its `editor` feature) submits these through the level editor's extension
//! points. The inspector edits the components through their reflected
//! properties.

// The level editor UI's text (`locales/`).
rust_i18n::i18n!("locales", fallback = "en");

/// Registers this crate's `locales` as the plugin's translations of its
/// static text (the root's `build`).
pub fn register_translations(p: &mut pulsar_plugins::PluginBuilder) {
    pulsar_plugins::translations!(p);
}

/// The names the level editor shows for this plugin's entries.
pub mod labels;
pub mod level_editor;
pub mod mode;
pub mod river;
