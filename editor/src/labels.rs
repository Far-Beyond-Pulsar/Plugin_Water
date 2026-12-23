//! What the level editor calls this plugin's entries, in the current language (`locales/`).

pub fn water_volume() -> String {
    rust_i18n::t!("Water.Label.WaterVolume").into_owned()
}
