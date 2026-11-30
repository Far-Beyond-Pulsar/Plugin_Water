//! Water's host settings, described once (as `helio_settings` describes the
//! renderer's): engines build their settings UI from [`WATER`] and hand the
//! values to the feature as [`WaterSettings`] (a renderer config's
//! `features`).

use helio_feature_api::BuildEnv;
use helio_settings::{choice, number, pick, toggle, Choice, Group, Resolved};

use crate::{WaterSpraySettings, MAX_WATER_SPRAY_EMITTERS};

const SPRAY_DENSITIES: &[Choice] = &[
    choice("low", "Low"),
    choice("medium", "Medium"),
    choice("high", "High"),
    choice("ultra", "Ultra"),
];

/// The water's quality. A host lists it with its other settings groups.
pub static WATER: Group = Group {
    key: "water",
    title: "Water",
    description: "Water surfaces' quality and shoreline spray",
    settings: &[
        number(
            "reflection_scale",
            "Reflection Resolution",
            "Water",
            (0.25, 1.0, 0.05),
            0.5,
            "The planar reflection's resolution, a fraction of the frame's internal resolution: \
             its capture renders the scene again at that size while water is in view",
        ),
        toggle(
            "spray",
            "Spray",
            "Spray",
            true,
            "Breaker spray along shorelines and the droplets of splashes",
        ),
        pick(
            "spray_density",
            "Spray Density",
            "Spray",
            SPRAY_DENSITIES,
            "ultra",
            "How many surf-zone emitters throw breaker spray: Low 25,000, Medium 50,000, High \
             100,000, Ultra 150,000. The device's buffer limits may lower it",
        ),
        number(
            "spray_distance",
            "Spray Distance (m)",
            "Spray",
            (10.0, 2000.0, 10.0),
            350.0,
            "Metres from the camera that shorelines throw spray",
        ),
        number(
            "spray_amount",
            "Spray Opacity",
            "Spray",
            (0.0, 4.0, 0.05),
            1.0,
            "How opaque the spray and splash droplets are, times their own",
        ),
        number(
            "spray_size",
            "Spray Size",
            "Spray",
            (0.05, 8.0, 0.05),
            1.0,
            "How large the spray's particles are, times their own",
        ),
    ],
};

/// Water's settings in a graph build ([`WATER`] describes them).
#[derive(Clone, Debug, PartialEq)]
pub struct WaterSettings {
    /// The reflection capture's size per axis, as a fraction of the frame's
    /// internal size.
    pub reflection_scale: f32,
    /// Shoreline breaker spray and splash droplets.
    pub spray: WaterSpraySettings,
}

impl Default for WaterSettings {
    fn default() -> Self {
        Self {
            reflection_scale: 0.5,
            spray: WaterSpraySettings::default(),
        }
    }
}

impl WaterSettings {
    /// The settings `settings` (of [`WATER`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &WATER));
        Self {
            reflection_scale: (settings.number("reflection_scale") as f32).clamp(0.25, 1.0),
            spray: WaterSpraySettings {
                enabled: settings.bool("spray"),
                emitter_count: match settings.text("spray_density") {
                    "low" => 25_000,
                    "medium" => 50_000,
                    "high" => 100_000,
                    _ => MAX_WATER_SPRAY_EMITTERS,
                },
                max_distance: settings.number("spray_distance") as f32,
                amount: settings.number("spray_amount") as f32,
                size: settings.number("spray_size") as f32,
            },
        }
    }
}

/// Water's settings in the graph being built.
pub fn water_settings(env: &BuildEnv<'_>) -> WaterSettings {
    env.setting::<WaterSettings>().cloned().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_defaults_are_the_default_settings() {
        assert_eq!(
            WaterSettings::from_settings(&WATER.defaults()),
            WaterSettings::default()
        );
    }

    /// Changing any one setting changes what the host builds.
    #[test]
    fn every_setting_reaches_the_configuration() {
        use helio_settings::{Kind, Value};
        for setting in WATER.settings {
            let other = match (setting.kind, &setting.default) {
                (Kind::Toggle, Value::Bool(on)) => Value::Bool(!on),
                (Kind::Number { min, max, .. }, Value::Number(n)) => {
                    Value::Number(if *n == max { min } else { max })
                }
                (Kind::Choice(options), Value::Text(default)) => Value::Text(
                    options
                        .iter()
                        .find(|option| option.value != default)
                        .expect("another choice")
                        .value
                        .into(),
                ),
                _ => panic!("`{}`: a kind this test does not vary", setting.key),
            };
            let changed = WATER.resolve(|key| (key == setting.key).then(|| other.clone()));
            assert_ne!(
                WaterSettings::from_settings(&changed),
                WaterSettings::default(),
                "`{}` reaches nothing",
                setting.key
            );
        }
    }
}
