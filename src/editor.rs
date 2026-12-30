//! What the water plugin registers for the editor (the `editor` feature):
//! the environment mixer's water volume and the Water tool mode.

use ui_level_editor::extend::{CreateEntry, EnvironmentListing, ToolModeRegistration};
use water_editor::{labels, level_editor, mode::WaterMode};

/// Everything the water plugin registers for the editor.
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Level editor ────────────────────────────────────────────────────────

    // Rivers along splines and the handles of a water volume's box.
    p.add(ToolModeRegistration {
        origin: p.origin(),
        id: "water.edit",
        order: 50,
        make: || Box::new(WaterMode),
    });

    // The environment mixer's "Water Volume": an object holding a default
    // volume.
    p.add(CreateEntry {
        origin: p.origin(),
        id: level_editor::WATER_VOLUME_ENTRY,
        menu_label: None,
        environment_label: Some(labels::water_volume),
        quick_add: None,
        offered: None,
        order: 450,
        create: level_editor::create_water_volume,
    });

    // The mixer lists the level's water volumes and adds one through the
    // entry above.
    p.add(EnvironmentListing {
        origin: p.origin(),
        class_name: water_component::WATER_VOLUME_CLASS_NAME,
        label: labels::water_volume,
        order: 50,
        create_entry: Some(level_editor::WATER_VOLUME_ENTRY),
    });
}
