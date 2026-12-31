//! Water volumes saved by older versions of the class load as the current one.

// The plugin as a game links it: its root, with every registration.
use water_plugin as _;

use pulsar_class::records::migrate_component_records;
use serde_json::json;

#[test]
fn a_level_saved_with_a_sun_direction_loses_it_and_is_marked_current() {
    let mut level = json!({
        "objects": [{ "id": "lake", "props": {} }],
        "components": { "lake": [{
            "class_name": "WaterVolumeComponent",
            "enabled": true,
            "data": { "size": [10.0, 4.0, 10.0], "sun_direction": [0.0, 1.0, 0.0] }
        }] }
    });
    let report = migrate_component_records(&mut level);
    assert_eq!(
        report.upgraded,
        [("lake".to_string(), "WaterVolumeComponent".to_string(), 1)]
    );
    assert_eq!(
        level["components"]["lake"][0]["data"],
        json!({ "size": [10.0, 4.0, 10.0], "__version": 3 })
    );
    assert!(!migrate_component_records(&mut level).changed());
}
