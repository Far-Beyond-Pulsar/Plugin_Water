//! Rivers: a `.watersurface` mesh laid along a spline, and the water volume
//! that draws it.
//!
//! The surface is three vertices across at each sample of the curve: the two
//! banks, where the water is 0 deep, and the middle, where it is as deep as
//! the river. It is level across and follows the curve's height along it.

use glam::{DVec3, Vec3};
use helio_water_api::WaterSurfaceMesh;
use pulsar_scenedb::{Entity, World};
use pulsar_world_registry::pulsar_scene_model::hierarchy_transform::{
    world_matrix_of, world_transform_of,
};
use splines_api::{Curve, SplineCurve};
use ui_level_editor::commands::{ComponentData, SceneCommand, execute_command};
use ui_level_editor::state::LevelEditorState;
use water_component::{WATER_VOLUME_CLASS_NAME, WaterVolumeComponent};

/// Where the surface files of a project's rivers are.
const FOLDER: &str = "water/rivers";
/// The most samples along one river.
const MOST_SAMPLES: usize = 512;

/// The width and depth of a river, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub width: f32,
    pub depth: f32,
}

impl Default for Shape {
    fn default() -> Self {
        Self {
            width: 8.0,
            depth: 1.5,
        }
    }
}

/// The curve of the spline on `object`, as world positions along it. `None`
/// without a spline, or with one too short to lay water on.
pub fn samples(world: &World, object: Entity) -> Option<Vec<DVec3>> {
    let splines = SplineCurve::resolve()?;
    let spline = splines.on(world, object)?;
    let curve = Curve {
        points: splines.points.get(world, spline)?,
        algorithm: *splines.algorithm.get(world, spline)?,
        closed: *splines.closed.get(world, spline)?,
        tension: *splines.tension.get(world, spline)?,
    };
    let each = (*splines.resolution.get(world, spline)?).clamp(4, 32) as usize;
    let count = (curve.segment_count() * each).min(MOST_SAMPLES);
    if count == 0 {
        return None;
    }
    let into_world = world_matrix_of(world, object)?;
    let samples = (0..=count)
        .map(|i| {
            let local = Vec3::from_array(curve.evaluate(i as f32 / count as f32));
            into_world.transform_point3(local.as_dvec3())
        })
        .collect::<Vec<_>>();
    Some(apart(samples))
}

/// `samples` without those that stand on the one before them.
fn apart(mut samples: Vec<DVec3>) -> Vec<DVec3> {
    samples.dedup_by(|b, a| a.distance_squared(*b) < 1.0e-6);
    samples
}

/// The level direction across the river at sample `i`, one metre long, to the
/// right of the way the curve goes.
pub fn across(samples: &[DVec3], i: usize) -> DVec3 {
    let along = samples[(i + 1).min(samples.len() - 1)] - samples[i.saturating_sub(1)];
    DVec3::new(along.x, 0.0, along.z)
        .try_normalize()
        .map_or(DVec3::X, |along| along.cross(DVec3::Y))
}

/// The surface of the river along `samples`, in the space of an owner at
/// `origin`.
pub fn mesh(samples: &[DVec3], origin: DVec3, shape: Shape) -> WaterSurfaceMesh {
    let half = f64::from(shape.width) * 0.5;
    let mut mesh = WaterSurfaceMesh::default();
    for (i, &at) in samples.iter().enumerate() {
        let side = across(samples, i) * half;
        for (place, depth) in [(at - side, 0.0), (at, shape.depth), (at + side, 0.0)] {
            let [x, y, z] = (place - origin).as_vec3().to_array();
            mesh.vertices.push([x, y, z, depth]);
        }
    }
    for i in 0..samples.len().saturating_sub(1) {
        let first = i as u32 * 3;
        for strip in [0, 1] {
            let (a, b) = (first + strip, first + strip + 1);
            let (c, d) = (a + 3, b + 3);
            mesh.indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    mesh
}

/// The shape of the river a volume draws, read back from its loaded surface.
pub fn shape_of(volume: &WaterVolumeComponent) -> Option<Shape> {
    let [left, middle, right] = volume.surface_vertices.get(..3)? else {
        return None;
    };
    let across = [0, 2].map(|axis| right.place[axis] - left.place[axis]);
    Some(Shape {
        width: across[0].hypot(across[1]),
        depth: middle.depth,
    })
}

/// The size of a box about the owner that holds the whole surface.
fn extent(mesh: &WaterSurfaceMesh) -> [f32; 3] {
    let mut size = [1.0f32; 3];
    for vertex in &mesh.vertices {
        for axis in 0..3 {
            size[axis] = size[axis].max(vertex[axis].abs() * 2.0);
        }
    }
    size
}

/// The file a river of these bytes is written to. It is named after them, so a
/// rebuild never writes over the file that an earlier undo step names.
fn file_for(object_id: &str, bytes: &[u8]) -> String {
    let name: String = object_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    // FNV-1a: the same on every build of the editor.
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{FOLDER}/{name}_{hash:016x}.watersurface")
}

/// The object's water volume: its index in the object's component list and a
/// copy of its value.
pub fn volume_of(world: &World, object: Entity) -> Option<(usize, WaterVolumeComponent)> {
    use pulsar_world_registry::pulsar_scene_model::attachments;
    attachments::instances(world, object)
        .into_iter()
        .enumerate()
        .find_map(|(index, instance)| {
            Some((index, world.get::<WaterVolumeComponent>(instance)?.clone()))
        })
}

/// Writes the river of the spline on `object_id` and gives the object the
/// water volume that draws it, as one undo step.
pub fn build(state: &mut LevelEditorState, object_id: &str, shape: Shape) -> Result<(), String> {
    use engine_backend::scene::SceneWorldExt;
    let root = engine_state::get_project_path().ok_or("no project is open")?;
    let (samples, origin, volume) = {
        let world = state.scene.world();
        let object = world.entity_for(object_id).ok_or("the object is gone")?;
        let samples = samples(&world, object)
            .filter(|samples| samples.len() > 1)
            .ok_or("the spline needs at least two points")?;
        let pose = world_transform_of(&world, object).ok_or("the object has no Transform")?;
        (
            samples,
            DVec3::from_array(pose.position),
            volume_of(&world, object),
        )
    };
    let mesh = mesh(&samples, origin, shape);
    let (index, mut component) = match volume {
        Some((index, component)) => (Some(index), component),
        None => (None, WaterVolumeComponent::default()),
    };
    let bytes = mesh.encode();
    let file = file_for(object_id, &bytes);
    let path = std::path::Path::new(&root).join(&file);
    let folder = path.parent().ok_or("the file has no folder")?;
    engine_fs::virtual_fs::create_dir_all(folder).map_err(|e| e.to_string())?;
    engine_fs::virtual_fs::write_file_atomically(&path, &bytes)
        .map_err(|e| e.to_string())?;
    component.bounded = true;
    component.size = extent(&mesh);
    // Through the property, so the class loads the file it names.
    pulsar_world_registry::values::set_value_property(
        WATER_VOLUME_CLASS_NAME,
        &mut component,
        "surface_file",
        Box::new(file),
    )
    .map_err(|_| "the water volume has no surface_file property")?;
    execute_command(
        state,
        match index {
            Some(component_index) => SceneCommand::SetComponentData {
                id: object_id.to_string(),
                component_index,
                data: ComponentData::Value(Box::new(component)),
            },
            None => SceneCommand::AddComponent {
                id: object_id.to_string(),
                class_name: WATER_VOLUME_CLASS_NAME.to_string(),
                value: Some(Box::new(component)),
            },
        },
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_river_has_banks_the_width_apart_and_its_depth_in_the_middle() {
        let line = [
            DVec3::new(10.0, 2.0, 0.0),
            DVec3::new(20.0, 1.0, 0.0),
            DVec3::new(30.0, 0.0, 0.0),
        ];
        let mesh = mesh(
            &line,
            DVec3::new(10.0, 0.0, 0.0),
            Shape {
                width: 4.0,
                depth: 2.0,
            },
        );
        assert_eq!(mesh.vertices.len(), 9);
        assert_eq!(mesh.indices.len(), 2 * 4 * 3);
        let [left, middle, right] = [mesh.vertices[0], mesh.vertices[1], mesh.vertices[2]];
        assert_eq!(middle, [0.0, 2.0, 0.0, 2.0]);
        assert_eq!((left[3], right[3]), (0.0, 0.0));
        assert!(((right[2] - left[2]).abs() - 4.0).abs() < 1.0e-5);
        // The file reads back as written.
        assert_eq!(WaterSurfaceMesh::decode(&mesh.encode()).unwrap(), mesh);
    }

    #[test]
    fn a_rebuild_never_writes_over_another_river() {
        let first = file_for("object_3", b"one");
        assert!(first.starts_with("water/rivers/object_3_"));
        assert_eq!(file_for("object_3", b"one"), first);
        assert_ne!(file_for("object_3", b"two"), first);
    }

    #[test]
    fn repeated_points_are_passed_over() {
        let points = vec![DVec3::ZERO, DVec3::ZERO, DVec3::X];
        assert_eq!(apart(points), [DVec3::ZERO, DVec3::X]);
    }
}
