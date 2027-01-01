//! The water tools of Level Edit. With a spline selected: a river along it,
//! sized and written by the toolbar; once there is a river or a size is chosen,
//! its banks are previewed with handles. With a water volume selected: handles
//! on the faces of its box and one on its surface.

use engine_backend::scene::pick::Surfaces;
use engine_backend::scene::SceneWorldExt;
use glam::{DQuat, DVec3};
use gpui::MouseButton;
use pulsar_world_registry::pulsar_scene_model::hierarchy_transform::world_transform_of;
use ui_level_editor::extend::handles::{
    self, AxisDrag, BoxShape, Dot, Face, HandleTarget, HandleValue, PropertyDrag, View,
};
use ui_level_editor::tool_modes::{EditorCommand, ToolWidget, ToolWidgetEdit};
use ui_level_editor::{
    LevelEditorState, OverlayDepth, OverlayLine, PointerKind, StatusReadout, ToolMode,
    ToolModeContext, ToolModeId, ToolOverlay, ToolPointerEvent, ToolPointerResult,
};
use water_component::WATER_VOLUME_CLASS_NAME;

use crate::river::{self, Shape};

/// The Water mode's id.
pub const WATER_MODE: ToolModeId = ToolModeId("water.edit");

const BANK_COLOR: [f32; 4] = [0.35, 0.85, 1.0, 0.9];
const BOX_COLOR: [f32; 4] = [0.35, 0.85, 1.0, 0.6];
const HANDLE_COLOR: [f32; 4] = [1.0, 0.72, 0.16, 1.0];
/// The narrowest and shallowest river, and the thinnest box, the tool makes.
const LEAST: f32 = 0.5;
const WIDTH: (f32, f32) = (LEAST, 200.0);
const DEPTH: (f32, f32) = (LEAST, 50.0);

/// What a handle changes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Grip {
    Width,
    Depth,
    Face(Face),
    Surface,
}

#[derive(Clone)]
enum Drag {
    /// A river's width or depth: previewed, written on release.
    River {
        axis: AxisDrag,
        grip: Grip,
        start: Shape,
    },
    /// A property of the water volume, shown as it goes.
    Volume {
        axis: AxisDrag,
        grip: Grip,
        property: PropertyDrag,
        size: [f32; 3],
        surface: f32,
    },
}

/// A shape chosen for an object's river, which holds while its surface file is
/// the one it was chosen over.
#[derive(Clone)]
struct Chosen {
    object_id: String,
    file: String,
    shape: Shape,
}

/// The mode's state.
#[derive(Clone, Default)]
struct WaterTool {
    drag: Option<Drag>,
    chosen: Option<Chosen>,
    /// The object whose river could not be written, and why.
    failure: Option<(String, String)>,
    /// The object whose river, as last written, the ground covers, and the
    /// surface file that river is in.
    covered: Option<(String, String)>,
}

ui_level_editor::plugin_state!(WaterTool);

/// The selected object, as this mode sees it.
struct Picked {
    object_id: String,
    /// The world positions along its spline, if it has one.
    river: Option<Vec<DVec3>>,
    /// Its water volume, if it has one, and where the object is.
    volume: Option<(usize, water_component::WaterVolumeComponent)>,
    position: DVec3,
}

impl Picked {
    fn surface_file(&self) -> &str {
        self.volume
            .as_ref()
            .map_or("", |(_, volume)| volume.surface_file.as_str())
    }

    /// The box of a bounded flat water, which the handles size.
    fn water_box(&self) -> Option<BoxShape> {
        let (_, volume) = self.volume.as_ref()?;
        (volume.bounded && volume.surface_file.is_empty()).then(|| BoxShape {
            center: self.position,
            rotation: DQuat::IDENTITY,
            half: DVec3::from_array(volume.size.map(|side| f64::from(side) * 0.5)),
        })
    }
}

/// The selected object; none while it is locked or hidden.
fn selected(state: &LevelEditorState) -> Option<Picked> {
    let object = state.scene.get_selected_object()?;
    if object.locked || !object.visible {
        return None;
    }
    let world = state.scene.world();
    let entity = world.entity_for(&object.id)?;
    let pose = world_transform_of(&world, entity)?;
    Some(Picked {
        river: river::samples(&world, entity).filter(|samples| samples.len() > 1),
        volume: river::volume_of(&world, entity),
        position: DVec3::from_array(pose.position),
        object_id: object.id,
    })
}

/// The shape of the selection's river: what was just chosen, else what its
/// surface has, else the usual.
fn shape(state: &LevelEditorState, picked: &Picked) -> Shape {
    let chosen = state
        .editor
        .plugins
        .get::<WaterTool>()
        .and_then(|tool| tool.chosen.as_ref())
        .filter(|chosen| {
            chosen.object_id == picked.object_id && chosen.file == picked.surface_file()
        })
        .map(|chosen| chosen.shape);
    chosen
        .or_else(|| river::shape_of(&picked.volume.as_ref()?.1))
        .unwrap_or_default()
}

fn choose(state: &mut LevelEditorState, picked: &Picked, shape: Shape) {
    state.editor.plugins.get_mut::<WaterTool>().chosen = Some(Chosen {
        object_id: picked.object_id.clone(),
        file: picked.surface_file().to_string(),
        shape,
    });
}

/// Writes the selection's river.
fn make(state: &mut LevelEditorState, shape: Shape) {
    let Some(picked) = selected(state) else {
        return;
    };
    let failure = river::build(state, &picked.object_id, shape)
        .inspect_err(|error| tracing::warn!("River: {error}"))
        .err()
        .map(|error| (picked.object_id.clone(), error));
    // Asked once for each write, not on each frame: it casts into the scene.
    let covered = selected(state)
        .filter(|now| failure.is_none() && covered(state, now))
        .map(|now| (now.object_id.clone(), now.surface_file().to_string()));
    let tool = state.editor.plugins.get_mut::<WaterTool>();
    tool.failure = failure;
    tool.covered = covered;
    tool.chosen = None;
}

/// The samples of the selection's river, once there is one or a size was
/// chosen for it: a spline that only might carry one shows no banks.
fn banks<'a>(state: &LevelEditorState, picked: &'a Picked) -> Option<&'a Vec<DVec3>> {
    let chosen = state
        .editor
        .plugins
        .get::<WaterTool>()
        .and_then(|tool| tool.chosen.as_ref())
        .is_some_and(|chosen| chosen.object_id == picked.object_id);
    picked
        .river
        .as_ref()
        .filter(|_| chosen || !picked.surface_file().is_empty())
}

/// Whether the ground covers all of the river: it shows only where its surface
/// is above what is under it.
fn covered(state: &LevelEditorState, picked: &Picked) -> bool {
    /// The most places along the river that are looked at.
    const LOOKS: usize = 32;
    /// How far up the looking starts.
    const ABOVE: f64 = 10_000.0;
    /// Water thinner than this over the ground does not show.
    const FILM: f64 = 0.01;
    let Some(samples) = &picked.river else {
        return false;
    };
    let world = state.scene.world();
    let Some(object) = world.entity_for(&picked.object_id) else {
        return false;
    };
    let surfaces = Surfaces::collect(&world, &|entity| entity == object);
    samples
        .iter()
        .step_by(samples.len().div_ceil(LOOKS).max(1))
        .all(|&at| {
            surfaces
                .cast(&world, at + DVec3::Y * ABOVE, -DVec3::Y)
                .is_some_and(|down| down <= ABOVE + FILM)
        })
}

/// What to warn of for the selection: why its river was not written, or that
/// none of it shows.
fn note(state: &LevelEditorState, picked: &Picked) -> Option<String> {
    let tool = state.editor.plugins.get::<WaterTool>()?;
    let covered = tool.covered.as_ref().is_some_and(|(object_id, file)| {
        *object_id == picked.object_id && file == picked.surface_file()
    });
    tool.failure
        .as_ref()
        .filter(|(object_id, _)| *object_id == picked.object_id)
        .map(|(_, error)| error.clone())
        .or_else(|| covered.then(|| rust_i18n::t!("Water.Mode.Covered").to_string()))
}

/// The handles of the selection: the banks and bed of a river in its middle,
/// or the faces and surface of a flat water's box.
fn dots(state: &LevelEditorState, picked: &Picked) -> Vec<Dot<Grip>> {
    let dot = |id, position, axis| Dot {
        id,
        position,
        axis,
        color: HANDLE_COLOR,
        size: 9.0,
    };
    let mut dots = Vec::new();
    if let Some(samples) = banks(state, picked) {
        let shape = shape(state, picked);
        let middle = samples.len() / 2;
        let at = samples[middle];
        let side = river::across(samples, middle);
        let half = f64::from(shape.width) * 0.5;
        dots.push(dot(Grip::Width, at + side * half, side));
        dots.push(dot(Grip::Width, at - side * half, -side));
        dots.push(dot(
            Grip::Depth,
            at - DVec3::Y * f64::from(shape.depth),
            -DVec3::Y,
        ));
    }
    if let Some(water) = picked.water_box() {
        let faces = water.dots(HANDLE_COLOR);
        dots.extend(faces.map(|face| dot(Grip::Face(face.id), face.position, face.axis)));
        let height = picked
            .volume
            .as_ref()
            .map_or(0.0, |(_, volume)| volume.surface_height_offset);
        dots.push(dot(
            Grip::Surface,
            picked.position + DVec3::Y * f64::from(height),
            DVec3::Y,
        ));
    }
    dots
}

fn press(event: &ToolPointerEvent, ctx: &mut ToolModeContext) -> ToolPointerResult {
    // A release that never came.
    finish(ctx.state);
    let mods = event.holding_mods;
    if ctx.state.play.pie.active || mods.alt || mods.shift || mods.secondary() {
        return ToolPointerResult::PassThrough;
    }
    let (Some(view), Some(picked)) = (View::of(ctx), selected(ctx.state)) else {
        return ToolPointerResult::PassThrough;
    };
    let dots = dots(ctx.state, &picked);
    let Some(dot) = handles::pick(&view, &dots, event.norm_x, event.norm_y) else {
        return ToolPointerResult::PassThrough;
    };
    let Some(axis) = AxisDrag::begin(&view, dot.position, dot.axis, event.norm_x, event.norm_y)
    else {
        return ToolPointerResult::Consumed;
    };
    let grip = dot.id;
    let drag = match grip {
        Grip::Width | Grip::Depth => Drag::River {
            axis,
            grip,
            start: shape(ctx.state, &picked),
        },
        Grip::Face(_) | Grip::Surface => {
            let Some((index, volume)) = &picked.volume else {
                return ToolPointerResult::PassThrough;
            };
            let before = match grip {
                Grip::Surface => (
                    "surface_height_offset",
                    HandleValue::Number(volume.surface_height_offset),
                ),
                _ => ("size", HandleValue::Triple(volume.size)),
            };
            Drag::Volume {
                axis,
                grip,
                property: PropertyDrag::new(
                    HandleTarget {
                        object_id: picked.object_id.clone(),
                        index: *index,
                        class: WATER_VOLUME_CLASS_NAME,
                    },
                    vec![before],
                ),
                size: volume.size,
                surface: volume.surface_height_offset,
            }
        }
    };
    ctx.state.editor.plugins.get_mut::<WaterTool>().drag = Some(drag);
    ToolPointerResult::Consumed
}

/// `start` with a handle taken `travel` metres out.
fn reshaped(start: Shape, grip: Grip, travel: f64) -> Shape {
    let mut shape = start;
    match grip {
        // Both banks move.
        Grip::Width => shape.width = (start.width + 2.0 * travel as f32).clamp(WIDTH.0, WIDTH.1),
        Grip::Depth => shape.depth = (start.depth + travel as f32).clamp(DEPTH.0, DEPTH.1),
        _ => {}
    }
    shape
}

fn follow(event: &ToolPointerEvent, ctx: &mut ToolModeContext) -> ToolPointerResult {
    let Some(mut drag) = ctx.state.editor.plugins.get_or_default::<WaterTool>().drag else {
        return ToolPointerResult::PassThrough;
    };
    let Some(view) = View::of(ctx) else {
        return ToolPointerResult::Consumed;
    };
    let (x, y) = (event.norm_x, event.norm_y);
    match &mut drag {
        Drag::River { axis, grip, start } => {
            let shape = axis
                .travel(&view, x, y)
                .map(|travel| reshaped(*start, *grip, travel));
            if let (Some(shape), Some(picked)) = (shape, selected(ctx.state)) {
                choose(ctx.state, &picked, shape);
            }
        }
        Drag::Volume {
            axis,
            grip,
            property,
            size,
            surface,
        } => {
            if let Some(travel) = axis.travel(&view, x, y) {
                let writes = match *grip {
                    Grip::Face(face) => {
                        // About the middle: the box stays on its object.
                        let mut sized = *size;
                        sized[face.axis] = (size[face.axis] + 2.0 * travel as f32).max(LEAST);
                        vec![("size", HandleValue::Triple(sized))]
                    }
                    _ => vec![(
                        "surface_height_offset",
                        HandleValue::Number(*surface + travel as f32),
                    )],
                };
                property.show(ctx.state, writes);
            }
        }
    }
    ctx.state.editor.plugins.get_mut::<WaterTool>().drag = Some(drag);
    ToolPointerResult::Consumed
}

/// Ends the drag under way, keeping what it showed.
fn finish(state: &mut LevelEditorState) -> bool {
    match state.editor.plugins.get_mut::<WaterTool>().drag.take() {
        Some(Drag::Volume { property, .. }) => {
            property.finish(state, rust_i18n::t!("Water.Mode.Resize").to_string());
        }
        // A river that is there is written again at its new shape.
        Some(Drag::River { start, .. }) => {
            if let Some(picked) = selected(state) {
                let shape = shape(state, &picked);
                if shape != start && !picked.surface_file().is_empty() {
                    make(state, shape);
                }
            }
        }
        None => return false,
    }
    true
}

fn cancel(state: &mut LevelEditorState) -> bool {
    match state.editor.plugins.get_mut::<WaterTool>().drag.take() {
        Some(Drag::Volume { property, .. }) => property.cancel(state),
        Some(Drag::River { start, .. }) => {
            if let Some(picked) = selected(state) {
                choose(state, &picked, start);
            }
        }
        None => return false,
    }
    true
}

#[derive(Clone, Copy, Default)]
pub struct WaterMode;

impl ToolMode for WaterMode {
    fn id(&self) -> ToolModeId {
        WATER_MODE
    }

    // Not in the picker: it works on the selection in Level Edit.
    fn listed(&self) -> bool {
        false
    }

    fn applies_to_selection(&self, state: &LevelEditorState) -> bool {
        selected(state).is_some_and(|picked| picked.river.is_some() || picked.volume.is_some())
    }

    fn label(&self) -> String {
        rust_i18n::t!("Water.Mode.Name").to_string()
    }

    fn icon(&self) -> ui::IconName {
        ui::IconName::Droplet
    }

    fn description(&self) -> String {
        rust_i18n::t!("Water.Mode.Description").to_string()
    }

    fn on_mode_entered(&mut self, _: &mut ToolModeContext) {}

    fn on_mode_exited(&mut self, ctx: &mut ToolModeContext) {
        cancel(ctx.state);
    }

    fn status(&self, _: &ToolModeContext) -> Option<StatusReadout> {
        Some(StatusReadout {
            text: rust_i18n::t!("Water.Mode.Hint").to_string(),
            tooltip: None,
        })
    }

    fn toolbar_controls(&self, ctx: &ToolModeContext) -> Vec<ToolWidget> {
        let Some(picked) = selected(ctx.state).filter(|picked| picked.river.is_some()) else {
            return Vec::new();
        };
        let shape = shape(ctx.state, &picked);
        let label = if picked.surface_file().is_empty() {
            rust_i18n::t!("Water.Mode.MakeRiver")
        } else {
            rust_i18n::t!("Water.Mode.RebuildRiver")
        };
        let mut controls = vec![
            ToolWidget::Slider {
                id: "water.width",
                label: rust_i18n::t!("Water.Mode.Width").to_string(),
                value: shape.width,
                min: WIDTH.0,
                max: WIDTH.1,
                step: 1.0,
            },
            ToolWidget::Slider {
                id: "water.depth",
                label: rust_i18n::t!("Water.Mode.Depth").to_string(),
                value: shape.depth,
                min: DEPTH.0,
                max: DEPTH.1,
                step: 0.5,
            },
            ToolWidget::Action {
                id: "water.river",
                label: label.to_string(),
            },
        ];
        controls.extend(note(ctx.state, &picked).map(|text| ToolWidget::Note { text }));
        controls
    }

    fn on_widget(&mut self, edit: &ToolWidgetEdit, ctx: &mut ToolModeContext) {
        let Some(picked) = selected(ctx.state) else {
            return;
        };
        let mut chosen = shape(ctx.state, &picked);
        match *edit {
            ToolWidgetEdit::SetSlider {
                id: "water.width",
                value,
            } => chosen.width = value,
            ToolWidgetEdit::SetSlider {
                id: "water.depth",
                value,
            } => chosen.depth = value,
            ToolWidgetEdit::Invoke { id: "water.river" } => return make(ctx.state, chosen),
            _ => return,
        }
        choose(ctx.state, &picked, chosen);
        // A river that is there follows its numbers.
        if !picked.surface_file().is_empty() {
            make(ctx.state, chosen);
        }
    }

    fn overlay(&self, state: &LevelEditorState) -> ToolOverlay {
        let mut overlay = ToolOverlay::default();
        let Some(picked) = selected(state) else {
            return overlay;
        };
        if let Some(samples) = banks(state, &picked) {
            let half = f64::from(shape(state, &picked).width) * 0.5;
            for side in [-half, half] {
                let bank = |i: usize| (samples[i] + river::across(samples, i) * side).to_array();
                overlay
                    .lines
                    .extend((1..samples.len()).map(|i| OverlayLine {
                        from: bank(i - 1),
                        to: bank(i),
                        color: BANK_COLOR,
                        width: 1.5,
                        depth: OverlayDepth::OnTop,
                    }));
            }
        }
        if let Some(water) = picked.water_box() {
            overlay.lines.extend(water.outline(BOX_COLOR, 1.0));
        }
        handles::draw(&mut overlay, &dots(state, &picked));
        overlay
    }

    fn on_pointer(
        &mut self,
        event: &ToolPointerEvent,
        ctx: &mut ToolModeContext,
    ) -> ToolPointerResult {
        let left = event.button == Some(MouseButton::Left);
        match event.kind {
            PointerKind::Down if left => press(event, ctx),
            PointerKind::Drag => follow(event, ctx),
            PointerKind::Up if left && finish(ctx.state) => ToolPointerResult::Consumed,
            _ => ToolPointerResult::PassThrough,
        }
    }

    fn on_command(&mut self, command: EditorCommand, ctx: &mut ToolModeContext) -> bool {
        command == EditorCommand::Cancel && cancel(ctx.state)
    }

    fn clone_box(&self) -> Box<dyn ToolMode> {
        Box::new(*self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bank_pulled_out_widens_both_sides_within_the_limits() {
        let start = Shape {
            width: 8.0,
            depth: 2.0,
        };
        assert_eq!(reshaped(start, Grip::Width, 1.0).width, 10.0);
        assert_eq!(reshaped(start, Grip::Depth, -5.0).depth, DEPTH.0);
    }
}
