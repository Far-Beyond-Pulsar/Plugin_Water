//! Water volume component (Phase D, Pulsar-Native#558) — heightfield-sim
//! water rendering (waves, reflections, caustics, underwater fog).
//!
//! The component authors a `size` centred on its owner rather than world
//! AABB corners, so the owner's transform stays the only placement. It
//! derives a [`crate::WaterVolumeSourceRow`] in the owner's space; the
//! plugin's row join places it with the owner's transform and packs placed
//! volumes into the leading rows of `"water_volumes"`, which the water
//! simulation, surface and caustics read (Pulsar-Native#1035, Phase 4).
//!
//! The wind on a volume is the level's, with its gusts (`pulsar_air`; the pass
//! reads the frame's), unless it opts out (`use_global_wind` off). Waves move on the renderer's frame clock, so water
//! freezes with a paused game or a viewport whose Realtime is off
//! (Pulsar-Native#1065). The sun that lights the water is the lights' primary
//! sun (the first of `helio_light_api::DIRECTIONAL_LIGHTS`), which the join
//! writes into the row; volumes do not author their own.
//!
//! What pushes the water is the fluid world's to say, not a volume's: it tells
//! what it did as a `helio_water_api::SurfaceChange` ([`crate::waters`]).

#[cfg(feature = "gpu")]
mod row;

use engine_class_derive::{engine_class, world_component};
use helio_water_api::SurfaceVertex;
use pulsar_scenedb::{AssetId, AssetPayload, AssetView};
use std::sync::Arc;

pub const WATER_VOLUME_CLASS_NAME: &str = "WaterVolumeComponent";
/// The SceneDB asset kind of a `.watersurface` file (`helio_water_api::surface`).
pub const WATER_SURFACE_ASSET_KIND: &str = "pulsar.water.surface";

/// The `wave_amplitude` that is the whole of the waves
/// (`water_surface_shared.wgsl`'s `OCEAN_REFERENCE_AMPLITUDE`).
pub(crate) const ALL_WAVES: f32 = 0.5;

/// Which loaded surface file a volume's surface pools hold: the content id
/// SceneDB interns their GPU copy under (zero without one).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WaterSurfaceKey(pub u128);

impl pulsar_scenedb::handle_ledger::ContentAddressed for WaterSurfaceKey {
    fn content_id(&self) -> pulsar_scenedb::handle_ledger::HandleId {
        pulsar_scenedb::handle_ledger::HandleId(self.0)
    }
}

/// Heightfield-simulation water volume, centered on the owning object.
///
/// Saved data is version 3, which added `liquid_density`. Version 1 had a
/// `sun_direction`; the volume takes its sun from the level's directional light
/// now (#1065).
#[engine_class(
    version = 3,
    category = "Rendering",
    clone,
    debug,
    serialize,
    deserialize,
    scene_store
)]
#[removed("sun_direction", in = 2)]
#[category("Bounds", category_color = "#3AA0FF")]
#[category("Buoyancy", category_color = "#3AA0FF")]
#[category("Waves", category_color = "#3AA0FF")]
#[category("Wind", category_color = "#3AA0FF")]
#[category("Visual", category_color = "#2FA88A")]
#[category("Reflection", category_color = "#2FA88A")]
#[category("Caustics", category_color = "#C79A3E")]
#[category("Underwater", category_color = "#7C6FD1")]
#[category("Shadow", category_color = "#7C6FD1")]
#[serde(default)]
pub struct WaterVolumeComponent {
    #[property]
    pub enabled: bool,

    // ── Bounds ──────────────────────────────────────────────────────────
    /// Full AABB extent (not half-extent) in each axis, centered on the
    /// owning object's position.
    #[property(category = "Bounds")]
    pub size: [f32; 3],
    /// Water surface height, as a Y offset from the owning object's
    /// position (0 = surface sits exactly at the object's own Y). An ocean on
    /// the planet's own object: from the planet's radius.
    #[property(category = "Bounds")]
    pub surface_height_offset: f32,
    /// A lake or pool: the surface and the underwater medium stay inside the
    /// box (`size` around the owner), and caustics lie on the ground under the
    /// surface however deep it is. Off: an ocean, whose
    /// surface reaches the horizon at the owner's height (the box bounds
    /// nothing), or goes all the way round the
    /// planet the owner is on.
    #[property(category = "Bounds")]
    pub bounded: bool,
    /// A river's or lake's surface that follows the land: a `.watersurface`
    /// file (`helio_water_api::surface`), relative to the project. Set, the
    /// volume draws that surface, in the owner's space (its translation),
    /// instead of a flat surface at the rest height; it is seen from above
    /// (no underwater view) and reflects the sky and the screen, not a
    /// planar capture. Empty: a flat surface.
    #[property(category = "Bounds")]
    pub surface_file: String,

    /// The surface file as the world resolves it: set from `surface_file`,
    /// never saved.
    #[serde(skip)]
    pub surface_asset: AssetId,
    /// Which file the surface pools hold; the id their GPU copy is interned under.
    #[serde(skip)]
    pub surface_key: WaterSurfaceKey,
    /// The surface's vertices, in the owner's space.
    #[gpu(buffer = "water_surface_vertices", mirror = Once, content_id = "surface_key")]
    #[serde(skip)]
    pub surface_vertices: Arc<[SurfaceVertex]>,
    /// The surface's triangles, three indices each into `surface_vertices`.
    #[gpu(buffer = "water_surface_indices", mirror = Once, content_id = "surface_key")]
    #[serde(skip)]
    pub surface_indices: Arc<[u32]>,
    /// How far the surface reaches from the owner, in metres: its farthest
    /// vertex (zero without a mesh). The renderer reads it from the row
    /// (`fog_params.z`) to tell where the surface can show.
    #[serde(skip)]
    pub surface_reach: f32,
    /// How many seconds ago the surface is drawn
    /// ([`helio_water_api::LiveSurface::behind`]).
    #[serde(skip)]
    pub surface_behind: f32,

    // ── Buoyancy ────────────────────────────────────────────────────────
    /// What a cubic metre of it weighs, in kilograms: 1000 is fresh water,
    /// 1025 the sea, about 1200 a salt lake. What is lighter floats in it, the
    /// higher the heavier the water is. It does not change how the water looks
    /// (`density` under Underwater is the fog's).
    #[property(min = 1.0, max = 30000.0, step = 1.0, category = "Buoyancy")]
    #[added(in = 3)]
    pub liquid_density: f32,

    // ── Waves ───────────────────────────────────────────────────────────
    /// Where the sky's weather is simulated, the waves are those that its wind
    /// raises on this water: higher the longer it blows and the wider the water
    /// is, with a swell when it drops. `wave_amplitude` is then how much of
    /// them there is, 0.5 being all.
    #[property(category = "Waves")]
    pub follows_weather: bool,
    /// How high this water's waves are of the level's highest while they follow
    /// the weather ([`crate::sea`]). No level has it.
    #[serde(skip)]
    pub share: Option<f32>,
    /// How much of the waves there are: 0.5 or more is all of them, 0.05 a
    /// tenth and 0 a flat surface. Without a weather to follow they are those
    /// of a sea in a fresh breeze, the largest several metres high.
    #[property(min = 0.0, max = 20.0, step = 0.05, category = "Waves")]
    pub wave_amplitude: f32,
    #[property(min = 0.0, max = 10.0, step = 0.01, category = "Waves")]
    pub wave_frequency: f32,
    #[property(min = 0.0, max = 20.0, step = 0.05, category = "Waves")]
    pub wave_speed: f32,
    // `[f32; 2]` doesn't implement `Reflectable` (only `[f32; 3]`/`[f32; 4]`
    // do, per pulsar_reflection's built-in prims) -- split into two plain
    // f32 fields rather than reaching for a 3-element array with an unused
    // component, which would be a wrong shape for what this actually is.
    /// Primary wave direction X (XZ plane). Need not be normalized together
    /// with `wave_direction_z`.
    #[property(category = "Waves")]
    pub wave_direction_x: f32,
    /// Primary wave direction Z (XZ plane).
    #[property(category = "Waves")]
    pub wave_direction_z: f32,
    /// 0.0 = sine wave, 1.0 = sharp peaks.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Waves")]
    pub wave_steepness: f32,

    // ── Wind ────────────────────────────────────────────────────────────
    /// The level's wind blows on it, whose gusts cross the water. Off, or in a
    /// level without a wind, this volume's own does (below), which has none.
    #[property(category = "Wind")]
    pub use_global_wind: bool,
    /// Whether the level has no wind ([`crate::sea`] says so). No level has it.
    #[serde(skip)]
    pub is_windless: bool,
    /// Wind direction X, world XZ space. `[0, 0]` (both X and Z) = calm
    /// water. Same `[f32; 2]`-isn't-`Reflectable` reasoning as
    /// `wave_direction_x`/`_z` above.
    #[property(category = "Wind")]
    pub wind_direction_x: f32,
    /// Wind direction Z, world XZ space.
    #[property(category = "Wind")]
    pub wind_direction_z: f32,
    /// Its speed, m/s: 0 is calm, 2 makes gentle ripples and 10 a choppy
    /// surface.
    #[property(min = 0.0, max = 40.0, step = 0.05, category = "Wind")]
    pub wind_strength: f32,

    // ── Visual ──────────────────────────────────────────────────────────
    /// Base water color (deep water).
    #[property(category = "Visual")]
    pub water_color: [f32; 3],
    /// RGB absorption per meter depth (Beer-Lambert).
    #[property(category = "Visual")]
    pub extinction: [f32; 3],
    /// The light it gives by itself in every metre of it: lava, a glowing
    /// slime. Deep down it is as bright as this over the absorption.
    #[property(category = "Visual")]
    pub glow: [f32; 3],
    /// How much of that light a crust keeps: dark plates with bright cracks
    /// between them.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Visual")]
    pub crust: f32,
    /// Wave steepness threshold to spawn foam.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Visual")]
    pub foam_threshold: f32,
    #[property(min = 0.0, max = 5.0, step = 0.01, category = "Visual")]
    pub foam_amount: f32,
    /// White water where the water is shallower than this (m), on a surface
    /// given as a mesh (a river): depth per pixel, the surface down to the
    /// ground behind it. 0 = none; 0.14 is a rapid's riffles and edges.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Visual")]
    pub shallow_foam_depth: f32,

    // ── Reflection / refraction ─────────────────────────────────────────
    /// How much of the physical reflection shows. 1.0 is all of it.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Reflection")]
    pub reflection_strength: f32,
    /// 1.0 is physically plausible; 0.0 disables distortion.
    #[property(min = 0.0, max = 2.0, step = 0.01, category = "Reflection")]
    pub refraction_strength: f32,
    /// Higher = sharper Fresnel falloff.
    #[property(min = 0.1, max = 20.0, step = 0.1, category = "Reflection")]
    pub fresnel_power: f32,
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Reflection")]
    pub fresnel_min: f32,
    /// Index of refraction. 1.333 for water.
    #[property(min = 1.0, max = 2.5, step = 0.001, category = "Reflection")]
    pub ior: f32,
    #[property(category = "Reflection")]
    pub ssr_enabled: bool,
    // `u32` doesn't implement `Reflectable` (only `i32`/`i64`/`u64` do,
    // per pulsar_reflection's built-in prims) -- `i32` here, clamped to
    // non-negative when building the descriptor.
    #[property(min = 1, max = 256, category = "Reflection")]
    pub ssr_steps: i32,
    #[property(min = 0.001, max = 1.0, step = 0.001, category = "Reflection")]
    pub ssr_step_size: f32,
    #[property(min = 0.001, max = 1.0, step = 0.001, category = "Reflection")]
    pub ssr_thickness: f32,

    // ── Caustics ────────────────────────────────────────────────────────
    #[property(category = "Caustics")]
    pub caustics_enabled: bool,
    #[property(min = 0.0, max = 10.0, step = 0.05, category = "Caustics")]
    pub caustics_intensity: f32,
    #[property(min = 0.1, max = 50.0, step = 0.1, category = "Caustics")]
    pub caustics_scale: f32,
    #[property(min = 0.0, max = 10.0, step = 0.05, category = "Caustics")]
    pub caustics_speed: f32,

    // ── Underwater ──────────────────────────────────────────────────────
    /// What the water scatters in every metre of it (1/m): the higher, the
    /// sooner what is seen through it fades into the water's own colour, and
    /// above 0.03 the brighter that colour is.
    #[property(min = 0.0, max = 1.0, step = 0.001, category = "Underwater")]
    pub fog_density: f32,
    #[property(min = 0.0, max = 10.0, step = 0.05, category = "Underwater")]
    pub god_rays_intensity: f32,
    /// Effective water density for fog.
    #[property(min = 0.0, max = 1.0, step = 0.001, category = "Underwater")]
    pub density: f32,

    // ── Shadow ──────────────────────────────────────────────────────────
    /// Rim light intensity for pool walls.
    #[property(min = 0.0, max = 5.0, step = 0.05, category = "Shadow")]
    pub shadow_rim: f32,
    #[property(min = 0.0, max = 5.0, step = 0.05, category = "Shadow")]
    pub shadow_ao: f32,
}

impl Default for WaterVolumeComponent {
    /// Mirrors `WaterVolumeDescriptor::ocean()`'s values.
    fn default() -> Self {
        Self {
            enabled: true,
            size: [200.0, 60.0, 200.0],
            surface_height_offset: 0.0,
            bounded: false,
            surface_file: String::new(),
            surface_asset: AssetId::ZERO,
            surface_key: WaterSurfaceKey::default(),
            surface_vertices: Arc::from([]),
            surface_indices: Arc::from([]),
            surface_reach: 0.0,
            surface_behind: 0.0,
            liquid_density: 1000.0,
            follows_weather: true,
            share: None,
            wave_amplitude: 0.5,
            wave_frequency: 0.3,
            wave_speed: 1.5,
            wave_direction_x: 1.0,
            wave_direction_z: 0.0,
            wave_steepness: 0.5,
            // Ultra-Water's 9 m/s sea is the volume's own wind (used by levels
            // with no global wind): whitecaps and sun glitter assume a real
            // wind, so a calm default reads as glass.
            use_global_wind: true,
            is_windless: false,
            wind_direction_x: 0.939_692_6,
            wind_direction_z: 0.342_020_15,
            wind_strength: 9.0,
            water_color: [0.0, 0.05, 0.08],
            extinction: [0.42, 0.075, 0.048],
            glow: [0.0; 3],
            crust: 0.0,
            // Jacobian bias / scale of Ultra-Water's whitecap term.
            foam_threshold: 0.05,
            foam_amount: 1.3,
            shallow_foam_depth: 0.0,
            reflection_strength: 1.0,
            refraction_strength: 0.06,
            fresnel_power: 5.0,
            fresnel_min: 0.02,
            ior: 1.333,
            ssr_enabled: true,
            ssr_steps: 32,
            ssr_step_size: 0.05,
            ssr_thickness: 0.02,
            caustics_enabled: true,
            caustics_intensity: 1.5,
            caustics_scale: 5.0,
            caustics_speed: 0.5,
            fog_density: 0.03,
            god_rays_intensity: 1.0,
            density: 0.03,
            shadow_rim: 1.0,
            shadow_ao: 1.0,
        }
    }
}

impl WaterVolumeComponent {
    /// Whether its own wind blows on it.
    pub fn has_own_wind(&self) -> bool {
        !self.use_global_wind || self.is_windless
    }

    /// The wave amplitude that it is drawn with.
    pub fn waves(&self) -> f32 {
        match self.share {
            None => self.wave_amplitude,
            Some(share) => self.wave_amplitude.min(ALL_WAVES) * share,
        }
    }

    /// Draws a mesh as the surface; `key` names what it holds.
    pub fn set_surface(
        &mut self,
        key: WaterSurfaceKey,
        vertices: Arc<[SurfaceVertex]>,
        indices: Arc<[u32]>,
    ) {
        let farthest = |most: f32, vertex: &SurfaceVertex| {
            let [x, y, z] = vertex.place;
            most.max(x * x + y * y + z * z)
        };
        self.surface_reach = vertices.iter().fold(0.0, farthest).sqrt();
        (
            self.surface_key,
            self.surface_vertices,
            self.surface_indices,
        ) = (key, vertices, indices);
    }

    /// Whether the volume draws a loaded surface mesh (`surface_file`).
    pub fn has_surface_mesh(&self) -> bool {
        !self.surface_indices.is_empty()
    }
}

// The plugin's root crate registers the class (`submit_world_component!`).
#[world_component(decode = decode, property_written = property_written)]
impl WaterVolumeComponent {}

/// Points the volume at the surface file `surface_file` names; the world
/// loads and binds it.
fn attach(component: &mut WaterVolumeComponent) {
    let file = component.surface_file.trim();
    component.surface_asset = if file.is_empty() {
        AssetId::ZERO
    } else {
        match engine_state::get_project_path() {
            Some(root) => surface_asset_of(&source_path(&root, file)),
            None => {
                tracing::warn!("WaterVolumeComponent: no project path, cannot resolve '{file}'");
                AssetId::ZERO
            }
        }
    };
    if component.surface_asset == AssetId::ZERO {
        clear_surface(component);
    }
}

fn clear_surface(component: &mut WaterVolumeComponent) {
    component.set_surface(WaterSurfaceKey::default(), Arc::from([]), Arc::from([]));
}

/// The absolute path of a project-relative file (an absolute one stays).
fn source_path(project_root: &str, file: &str) -> String {
    let path = std::path::Path::new(file);
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::path::Path::new(project_root).join(path)
    };
    abs.to_string_lossy().into_owned()
}

fn decode(data: &serde_json::Value) -> Result<WaterVolumeComponent, String> {
    let mut component: WaterVolumeComponent = pulsar_world_registry::decode_json(data)?;
    attach(&mut component);
    Ok(component)
}

/// A write to `surface_file` (or the whole value) loads the file it now names.
fn property_written(component: &mut WaterVolumeComponent, property: Option<&str>) {
    if matches!(property, None | Some("surface_file")) {
        attach(component);
    }
}

/// Decodes a `.watersurface` file (the asset loader; runs on a worker).
pub fn load_surface(source: &str) -> Result<AssetPayload, String> {
    let bytes = engine_fs::virtual_fs::read_file(std::path::Path::new(source))
        .map_err(|e| format!("reading '{source}': {e}"))?;
    let mesh = helio_water_api::WaterSurfaceMesh::decode(&bytes)
        .map_err(|e| format!("'{source}': {e}"))?;
    Ok(Arc::new(mesh))
}

/// Bytes a decoded surface holds, for the cache budget.
pub fn surface_payload_size(payload: &AssetPayload) -> usize {
    payload
        .downcast_ref::<helio_water_api::WaterSurfaceMesh>()
        .map_or(0, |mesh| mesh.vertices.len() * 16 + mesh.indices.len() * 4)
}

/// Takes in the loaded (or failed) surface file.
pub fn bind_surface(component: &mut WaterVolumeComponent, view: &AssetView) {
    if view.id != component.surface_asset {
        return;
    }
    let Some(mesh) = view.payload::<helio_water_api::WaterSurfaceMesh>() else {
        tracing::warn!(
            "WaterVolumeComponent: '{}' is unavailable ({:?})",
            component.surface_file,
            view.state
        );
        clear_surface(component);
        return;
    };
    // The key names this content: a rewritten file is a new key.
    let bytes = mesh.encode();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in &bytes {
        hash = (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3);
    }
    let key = WaterSurfaceKey((u128::from(hash) << 64) | bytes.len() as u128);
    component.set_surface(
        key,
        Arc::from(mesh.flowing()),
        Arc::from(mesh.indices.as_slice()),
    );
}

/// Registers the surface asset kind's binding with SceneDB. The loader is the
/// plugin root's `AssetLoaderRegistration`.
pub fn register_surface_binding() {
    pulsar_scenedb::register_binding::<WaterVolumeComponent>(
        WATER_SURFACE_ASSET_KIND,
        bind_surface,
    );
}

/// The asset a volume's surface file names, declared so the world loads it.
pub fn surface_asset_of(file: &str) -> AssetId {
    helio_component::asset_component::declared_asset_id(WATER_SURFACE_ASSET_KIND, file)
}
