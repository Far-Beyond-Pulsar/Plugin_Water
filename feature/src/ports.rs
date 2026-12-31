//! What the water pass reads and makes.

use helio_core::graph::ports::{Access, Buffer, Io, Opt, Port, Ports, Texture, Value};
use helio_frame_api::lighting::sky::{SKY_AERIAL, SKY_AERIAL_TRANSMITTANCE, SKY_FRAME, SKY_VIEW};
use helio_frame_api::{color, depth, gbuffer, media, wind};
use helio_portal_api::LiveChain;

use crate::beds::{WaterBed, WATER_BEDS};
use crate::changes::{ChangedWater, CHANGED_WATERS, CHANGES};
use crate::places::{PLACES, ROUND_WATERS};
use crate::{RoundWater, WaterControl, WATER_CONTROL, WATER_VOLUMES};

/// The frame's live portal chains (`helio_portal_api`): in a frame without any,
/// only the mask may be there.
#[derive(Clone, Copy)]
pub(crate) struct PortalPorts {
    pub live: Opt<Value<Vec<LiveChain>>>,
    pub views: Opt<Buffer>,
    pub chains: Port<Buffer>,
    pub stages: Port<Buffer>,
    pub mask: Opt<Texture>,
}

impl PortalPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            live: io.maybe("portal_live_chains", helio_portal_api::PORTAL_LIVE_CHAINS),
            views: io.maybe("portal_views", helio_portal_api::PORTAL_VIEWS),
            chains: io.optional("portal_chains", helio_portal_api::PORTAL_CHAINS),
            stages: io.optional("portal_stages", helio_portal_api::PORTAL_STAGES),
            mask: io.maybe("portal_mask", helio_portal_api::PORTAL_MASK),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct WaterSimPorts {
    pub control: Port<Value<WaterControl>>,
    /// The lit scene under the water, and the scene with the water over it.
    pub scene: Port<Texture>,
    pub color: Port<Texture>,
    pub normal: Port<Texture>,
    pub depth: Port<Texture>,
    /// The min-depth pyramid the surface's reflections march.
    pub hiz: Port<Texture>,
    pub sky_frame: Opt<Buffer>,
    pub sky_view: Opt<Texture>,
    pub aerial: Opt<Texture>,
    pub aerial_transmittance: Opt<Texture>,
    pub volumes: Port<Buffer>,
    /// Which of the volumes are round.
    pub rounds: Opt<Value<Vec<RoundWater>>>,
    /// What was done to them.
    pub changed: Opt<Value<Vec<ChangedWater>>>,
    pub waves: Opt<Value<crate::WaterWaves>>,
    /// How deep they are.
    pub beds: Opt<Value<Vec<WaterBed>>>,
    /// Zeros without one: still air.
    pub wind: Port<Buffer>,
    pub lights: Port<Buffer>,
    pub surface_vertices: Port<Buffer>,
    pub surface_indices: Port<Buffer>,
    pub surface_vertex_handles: Port<Buffer>,
    pub surface_index_handles: Port<Buffer>,
    pub zbin_data: Opt<Buffer>,
    pub sun_maps: Opt<Texture>,
    pub sun_pages: Opt<Buffer>,
    pub sun_frame: Opt<Buffer>,
    pub shadow_matrices: Opt<Buffer>,
    pub shadow_atlas: Opt<Texture>,
    pub static_shadow_atlas: Opt<Texture>,
    pub sun_shadow_maps: Port<Value<()>>,
    pub portals: PortalPorts,
    pub occluders: helio_mesh_api::RayOccluderPorts,
    /// Where this frame's surface is: the media end at it.
    pub surface_depth: Port<Texture>,
    pub caustics: Port<Texture>,
    pub caustics_deep: Port<Texture>,
    pub shore_fields: Port<Texture>,
    pub shore_params: Port<Buffer>,
    /// Where the waters lie, for every shader that asks.
    pub places: Port<Buffer>,
    pub changes: Port<Texture>,
    pub spray: Port<Value<crate::spray_pass::WaterSpray>>,
}

impl Ports for WaterSimPorts {
    fn declare(io: &mut Io) -> Self {
        let scene = io.read("scene", color::SCENE_COLOR);
        let color = io.forward("color", color::SCENE_COLOR, scene, Access::ColorAttachment);
        let normal = io.optional("normal", gbuffer::NORMAL);
        let depth = io.read("depth", gbuffer::DEPTH);
        let hiz = io.read("hiz_nearest", depth::HIZ_NEAREST);
        let sky_frame = io.maybe("sky_frame", SKY_FRAME);
        let sky_view = io.maybe("sky_view", SKY_VIEW);
        let aerial = io.maybe("sky_aerial", SKY_AERIAL);
        let aerial_transmittance = io.maybe("sky_aerial_transmittance", SKY_AERIAL_TRANSMITTANCE);
        let volumes = io.scene(WATER_VOLUMES);
        let rounds = io.payload(ROUND_WATERS);
        let changed = io.payload(CHANGED_WATERS);
        let waves = io.payload(crate::WATER_WAVES);
        let beds = io.payload(WATER_BEDS);
        let wind = io.optional(wind::FRAME.name, wind::FRAME);
        let lights = io.scene(helio_light_api::SCENE_LIGHTS);
        let surface_vertices = io.scene(helio_water_api::SURFACE_VERTICES);
        let surface_indices = io.scene(helio_water_api::SURFACE_INDICES);
        let surface_vertex_handles = io.scene(helio_water_api::SURFACE_VERTEX_HANDLES);
        let surface_index_handles = io.scene(helio_water_api::SURFACE_INDEX_HANDLES);
        let zbin_data = io.maybe("light_zbin_data", helio_light_api::LIGHT_ZBIN_DATA);
        let sun_maps = io.maybe("sun_occlusion_maps", helio_light_api::SUN_OCCLUSION_MAPS);
        let sun_pages = io.maybe("sun_occlusion_pages", helio_light_api::SUN_OCCLUSION_PAGES);
        let sun_frame = io.maybe("sun_occlusion_frame", helio_light_api::SUN_OCCLUSION_FRAME);
        let shadow_matrices = io.maybe("shadow_matrices", helio_light_api::SHADOW_MATRICES);
        let shadow_atlas = io.maybe("shadow_atlas", helio_light_api::SHADOW_ATLAS);
        let static_shadow_atlas =
            io.maybe("static_shadow_atlas", helio_light_api::STATIC_SHADOW_ATLAS);
        let sun_shadow_maps = io.optional("sun_shadow_maps", helio_light_api::SUN_SHADOW_MAPS);
        let meshes = helio_mesh_api::OccluderScene::declare(io);
        Self {
            control: io.offer("control", WATER_CONTROL),
            scene,
            color,
            normal,
            depth,
            hiz,
            sky_frame,
            sky_view,
            aerial,
            aerial_transmittance,
            volumes,
            rounds,
            changed,
            waves,
            beds,
            wind,
            lights,
            surface_vertices,
            surface_indices,
            surface_vertex_handles,
            surface_index_handles,
            zbin_data,
            sun_maps,
            sun_pages,
            sun_frame,
            shadow_matrices,
            shadow_atlas,
            static_shadow_atlas,
            sun_shadow_maps,
            portals: PortalPorts::declare(io),
            occluders: helio_mesh_api::RayOccluderPorts::declare(io, meshes),
            surface_depth: io.publish("surface_depth", media::SURFACE),
            caustics: io.publish("caustics", helio_water_api::CAUSTICS),
            caustics_deep: io.publish("caustics_deep", helio_water_api::CAUSTICS_DEEP),
            shore_fields: io.publish("shore_fields", crate::shoreline::SHORE_FIELDS),
            shore_params: io.publish("shore_params", crate::shoreline::SHORE_PARAMS),
            places: io.publish("places", PLACES),
            changes: io.publish("changes", CHANGES),
            spray: io.publish("spray", crate::spray_pass::WATER_SPRAY),
        }
    }
}
