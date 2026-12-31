//! What stands between the sun and the water: the frame's shadow maps where it
//! draws them, else rays against its meshes (`helio_light_api::shadows_traced`).
//! The surface shader's second bind group.

use helio_core::shader::ShaderSnippet;
use helio_core::{PassContext, PortReads};
use helio_light_api::{SHADOW_ATLAS_SNIPPET, SHADOW_LOOKUP_SNIPPET, SHADOW_VISIBILITY_SNIPPET};
use helio_mesh_api::{OccluderAlpha, RayOccluders};

use crate::ports::WaterSimPorts;

/// The group [`SunReach::bind_group`] is bound at.
pub(crate) const GROUP: u32 = 1;

const MAPS_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!("//!use water_light_reach", "../shaders/sun_reach_maps.wgsl");
const RAYS_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!("//!use water_light_reach", "../shaders/sun_reach_rays.wgsl");

pub(crate) enum SunReach {
    Maps(Box<Maps>),
    Rays(Box<RayOccluders>),
}

pub(crate) struct Maps {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// For a frame without shadow maps.
    no_matrices: wgpu::Buffer,
    no_atlas: wgpu::TextureView,
    group: helio_core::gpu_cache::BindGroupSlot,
}

impl SunReach {
    pub(crate) fn maps(device: &wgpu::Device) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let atlas = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        };
        let matrices = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let comparison = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Water Shadow Maps"),
            entries: &[
                entry(0, matrices),
                entry(1, atlas),
                entry(2, atlas),
                entry(3, comparison),
            ],
        });
        let no_atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Water No Shadow Atlas"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Self::Maps(Box::new(Maps {
            layout,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Water Shadows"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                compare: Some(wgpu::CompareFunction::LessEqual),
                ..Default::default()
            }),
            no_matrices: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Water No Shadows"),
                size: 256,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            no_atlas: no_atlas.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            }),
            group: Default::default(),
        }))
    }

    /// The device has ray queries.
    pub(crate) fn rays(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let stage = wgpu::ShaderStages::FRAGMENT;
        let alpha = OccluderAlpha::OwnTable;
        Self::Rays(Box::new(RayOccluders::new(device, queue, stage, alpha)))
    }

    pub(crate) fn traces(&self) -> bool {
        matches!(self, Self::Rays(_))
    }

    pub(crate) fn layout(&self) -> &wgpu::BindGroupLayout {
        match self {
            Self::Maps(maps) => &maps.layout,
            Self::Rays(occluders) => occluders.layout(),
        }
    }

    /// The storage buffers and the sampled textures of [`Self::layout`] (the
    /// materials' are in binding arrays, which have limits of their own).
    pub(crate) fn bindings(&self) -> (u32, u32) {
        match self {
            Self::Maps(_) => (1, 2),
            Self::Rays(_) => (RayOccluders::STORAGE_BUFFERS, 0),
        }
    }

    /// The surface shader asking for the light this way, and what it includes.
    /// `portals`: it draws through them too.
    pub(crate) fn surface_shader(
        &self,
        device: &wgpu::Device,
        portals: bool,
    ) -> (String, Vec<ShaderSnippet>) {
        let binding = || helio_mats::MaterialBindingConfig::for_device(device);
        surface_shader(self.traces().then(binding), portals)
    }

    pub(crate) fn bind_group(&self, ctx: &PassContext, ports: &WaterSimPorts) -> wgpu::BindGroup {
        let maps = match self {
            Self::Maps(maps) => maps,
            Self::Rays(occluders) => return occluders.bind_group(ctx, &ports.occluders),
        };
        let atlas = ctx.try_view(ports.shadow_atlas);
        let static_atlas = ctx.try_view(ports.static_shadow_atlas);
        let matrices = ctx.try_buffer(ports.shadow_matrices);
        let view =
            |view: &Option<wgpu::TextureView>| view.as_ref().unwrap_or(&maps.no_atlas).clone();
        let (atlas, static_atlas) = (view(&atlas), view(&static_atlas));
        let matrices = matrices.as_ref().unwrap_or(&maps.no_matrices);
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        maps.group.get(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Water Shadow Maps"),
                layout: &maps.layout,
                entries: &[
                    entry(0, matrices.as_entire_binding()),
                    entry(1, wgpu::BindingResource::TextureView(&atlas)),
                    entry(2, wgpu::BindingResource::TextureView(&static_atlas)),
                    entry(3, wgpu::BindingResource::Sampler(&maps.sampler)),
                ],
            },
        )
    }
}

/// The surface shader over shadow maps, or over rays that read the materials
/// through `rays`.
fn surface_shader(
    rays: Option<helio_mats::MaterialBindingConfig>,
    portals: bool,
) -> (String, Vec<ShaderSnippet>) {
    let views = crate::debug_views::ramps();
    let surface = include_str!("../shaders/surface.wgsl");
    let (chains, shows) = if portals {
        let chains = concat!(
            "//!use portal_chain\n",
            include_str!("../shaders/surface_portals.wgsl")
        );
        (chains, helio_portal_api::PORTAL_SHOWS_SNIPPET)
    } else {
        ("", helio_portal_api::PORTAL_SHOWS_ALL_SNIPPET)
    };
    let surface = format!("{surface}{chains}{views}");
    let mut snippets = vec![
        helio_frame_api::gbuffer::SURFACE_SNIPPET,
        helio_frame_api::gbuffer::BSDF_SNIPPET,
        crate::WATER_VOLUME_SNIPPET,
        crate::WATER_CRUST_SNIPPET,
        crate::WATER_PLACE_SNIPPET,
        crate::WATER_CHANGE_SNIPPET,
        crate::WATER_CAUSTIC_SNIPPET,
        helio_pass_hiz::HIZ_SNIPPET,
        crate::pipeline::WATER_SURF_SNIPPET,
        crate::pipeline::WATER_SHORE_SNIPPET,
        helio_frame_api::lighting::sky::SKY_SNIPPET,
        helio_frame_api::wind::SNIPPET,
        crate::pipeline::WATER_SKY_SNIPPET,
        helio_light_api::LIGHT_LIST_SNIPPET,
        helio_light_api::LIGHT_ZBINS_SNIPPET,
        helio_light_api::SUN_OCCLUSION_SNIPPET,
        helio_portal_api::PORTAL_CHAIN_SNIPPET,
        shows,
    ];
    let Some(binding) = rays else {
        snippets.extend([
            SHADOW_ATLAS_SNIPPET,
            SHADOW_LOOKUP_SNIPPET,
            SHADOW_VISIBILITY_SNIPPET,
            MAPS_SNIPPET,
        ]);
        let uses = "//!use shadow_atlas\n//!use shadow_lookup\n//!use shadow_visibility\n";
        return (format!("{uses}{surface}"), snippets);
    };
    snippets.extend(helio_mesh_api::RAY_OCCLUDER_SNIPPETS);
    snippets.extend([
        helio_frame_api::rays::stream::SNIPPET,
        helio_light_api::LIGHT_RAY_SNIPPET,
        RAYS_SNIPPET,
    ]);
    let source = format!(
        "enable wgpu_ray_query;\n{}//!use light_rays\n{}\n{surface}",
        helio_mats::vg_alpha::module_header(binding),
        RayOccluders::bindings_wgsl(binding, OccluderAlpha::OwnTable, GROUP),
    );
    (source, snippets)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How often a call of `callee` is in `block` once each function it calls is
    /// written out where it is called, as a driver compiles it.
    fn copies(module: &naga::Module, block: &naga::Block, callee: &str) -> usize {
        let of = |block| copies(module, block, callee);
        block
            .iter()
            .map(|statement| match statement {
                naga::Statement::Call { function, .. } => {
                    let function = &module.functions[*function];
                    let is_it = function.name.as_deref() == Some(callee);
                    usize::from(is_it) + of(&function.body)
                }
                naga::Statement::Block(block) => of(block),
                naga::Statement::If { accept, reject, .. } => of(accept) + of(reject),
                naga::Statement::Loop {
                    body, continuing, ..
                } => of(body) + of(continuing),
                naga::Statement::Switch { cases, .. } => {
                    cases.iter().map(|case| of(&case.body)).sum()
                }
                _ => 0,
            })
            .sum()
    }

    #[test]
    fn the_surface_shader_validates_and_asks_for_the_sun_in_two_places() {
        let features = wgpu::Features::all();
        let limits = wgpu::Limits {
            max_binding_array_elements_per_shader_stage: 1024,
            ..Default::default()
        };
        let binding = helio_mats::MaterialBindingConfig::from_capabilities(features, limits);
        for (rays, portals) in [None, Some(binding)]
            .into_iter()
            .zip([false, true])
            .chain([(None, true)])
        {
            let (source, snippets) = surface_shader(rays, portals);
            let source = helio_core::shader::resolve_with(&source, &snippets);
            let capabilities = naga::valid::Capabilities::all();
            let mut parser =
                naga::front::wgsl::Frontend::new_with_options(naga::front::wgsl::Options {
                    capabilities,
                    ..naga::front::wgsl::Options::new()
                });
            let module = parser
                .parse(&source)
                .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
                .validate(&module)
                .unwrap_or_else(|error| panic!("{error:?}"));

            // From above and from below (`water_suns`). Over rays each is a
            // whole traversal: 22 of them took a driver most of a minute.
            let fs_main = module.entry_points.iter().find(|e| e.name == "fs_main");
            let body = &fs_main.expect("it shades").function.body;
            assert_eq!(copies(&module, body, "water_light_reach"), 2);
        }
    }
}
