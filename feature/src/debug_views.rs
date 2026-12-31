//! The renderer's debug views of the water: its depth, its flow, its waves and
//! where it meets what is around it. Each paints the surfaces in place of
//! `fs_main`, by a pipeline of its own that is made when the view is first
//! asked for.

use helio_core::shader::DeferredRender;
use helio_core::{DebugViewDescriptor, DebugViewLegend, DebugViewLegendStop};

use crate::pipeline::surface_pipeline_for;

/// The first view's mode; the others follow it as [`VIEWS`] lists them.
pub const WATER_DEPTH_VIEW: u32 = 80;
pub const WATER_FLOW_VIEW: u32 = 81;
pub const WATER_WAVES_VIEW: u32 = 82;
pub const WATER_BOUNDS_VIEW: u32 = 83;

pub(crate) const CATEGORY: &str = "Water";

pub(crate) static VIEWS: &[DebugViewDescriptor] = &[
    DebugViewDescriptor {
        name: "Water Depth",
        debug_mode: WATER_DEPTH_VIEW,
        description: "How deep the water is under each pixel of its surface",
    },
    DebugViewDescriptor {
        name: "Water Flow",
        debug_mode: WATER_FLOW_VIEW,
        description: "How fast rivers flow. Seas and lakes, whose waves move without a current, are dark",
    },
    DebugViewDescriptor {
        name: "Water Waves",
        debug_mode: WATER_WAVES_VIEW,
        description: "How far the waves stand above or below the water at rest",
    },
    DebugViewDescriptor {
        name: "Water Bounds",
        debug_mode: WATER_BOUNDS_VIEW,
        description: "Where a water ends, where its waves feel the ground, and where things in it change its surface",
    },
];

const fn stop(label: &'static str, color: [u8; 3]) -> DebugViewLegendStop {
    DebugViewLegendStop { label, color }
}

/// The views' scales. The shader has its colours from here ([`ramps`]).
static LEGENDS: [DebugViewLegend; 4] = [
    DebugViewLegend {
        title: "Water depth",
        unit: "metres",
        stops: &[
            stop("0", [250, 240, 190]),
            stop("1", [120, 215, 170]),
            stop("4", [35, 150, 195]),
            stop("16", [35, 75, 165]),
            stop("64+", [25, 20, 80]),
        ],
    },
    DebugViewLegend {
        title: "Water flow",
        unit: "metres a second",
        stops: &[
            stop("0", [15, 15, 40]),
            stop("1", [110, 30, 130]),
            stop("2", [215, 60, 90]),
            stop("4", [250, 155, 50]),
            stop("8+", [250, 250, 165]),
        ],
    },
    DebugViewLegend {
        title: "Water waves",
        unit: "metres above rest",
        stops: &[
            stop("-2", [25, 60, 170]),
            stop("-1", [120, 170, 230]),
            stop("0", [240, 240, 240]),
            stop("1", [240, 150, 110]),
            stop("2", [175, 25, 35]),
        ],
    },
    DebugViewLegend {
        title: "Water bounds",
        unit: "",
        stops: &[
            stop("Open water", [40, 70, 130]),
            stop("Feels ground", [60, 160, 120]),
            stop("Can change", [130, 100, 190]),
            stop("Changed", [235, 110, 60]),
            stop("Edge", [250, 230, 60]),
        ],
    },
];

pub(crate) fn legend(mode: u32) -> Option<DebugViewLegend> {
    LEGENDS.get(view_of(mode)?).copied()
}

fn view_of(mode: u32) -> Option<usize> {
    VIEWS.iter().position(|view| view.debug_mode == mode)
}

/// The scales' colours as WGSL, for `fs_view` (`surface.wgsl`).
pub(crate) fn ramps() -> String {
    let linear = |byte: u8| {
        let encoded = f32::from(byte) / 255.0;
        if encoded <= 0.04045 {
            encoded / 12.92
        } else {
            ((encoded + 0.055) / 1.055).powf(2.4)
        }
    };
    let colours = LEGENDS.iter().flat_map(|legend| legend.stops).map(|stop| {
        let [r, g, b] = stop.color.map(linear);
        format!("vec3f({r:?}, {g:?}, {b:?})")
    });
    let colours: Vec<_> = colours.collect();
    format!(
        "\nconst WATER_VIEW_COLOURS = array<vec3f, {}>({});\n",
        colours.len(),
        colours.join(", ")
    )
}

/// The surfaces' pipelines while a view is on.
pub(crate) struct WaterViews {
    view: Option<usize>,
    layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    made: Option<(usize, [DeferredRender; 2])>,
}

impl WaterViews {
    pub(crate) fn new(
        layout: wgpu::PipelineLayout,
        shader: wgpu::ShaderModule,
        format: wgpu::TextureFormat,
    ) -> Self {
        Self {
            view: None,
            layout,
            shader,
            format,
            made: None,
        }
    }

    pub(crate) fn set_mode(&mut self, mode: u32) {
        self.view = view_of(mode);
    }

    /// What paints the flat surfaces and the meshes, if a view is on.
    pub(crate) fn pipelines(&mut self, device: &wgpu::Device) -> Option<&[DeferredRender; 2]> {
        let Some(view) = self.view else {
            self.made = None;
            return None;
        };
        if self.made.as_ref().is_none_or(|(made, _)| *made != view) {
            let constants = [("WATER_VIEW", view as f64)];
            let grid = crate::surface_draws::vertex_buffers();
            let mesh = crate::surface_draws::mesh_vertex_buffers();
            let made = [("vs_main", &grid[..]), ("vs_mesh", &mesh[..])].map(|vertex| {
                surface_pipeline_for(
                    device,
                    &self.layout,
                    &self.shader,
                    self.format,
                    "Water Debug View Pipeline",
                    vertex,
                    ("fs_view", &constants),
                )
            });
            self.made = Some((view, made));
        }
        self.made.as_ref().map(|(_, made)| made)
    }
}
