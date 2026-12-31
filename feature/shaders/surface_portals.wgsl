// What the surface binds of the frame's portals (`helio_portal_api`), where the
// device has room for it: added to `surface.wgsl`.
@group(0) @binding(38) var<storage, read> portal_chains: array<GpuPortalChain>;
@group(0) @binding(39) var<storage, read> portal_stages: array<GpuPortalStage>;
@group(0) @binding(40) var portal_mask: texture_2d<u32>;
