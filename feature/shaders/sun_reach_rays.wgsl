// How much of a light the frame's meshes let through to the water, by one ray
// (`//!use water_light_reach` of a frame that draws no shadow maps, with
// `helio_mesh_api::RayOccluders` at group 1 and `//!use light_rays`). Glass
// tints it.
fn water_light_reach(light: GpuLight, arrival: LightIncidence, p: vec3f) -> vec3f {
    if !light_traces_shadows(light) { return vec3f(1.0); }
    let ray = light_shadow_ray(light, arrival, p, 0.0, scene_surface_offset(p, 0.0));
    let cull = mesh_ray_cull(ray);
    if ray.t_max <= 0.0 || cull.x == 0u { return vec3f(1.0); }
    return mesh_ray_through(ray, 0u, cull).through;
}
