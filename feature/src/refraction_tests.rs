//! The surface shader's own refraction against Snell's law: where on the ground
//! a ray from above goes, and what of the sky one from below meets.

use glam::{Vec3, Vec4};
use helio_core::{CommandRecorder, GpuCameraUniforms};
use wgpu::util::DeviceExt;

const INDEX: f32 = 1.333;
const DEEP: f32 = 1.5;
const EYE: Vec3 = Vec3::new(0.0, 6.0, 0.0);
const RAYS: usize = 16;

/// For each of `asked`, the angle between a ray and the upright: where on
/// screen the shader takes a pixel at such an angle to be, once the ray is
/// `DEEP` under water; then the way out of the water at that angle.
const PROBE: &str = r#"
@group(1) @binding(0) var<storage, read> asked: array<vec4f, 16>;
@group(1) @binding(1) var<storage, read_write> found: array<vec4f, 32>;
@compute @workgroup_size(1) fn cs_probe() {
    water_up_here = vec3f(0.0, 1.0, 0.0);
    var vol: WaterVolume;
    vol.sim_params.x = asked[0].z;
    for (var i = 0u; i < 16u; i++) {
        let sine = sin(asked[i].x);
        let cosine = cos(asked[i].x);
        let eye = cameras[0].position_near.xyz;
        let down = vec3f(0.0, -cosine, -sine);
        let enters = eye + down * (eye.y / cosine);
        let clip = cameras[0].view_proj * vec4f(enters, 1.0);
        let uv = vec2f(0.5, -0.5) * clip.xy / clip.w + 0.5;
        let bend = water_bend(vol, enters, down, water_up_here, 1.0);
        found[i] = vec4f(water_refracted_uv(uv, bend, asked[0].y / cosine), uv);
        found[16u + i] = water_escape(-water_up_here, -down, 1e-4, vol.sim_params.x);
    }
}
"#;

fn camera() -> GpuCameraUniforms {
    let view = glam::camera::rh::view::look_at_mat4(EYE, Vec3::new(0.0, 0.0, -6.0), Vec3::Y);
    let proj = helio_core::depth::perspective(1.8, 1.0, 0.1);
    GpuCameraUniforms::new(view, proj, EYE, 0.1, 1000.0, 0, [0.0; 2], proj * view)
}

fn on_screen(point: Vec3) -> [f32; 2] {
    let clip = glam::Mat4::from_cols_array(&camera().view_proj) * Vec4::from((point, 1.0));
    [0.5 + 0.5 * clip.x / clip.w, 0.5 - 0.5 * clip.y / clip.w]
}

/// The shader's answers for rays at `degrees` from the upright.
fn ask(degrees: [f32; RAYS]) -> Vec<[f32; 4]> {
    let asked = degrees.map(|degrees| [degrees.to_radians(), DEEP, INDEX, 0.0]);
    run(PROBE, &asked)
}

/// What `probe`, a compute shader over the surface's, finds for `asked`.
pub(crate) fn run(probe: &str, asked: &[[f32; 4]; RAYS]) -> Vec<[f32; 4]> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
        .expect("GPU adapter required");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .expect("GPU device");
    let (surface, snippets) =
        crate::sun_reach::SunReach::maps(&device).surface_shader(&device, false);
    let source = format!("{surface}\n{probe}");
    let shader = helio_core::shader::module_with(&device, "Refraction probe", &source, &snippets);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("cs_probe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let storage = |contents: &[u8], more| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage: wgpu::BufferUsages::STORAGE | more,
        })
    };
    let camera = camera();
    let cameras = storage(
        bytemuck::cast_slice(&[camera, camera]),
        wgpu::BufferUsages::UNIFORM,
    );
    let asked = storage(bytemuck::cast_slice(asked), wgpu::BufferUsages::empty());
    let found = storage(&[0; RAYS * 32], wgpu::BufferUsages::COPY_SRC);
    let back = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: found.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = |index, buffers: &[&wgpu::Buffer]| {
        let entries: Vec<_> = (0..)
            .zip(buffers)
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(index),
            entries: &entries,
        })
    };
    let groups = [group(0, &[&cameras]), group(1, &[&asked, &found])];
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut commands = CommandRecorder::from_encoder(&mut encoder);
        let mut pass = commands.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        for (index, group) in (0..).zip(&groups) {
            pass.set_bind_group(index, group, &[]);
        }
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&found, 0, &back, 0, back.size());
    queue.submit([encoder.finish()]);
    back.slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.expect("mapped"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the readback");
    let bytes = back.slice(..).get_mapped_range().expect("mapped").to_vec();
    bytemuck::pod_collect_to_vec(&bytes)
}

/// Degrees in the air, and in water with this index (the sine over 1.333).
const REFERENCE: [(f32, f32); 5] = [
    (0.0, 0.0),
    (15.0, 11.20),
    (30.0, 22.03),
    (45.0, 32.04),
    (60.0, 40.52),
];

/// The ground under water is seen where the light from it comes: nearer than
/// straight on, by the angles that water bends light to.
#[test]
fn the_ground_is_seen_through_water_where_snells_law_has_it() {
    let mut degrees = [0.0; RAYS];
    for (asked, (above, _)) in degrees.iter_mut().zip(REFERENCE) {
        *asked = above;
    }
    let found = ask(degrees);
    for (&[x, y, _, straight], (above, under)) in found.iter().zip(REFERENCE) {
        let along = |degrees: f32| degrees.to_radians().tan();
        let ground = Vec3::new(0.0, -DEEP, -along(above) * EYE.y - along(under) * DEEP);
        let told = on_screen(ground);
        println!("{above} degrees: {y}, {told:?} by Snell, {straight} straight on");
        assert!((x - told[0]).abs() < 1e-4 && (y - told[1]).abs() < 1e-3);
        assert!(above == 0.0 || y > straight + 0.005, "nearer, so lower");
    }
}

/// From under water the whole sky is in a cone of 48.6 degrees about the
/// upright. A ray inside it goes on as Snell's law has it, one outside of it
/// is thrown back.
#[test]
fn the_sky_is_in_snells_window_from_below() {
    let mut degrees = [60.0; RAYS];
    for (asked, (_, under)) in degrees.iter_mut().zip(REFERENCE) {
        *asked = under;
    }
    degrees[5] = 48.3;
    degrees[6] = 48.9;
    let found = &ask(degrees)[RAYS..];
    for (&[_, up, ahead, share], (above, under)) in found.iter().zip(REFERENCE) {
        // (Up through the surface, the ray goes the other way along z.)
        let out = ahead.abs().atan2(up).to_degrees();
        println!("{under} degrees: {out} in the air, {share} of the light");
        assert!((out - above).abs() < 0.1);
        assert!(share > 0.9);
    }
    assert!(found[5][3] > 0.0, "just inside the window");
    assert_eq!(found[6][3], 0.0, "just outside");
    assert_eq!(found[7][3], 0.0);
}
