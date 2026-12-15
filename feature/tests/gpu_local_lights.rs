//! Exercise Z-binned local light evaluation (`//!use light_list`,
//! `//!use light_zbins`) as `surface.wgsl` runs it, without atmosphere or sunlight.
use bytemuck::Zeroable;
use wgpu::util::DeviceExt;

/// Builds a minimal 1-tile `light_zbin_data` buffer indexing either one
/// directional row or one local row across all 64 z-bins.
fn zbin_buffer_for(row: u32, is_directional: bool) -> Vec<u32> {
    let prefix = helio_light_api::LIGHT_ZBIN_PREFIX_WORDS as usize;
    let mut words = vec![0u32; prefix + 4];
    words[0] = 1; // num_tiles_x
    words[1] = 1; // num_tiles_y
    words[2] = 4; // tile_shift (16 px)
    words[3] = 1; // words_per_tile
    words[4] = u32::from(is_directional); // dir_count
    words[5] = u32::from(!is_directional); // local_count
    words[6] = 0; // remapped_count
    words[7] = helio_light_api::LIGHT_ZBINS_COUNT;
    words[8] = 0.1f32.to_bits(); // z_near
    words[9] = (helio_light_api::LIGHT_ZBINS_COUNT as f32 / (1000.0f32 / 0.1).log2()).to_bits();
    words[10] = prefix as u32; // sorted_offset
    words[11] = (prefix + 1) as u32; // masks_offset
    words[12] = (prefix + 2) as u32; // remapped_offset
    if is_directional {
        words[helio_light_api::LIGHT_ZBIN_DIR_OFFSET as usize] = row;
    }
    for b in 0..helio_light_api::LIGHT_ZBINS_COUNT as usize {
        let base = helio_light_api::LIGHT_ZBIN_BINS_OFFSET as usize + b * 2;
        if is_directional {
            words[base] = 0xffff_ffff;
            words[base + 1] = 0;
        } else {
            words[base] = 0;
            words[base + 1] = 0;
        }
    }
    if !is_directional {
        words[prefix] = row; // sorted_indices[0] = row
        words[prefix + 1] = 1; // tile 0 bitmask bit 0 set
    }
    words
}

#[test]
fn local_lights_illuminate_water_without_a_sun() {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let Ok(adapter) = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
        else {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: water local lighting");
            return;
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .expect("test device");
        // Exercise the exact Z-bin + `light_arrival` evaluation path used in `surface.wgsl`.
        let source = r#"//!use helio_prelude
//!use light_list
//!use light_zbins
//!use frame_sky
@group(0) @binding(0) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(1) var<storage, read> light_zbin_data: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<vec4f, 2>;
@group(0) @binding(3) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(4) var<storage, read> cameras: array<Camera, 2>;

struct WaterLocalLighting {
    specular: vec3f,
    diffuse: vec3f,
}

fn eval_one(
    light: GpuLight, world_pos: vec3f, normal: vec3f, foam_normal: vec3f,
    view_dir: vec3f, no_v: f32, a2: f32, primary_sun: vec3f, acc: WaterLocalLighting,
) -> WaterLocalLighting {
    if light.color_intensity.w <= 0.0 || !helio_camera_sees_space(cameras[0], light_space(light)) {
        return acc;
    }
    if light.light_type == LIGHT_DIRECTIONAL {
        if sky_frame.planet.w >= 0.5 { return acc; }
        if dot(-normalize(light.direction_outer.xyz), primary_sun) > 0.9999 { return acc; }
    }
    let arrival = light_arrival(light, world_pos);
    var out = acc;
    out.diffuse += arrival.radiance * max(dot(foam_normal, arrival.L), 0.0) / HELIO_PI;
    let no_l = max(dot(normal, arrival.L), 0.0);
    if no_l <= 0.0 { return out; }
    let h = (arrival.L - view_dir) / max(length(arrival.L - view_dir), 1e-4);
    let no_h = max(dot(normal, h), 0.0);
    let vo_h = max(dot(-view_dir, h), 0.0);
    let d0 = no_h * no_h * (a2 - 1.0) + 1.0;
    let distribution = a2 / (HELIO_PI * d0 * d0);
    let visibility = 0.5 / (no_l * sqrt(no_v * no_v * (1.0 - a2) + a2)
        + no_v * sqrt(no_l * no_l * (1.0 - a2) + a2) + 1e-5);
    let fresnel = 0.02 + 0.98 * pow(1.0 - vo_h, 5.0);
    out.specular += arrival.radiance * distribution * visibility * fresnel * no_l;
    return out;
}

@compute @workgroup_size(1)
fn main() {
    let world_pos = vec3f(0.0);
    let normal = vec3f(0.0, 1.0, 0.0);
    let view_dir = vec3f(0.0, -1.0, 0.0);
    let no_v = max(dot(normal, -view_dir), 1e-4);
    let a = max(0.1, 0.015);
    let a2 = a * a;
    let primary_sun = vec3f(0.0, 1.0, 0.0);
    var lit = WaterLocalLighting(vec3f(0.0), vec3f(0.0));
    let h = light_zbin_header();
    for (var i = 0u; i < h.dir_count; i++) {
        lit = eval_one(lights[light_zbin_dir_index(i)], world_pos, normal, normal, view_dir, no_v, a2, primary_sun, lit);
    }
    if h.local_count > 0u && h.num_tiles_x > 0u && h.words_per_tile > 0u {
        let range = light_zbin_range(light_zbin_of(h, 2.0));
        if range.x <= range.y && range.x < h.local_count {
            let max_s = min(range.y, h.local_count - 1u);
            let tile = light_zbin_tile(h, vec2f(4.0, 4.0));
            for (var w = range.x >> 5u; w <= (max_s >> 5u); w++) {
                var mask = light_zbin_tile_word(h, tile, w, range.x, max_s);
                while mask != 0u {
                    let bit = countTrailingZeros(mask);
                    mask &= mask - 1u;
                    let light = lights[light_zbin_sorted_light(h, w * 32u + bit)];
                    lit = eval_one(light, world_pos, normal, normal, view_dir, no_v, a2, primary_sun, lit);
                }
            }
        }
    }
    output[0] = vec4f(lit.specular, 0.0);
    output[1] = vec4f(lit.diffuse, 0.0);
}
"#;
        let shader = helio_core::shader::module_with(
            &device,
            "Water local light regression",
            source,
            &[
                helio_light_api::LIGHT_LIST_SNIPPET,
                helio_light_api::LIGHT_ZBINS_SNIPPET,
                helio_frame_api::lighting::sky::SKY_SNIPPET,
            ],
        );
        let atmosphere = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: helio_frame_api::lighting::sky::SKY_FRAME_BYTES,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let cameras = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&[helio_core::GpuCameraUniforms::zeroed(); 2]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        // Two GpuLight rows: an empty row first also verifies stride and that
        // sparse SceneDB slots don't hide later live lights.
        let light_stride = std::mem::size_of::<helio_light_api::GpuLight>() as u64;
        let lights = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &vec![0u8; (light_stride * 2) as usize],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let zbin_words = zbin_buffer_for(1, false);
        let zbins = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&zbin_words),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 32,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 32,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: lights.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: zbins.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: atmosphere.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cameras.as_entire_binding(),
                },
            ],
        });
        let evaluate = |row: helio_light_api::GpuLight, is_dir: bool| -> [f32; 8] {
            let zwords = zbin_buffer_for(1, is_dir);
            queue.write_buffer(&zbins, 0, bytemuck::cast_slice(&zwords));
            queue.write_buffer(&lights, light_stride, bytemuck::bytes_of(&row));
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 32);
            queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                tx.send(r).unwrap();
            });
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            rx.recv().unwrap().unwrap();
            let data = readback.slice(..).get_mapped_range().unwrap();
            let result = bytemuck::cast_slice::<u8, f32>(&data).try_into().unwrap();
            drop(data);
            readback.unmap();
            result
        };
        let mut point = helio_light_api::GpuLight {
            position_range: [0.0, 2.0, 0.0, 10.0],
            direction_outer: [0.0, -1.0, 0.0, 0.8],
            color_intensity: [1.0, 0.0, 0.0, 4.0],
            light_type: 1,
            inner_angle: 0.9,
            ..Default::default()
        };
        let lit = evaluate(point, false);
        assert!(
            lit[0] > 0.0 && lit[4] > 0.0,
            "point light must light water and foam: {lit:?}"
        );
        assert_eq!([lit[1], lit[2], lit[5], lit[6]], [0.0; 4]);
        let mut farther = point;
        farther.position_range[1] = 4.0;
        let far = evaluate(farther, false);
        assert!(
            far[0] < lit[0] && far[4] < lit[4],
            "distance must attenuate light"
        );
        let mut spot = point;
        spot.light_type = 2;
        assert!(
            evaluate(spot, false)[0] > 0.0,
            "spotlight center must illuminate water"
        );
        spot.direction_outer[1] = 1.0;
        assert_eq!(
            evaluate(spot, false),
            [0.0; 8],
            "spot pointing away must not illuminate water"
        );
        // zero range, disabled, or along the primary sun (its own path)
        let mut zero_range = point;
        zero_range.position_range[3] = 0.0;
        assert_eq!(evaluate(zero_range, false), [0.0; 8]);
        let mut disabled = point;
        disabled.color_intensity[3] = 0.0;
        assert_eq!(evaluate(disabled, false), [0.0; 8]);
        let mut along_sun = point;
        along_sun.light_type = 0;
        assert_eq!(evaluate(along_sun, true), [0.0; 8]);
        point.position_range[1] = 11.0;
        assert_eq!(evaluate(point, false), [0.0; 8], "outside range");
        point.position_range[1] = 0.0;
        assert!(
            evaluate(point, false).iter().all(|v| v.is_finite()),
            "coincident light must remain finite"
        );
    });
}
