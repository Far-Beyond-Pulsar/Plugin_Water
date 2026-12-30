//! How high the sea's waves are, how long and which way they go, read back
//! from the fields that the surface is drawn from.

use glam::{DVec2, DVec3};
use helio_core::CommandRecorder;
use helio_pass_water_sim::ocean_fft::{
    OceanFft, OceanSpectrum, WaveTrain, CASCADE_LENGTHS, FFT_SIZE,
};

const CASCADES: usize = CASCADE_LENGTHS.len();
const TEXELS: usize = (FFT_SIZE * FFT_SIZE) as usize;

const READ: &str = r#"
@group(0) @binding(0) var waves: texture_2d_array<f32>;
@group(0) @binding(1) var slopes: texture_2d_array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>>;
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = textureDimensions(waves).x;
    let slope = textureLoad(slopes, id.xy, id.z, 0).xy;
    let wave = textureLoad(waves, id.xy, id.z, 0);
    let at = (id.z * n + id.y) * n + id.x;
    out[at] = vec4(wave.y, slope, 0.0);
    out[at + n * n * textureNumLayers(waves)] = wave;
}
"#;

struct Sea {
    device: wgpu::Device,
    queue: wgpu::Queue,
    ocean: OceanFft,
    read: wgpu::ComputePipeline,
    /// How far the waves moved each point, per cascade ([`Self::after`]).
    moved: Vec<Field>,
}

/// Height, then its slope along x and z, at each texel.
type Field = Vec<[f32; 4]>;

impl Sea {
    fn new() -> Self {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("GPU adapter required");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .expect("GPU device");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(READ.into()),
        });
        let read = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let ocean = OceanFft::new(&device);
        Self {
            device,
            queue,
            ocean,
            read,
            moved: Vec::new(),
        }
    }

    /// The waves `seconds` later, per cascade.
    fn after(&mut self, seconds: f32) -> Vec<Field> {
        self.ocean.prepare(&self.queue, seconds, true);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.ocean
            .execute(&mut CommandRecorder::from_encoder(&mut encoder));
        let size = (2 * CASCADES * TEXELS * 16) as u64;
        let out = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let back = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let texture = wgpu::BindingResource::TextureView;
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.read.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: texture(self.ocean.displacement_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: texture(self.ocean.slopes_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.read);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(FFT_SIZE / 8, FFT_SIZE / 8, 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &back, 0, size);
        self.queue.submit([encoder.finish()]);
        back.slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.expect("mapped"));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the readback");
        let bytes = back.slice(..).get_mapped_range().expect("mapped").to_vec();
        let all: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&bytes);
        let mut fields: Vec<Field> = all.chunks(TEXELS).map(<[_]>::to_vec).collect();
        self.moved = fields.split_off(CASCADES);
        fields
    }
}

/// The significant height of waves: four times their standard deviation.
fn height(waves: &[Field]) -> f32 {
    let squares = |field: &Field| field.iter().map(|at| at[0] * at[0]).sum::<f32>();
    4.0 * (waves.iter().map(squares).sum::<f32>() / TEXELS as f32).sqrt()
}

/// Which way they go: where a crest passes, the water falls ahead of it.
/// (Along x, then z; as long as the waves are high and steep.)
fn goes(before: &[Field], after: &[Field]) -> [f32; 2] {
    let mut way = [0.0; 2];
    for (before, after) in before.iter().flatten().zip(after.iter().flatten()) {
        let rises = after[0] - before[0];
        way[0] -= rises * (before[1] + after[1]);
        way[1] -= rises * (before[2] + after[2]);
    }
    way
}

const CALM: WaveTrain = WaveTrain {
    height: 0.0,
    period: 5.0,
    toward_degrees: 0.0,
};

/// The mean energy of several seas of `trains`, as a height.
fn mean_height(sea: &mut Sea, trains: [WaveTrain; 2]) -> f32 {
    let seas = 8;
    let energy: f32 = (0..seas)
        .map(|seed| {
            sea.ocean.set_spectrum(OceanSpectrum {
                trains: Some(trains),
                seed,
                ..Default::default()
            });
            height(&sea.after(1.0)).powi(2)
        })
        .sum();
    (energy / seas as f32).sqrt()
}

/// The sea is as high as it is told to be: a ripple, a breeze, a storm, a swell
/// and both at once.
#[test]
fn the_waves_are_as_high_as_they_are_told_to_be() {
    let mut sea = Sea::new();
    let train = |height, period| WaveTrain {
        height,
        period,
        toward_degrees: 30.0,
    };
    for (trains, high) in [
        ([train(0.1, 1.2), CALM], 0.1),
        ([train(1.0, 4.5), CALM], 1.0),
        ([train(8.0, 12.0), CALM], 8.0),
        ([CALM, train(2.0, 11.0)], 2.0),
        ([train(3.0, 7.0), train(4.0, 12.0)], 5.0),
        ([CALM, CALM], 0.0),
    ] {
        let is = mean_height(&mut sea, trains);
        println!("told {high} m: {is:.3} m");
        // A storm's longest waves go three times into the largest field, so
        // few of them make up its height: over eight seas that is known to a
        // tenth.
        assert!((is - high).abs() <= 0.12 * high, "{high}: {is}");
    }
}

/// They go where they are told to, and a sea of another wind is the same waves
/// at other heights: it changes without a jump.
#[test]
fn the_waves_go_where_they_are_told_to() {
    let mut sea = Sea::new();
    let set = |sea: &mut Sea, height, toward_degrees| {
        let train = WaveTrain {
            height,
            period: 6.0,
            toward_degrees,
        };
        sea.ocean.set_spectrum(OceanSpectrum {
            trains: Some([train, CALM]),
            ..Default::default()
        });
    };
    for toward in [0.0f32, 90.0, 200.0, -45.0] {
        set(&mut sea, 2.0, toward);
        let before = sea.after(0.0);
        let [x, z] = goes(&before, &sea.after(0.1));
        let is = z.atan2(x).to_degrees();
        let off = (is - toward + 540.0).rem_euclid(360.0) - 180.0;
        println!("told {toward}: {is:.1}");
        assert!(off.abs() < 12.0, "{toward}: {is}");
    }

    set(&mut sea, 2.0, 0.0);
    let before = sea.after(0.0);
    set(&mut sea, 2.1, 3.0);
    let after = sea.after(0.0);
    let mut moved = before.clone();
    for (moved, after) in moved.iter_mut().flatten().zip(after.iter().flatten()) {
        moved[0] -= after[0];
    }
    let share = height(&moved) / height(&before);
    println!("a sea 5% higher that turned 3 degrees differs by {share:.3}");
    assert!(share < 0.15, "{share}");
}

/// How far `cascade` moves the point `at`, as the surface's shader samples it.
fn sampled(field: &Field, cascade: usize, at: DVec2) -> DVec3 {
    let texel = at / f64::from(CASCADE_LENGTHS[cascade]) * f64::from(FFT_SIZE) - 0.5;
    let (first, part) = (texel.floor(), texel - texel.floor());
    let of = |x: i64, z: i64| {
        let wrap = |at: f64, by: i64| (at as i64 + by).rem_euclid(FFT_SIZE.into()) as usize;
        let [x, y, z, _] = field[wrap(first.y, z) * FFT_SIZE as usize + wrap(first.x, x)];
        DVec3::new(x.into(), y.into(), z.into())
    };
    let row = |z| of(0, z).lerp(of(1, z), part.x);
    row(0).lerp(row(1), part.y)
}

/// What floats is carried by the waves that are drawn: those that are reckoned
/// without a graphics card stand where the drawn ones do, at the same time.
#[test]
fn what_floats_is_told_of_the_waves_that_are_drawn() {
    use helio_water_api::waves::Waves;
    let mut sea = Sea::new();
    let train = |height, period, toward_degrees| WaveTrain {
        height,
        period,
        toward_degrees,
    };
    for (trains, seconds) in [
        (None, 3.1),
        (Some([train(4.0, 9.0, 40.0), train(1.5, 13.0, 250.0)]), 60.7),
        (Some([train(0.6, 3.5, 170.0), CALM]), 200.0),
    ] {
        let spectrum = OceanSpectrum {
            trains,
            ..Default::default()
        };
        sea.ocean.set_spectrum(spectrum);
        sea.after(seconds);
        let now = Waves::new(spectrum).at(sea.ocean.time().into());
        let (mut all, mut off) = (0.0, 0.0);
        let places = 4000;
        for place in 0..places {
            let still = DVec2::new(f64::from(place) * 17.31, f64::from(place) * -5.77);
            // The ripples of the two smallest are not felt.
            let moved: DVec3 = (0..2)
                .map(|cascade| sampled(&sea.moved[cascade], cascade, still))
                .sum();
            let told = now.over(still + DVec2::new(moved.x, moved.z), [1.0; 2]);
            let told = told[0].height + told[1].height;
            all += moved.y * moved.y;
            off += (told - moved.y).powi(2);
        }
        let [high, off] = [all, off].map(|sum| 4.0 * (sum / f64::from(places)).sqrt());
        println!("{high:.2} m high, off by {off:.3} m");
        // The shortest waves of the largest patch are four of its points long, where
        // straight lines between them cut the crests.
        assert!(off < 0.12 * high, "{trains:?}: {off} of {high}");
    }
}
