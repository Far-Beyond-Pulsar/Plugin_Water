//! Which side of a curled wave the surface shader puts an eye on.

/// For each of `asked` (a phase of the wave at the eye, and how much of its
/// curl there is), and 16 heights over the eye's place: whether an eye at that
/// height is under water, a bit for each.
const PROBE: &str = r#"
@group(1) @binding(0) var<storage, read> asked: array<vec4f, 16>;
@group(1) @binding(1) var<storage, read_write> found: array<vec4f, 32>;
@compute @workgroup_size(1) fn cs_probe() {
    _ = cameras[0].position_near.x;
    for (var i = 0u; i < 16u; i++) {
        var wave: ShoreWave;
        wave.first_train = vec4f(1.0, 0.2, 1.0, asked[i].x);
        wave.drawn_out = 1.0;
        wave.direction = vec2f(1.0, 0.0);
        wave.curl = 1.0;
        var under = 0u;
        var turns = 0u;
        var was = true;
        // From 4 m under where the water is without the curl to 4 m over it.
        for (var step = 0; step < 400; step++) {
            let y = -4.0 + 0.02 * f32(step) + 0.001;
            let is = y < shore_curled_surface(wave, asked[i].y, 0.0, y);
            if is { under += 1u; }
            if is != was { turns += 1u; }
            was = is;
        }
        found[i] = vec4f(f32(turns), f32(under), select(0.0, 1.0, was), 0.0);
    }
}
"#;

/// A curl folds the surface: going up from deep in a wave that throws its lip
/// there is water, the air under the lip, the water of the lip and the sky. A
/// wave that does not curl has one surface, where it was.
#[test]
fn an_eye_under_a_lip_is_in_the_air() {
    let phases: [[f32; 4]; 16] = std::array::from_fn(|i| [-1.6 + 0.12 * i as f32, 1.0, 0.0, 0.0]);
    let curled = &crate::refraction_tests::run(PROBE, &phases)[..16];
    let level = phases.map(|[phase, ..]| [phase, 0.0, 0.0, 0.0]);
    let level = &crate::refraction_tests::run(PROBE, &level)[..16];
    for (&[turns, under, sky, _], [phase, ..]) in level.iter().zip(phases) {
        assert_eq!((turns, sky), (1.0, 0.0), "phase {phase}");
        assert!((under - 200.0).abs() <= 1.0, "phase {phase}: {under}");
    }
    let mut folded = 0;
    for (&[turns, _, sky, _], [phase, ..]) in curled.iter().zip(phases) {
        println!("phase {phase}: {turns} surfaces");
        // Under water at the bottom, in the air at the top.
        assert_eq!((turns as u32 % 2, sky), (1, 0.0), "phase {phase}");
        folded += u32::from(turns >= 3.0);
    }
    assert!(folded >= 2, "no water over the air under a lip");
}
