use super::*;

const EARTH: f64 = 6.371e6;

fn sea(radius: f64) -> RoundWater {
    RoundWater {
        row: 3,
        centre: DVec3::ZERO,
        radius,
        below: 30.0,
        above: 30.0,
        extent: Extent::Sea,
        waves: 0.5,
        caustics: true,
    }
}

/// Where on the waves the point toward `out` is, as the shader finds it.
fn on_waves(sea: &Rolled, out: DVec3, radius: f64) -> DVec2 {
    let q = sea.rotation.inverse() * out;
    let across = DVec2::new(q.x, q.z);
    let far = across.length().max(1e-300);
    sea.waves + across / far * radius * far.atan2(q.y)
}

/// Sailing leaves the waves where they are: a buoy a little off the course
/// keeps its place on them while the eye goes by.
#[test]
fn the_waves_stay_as_the_eye_goes_over_them() {
    for radius in [2_000.0, EARTH] {
        let step = |metres: f64| DQuat::from_rotation_x(metres / radius);
        let start = DVec3::Y;
        let buoy = step(300.0) * DQuat::from_rotation_z(20.0 / radius) * start;
        let mut sea = Rolled::at(0, start);
        let before = on_waves(&sea, buoy, radius);
        let mut furthest: f64 = 0.0;
        for metre in 0..600 {
            sea.roll(step(f64::from(metre)) * start, radius);
            let off = on_waves(&sea, buoy, radius).distance(before);
            furthest = furthest.max(off);
        }
        // What the map of a ball leaves: the cube of the distance over the
        // square of the radius.
        let bends = 300.0_f64.powi(3) / (radius * radius);
        assert!(furthest <= bends + 1e-3, "{radius}: {furthest} m");
    }
}

#[test]
fn the_map_begins_near_the_eye_wherever_that_is() {
    let mut sea = Rolled::at(0, DVec3::Y);
    let ups = [
        DVec3::X,
        -DVec3::X,
        DVec3::NEG_Y,
        DVec3::new(0.1, 0.2, -0.9),
    ];
    for up in ups.map(DVec3::normalize) {
        sea.roll(up, EARTH);
        assert!((sea.rotation * DVec3::Y).distance(up) < 1e-9);
        assert!(sea.rotation.is_normalized() && sea.waves.is_finite());
        // A step too short to go along for.
        let near = DQuat::from_rotation_arc(DVec3::Y, DVec3::new(1e-6, 1.0, 0.0).normalize());
        let was = sea.rotation;
        sea.roll(near * up, EARTH);
        assert_eq!(sea.rotation, was);
    }
}

#[test]
fn a_sea_is_drawn_to_its_horizon() {
    // From a deck 3 m up the horizon is 6.2 km off.
    assert!((horizon(EARTH, 3.0, 0.0) - 6_183.0).abs() < 1.0);
    // Waves of 5 m show over it from 8 km further.
    let over = horizon(EARTH, 3.0, 5.0) - horizon(EARTH, 3.0, 0.0);
    assert!(over > 7_900.0);
    // From far out it is half the planet.
    let half = horizon(EARTH, 1e12, 0.0) / EARTH;
    assert!((half - std::f64::consts::FRAC_PI_2).abs() < 1e-4);
    // From in the waves the surface is seen from below, however small the
    // planet is.
    assert_eq!(horizon(EARTH, -5.0, 2.0), SEEN_FROM_BELOW);
    assert!(horizon(500.0, -5.0, 2.0) < std::f64::consts::PI * 500.0);
}

fn planes(toward: DVec3) -> [[f32; 4]; 6] {
    let toward = toward.as_vec3();
    let view = glam::camera::rh::view::look_at_mat4(
        glam::Vec3::ZERO,
        toward,
        toward.any_orthonormal_vector(),
    );
    let projection = helio_core::depth::perspective(1.0, 1.0, 0.1);
    helio_core::depth::frustum_planes((projection * view).to_cols_array())
}

#[test]
fn round_water_reaches_the_views_that_can_show_it() {
    let seen = |round: RoundWater, eye: DVec3, toward: DVec3| {
        let from = From { origin: eye, eye };
        reach(&[round], &planes(toward), from, |_| 3.0)
    };
    let sea = sea(EARTH);
    let deck = DVec3::Y * (EARTH + 10.0);
    let below = seen(sea, deck, DVec3::NEG_Y);
    assert!(below.surface && below.caustics && !below.underwater);
    assert_eq!(seen(sea, DVec3::Y * 3.0 * EARTH, DVec3::Y), Reach::NONE);
    let dives = seen(sea, DVec3::X * (EARTH - 4.0), DVec3::X);
    assert!(dives.underwater && dives.surface);

    let lake = RoundWater {
        extent: Extent::Lake(Lake {
            rotation: DQuat::IDENTITY,
            half: DVec2::splat(50.0),
        }),
        ..sea
    };
    assert!(seen(lake, deck, DVec3::NEG_Y).surface);
    assert!(seen(lake, DVec3::Y * (EARTH - 4.0), DVec3::Y).underwater);
    // As low as the lake, but a long way round from it.
    assert_eq!(seen(lake, DVec3::X * (EARTH - 4.0), DVec3::X), Reach::NONE);
}
