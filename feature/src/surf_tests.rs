use super::*;
use crate::ocean_fft::WaveTrain;

const CELL: f64 = 8.0;

/// A shore with bays, `x` and `z` metres along: a metre deeper every 25 m.
fn depth(x: f64, z: f64) -> f64 {
    (x - 30.0 * (z / 90.0).sin()) / 25.0
}

/// The map of it that begins at point `first`.
fn map(first: [i64; 2]) -> BedMap {
    map_of(CELL, first)
}

/// The same, `cell` metres from point to point.
fn map_of(cell: f64, first: [i64; 2]) -> BedMap {
    let at = |index: usize, k: usize| (index as i64 + first[k]) as f64 * cell;
    let depths: Vec<f32> = (0..SIDE * SIDE)
        .map(|index| depth(at(index % SIDE, 0), at(index / SIDE, 1)) as f32)
        .collect();
    BedMap {
        anchor: DVec3::ZERO,
        at: first.map(|first| -first as f64),
        ways: [DVec3::X, DVec3::Z].map(|way| way / cell),
        breakers: Breakers::of(&depths, cell, first.map(|first| first as f64 * cell), 0),
        depths: depths.into(),
    }
}

/// What the fields of `map` say at a place on one of their points.
fn field(map: &BedMap, place: [i64; 2]) -> [f32; 4] {
    let breakers = map.breakers.as_ref().expect("it has a coast");
    let n = SHORE_MAP_SIZE as i64;
    let [x, z] = [0, 1].map(|k| place[k] - (breakers.begins[k] / (CELL / 4.0)) as i64);
    breakers.fields[(z * n + x) as usize]
}

/// Waves run to the shore, the longer the further off, and higher where it is
/// shallow. There are none far out, nor by the map's edge.
#[test]
fn waves_run_to_the_shore() {
    let map = map([-64, -64]);
    // Places are counted by the fields' points, 2 m apart.
    let mut last = 0.0;
    for x in [20, 30, 40, 50] {
        let [time, way_x, way_z, higher] = field(&map, [x, 0]);
        assert!(time > last, "{x}: {time}");
        last = time;
        assert!(way_x < -0.6 && way_z.abs() < 0.6, "{x}: {way_x} {way_z}");
        assert!(higher > 1.0, "{x}: {higher}");
    }
    let share = |place| {
        let [_, x, z, _] = field(&map, place);
        x.hypot(z)
    };
    assert!(share([20, 0]) > 0.95);
    assert_eq!(share([120, 0]), 0.0);
    assert_eq!(share([20, 255]), 0.0);
}

/// The map goes on with the eye, and every wave near the eye stays where it is.
#[test]
fn breakers_stay_where_they_are_as_the_map_goes_on() {
    let was = map([-64, -64]);
    for first in [[-47, -64], [-64, -47], [-81, -81]] {
        let is = map(first);
        // As far as breakers are drawn in full (`SURF_FADES`) from the eye,
        // which is between the two.
        for x in (-10..80).step_by(3) {
            for z in (-90..90).step_by(7) {
                let [a, b] = [&was, &is].map(|map| field(map, [x, z]));
                let share = a[1].hypot(a[2]);
                if share < 0.05 {
                    continue;
                }
                // A radian is a sixth of a wave; these come every 5 s or so.
                assert!((a[0] - b[0]).abs() < 0.02, "{x} {z}: {a:?} {b:?}");
                for k in 1..4 {
                    assert!((a[k] - b[k]).abs() < 0.03, "{x} {z}: {a:?} {b:?}");
                }
            }
        }
    }
}

/// Where the narrow map ends the wide one goes on with the same waves.
#[test]
fn the_maps_tell_of_the_same_waves() {
    let maps = [map([-64, -64]), map_of(4.0 * CELL, [-64, -64])];
    // Between the points of the fields, as `surf_told` in the shader.
    let told = |level: usize, place: [f64; 2]| -> [f64; 4] {
        let map = &maps[level];
        let breakers = map.breakers.as_ref().expect("it has a coast");
        let at = map.point(DVec3::new(place[0], 0.0, place[1]));
        let at = at.map(|at| (at + 0.5) * FINER as f64 - 0.5);
        let mut told = [0.0; 4];
        for corner in 0..4 {
            let to = [corner % 2, corner / 2];
            let part = |k: usize| 1.0 - (at[k].floor() + to[k] as f64 - at[k]).abs();
            let [x, y] = [0, 1].map(|k| at[k] as usize + to[k]);
            let field = breakers.fields[y * SHORE_MAP_SIZE as usize + x];
            for (told, field) in told.iter_mut().zip(field) {
                *told += part(0) * part(1) * f64::from(field);
            }
        }
        told
    };
    let mut all = Vec::new();
    for x in (24..200).step_by(8) {
        for z in (-240..=240).step_by(24) {
            let (x, z) = (f64::from(x), f64::from(z));
            let place = [x + 30.0 * (z / 90.0).sin(), z];
            let [near, far] = [0, 1].map(|level| told(level, place));
            let share = near[1].hypot(near[2]);
            if share < 0.3 {
                continue;
            }
            let along = (near[1] * far[1] + near[2] * far[2]) / (share * far[1].hypot(far[2]));
            assert!(along > 0.98, "{x} {z}: {near:?} {far:?}");
            assert!((near[3] - far[3]).abs() < 0.3, "{x} {z}: {near:?} {far:?}");
            all.push((near[0] - far[0]).abs());
        }
    }
    assert!(all.len() > 100, "{}", all.len());
    // Seconds; the waves come every 5 to 14.
    let mean = all.iter().sum::<f64>() / all.len() as f64;
    let most = all.iter().copied().fold(0.0, f64::max);
    assert!(mean < 1.5 && most < 2.0, "{mean} {most}");
}

#[test]
fn a_map_without_a_coast_has_no_breakers() {
    assert!(Breakers::of(&[3.0; SIDE * SIDE], CELL, [0.0; 2], 0).is_none());
    assert!(Breakers::of(&[-3.0; SIDE * SIDE], CELL, [0.0; 2], 0).is_none());
}

/// Breakers come slowly, are changed at once where their points stay, and go
/// before others come that lie on other points.
#[test]
fn breakers_come_and_go_slowly() {
    let bed = |map: Option<BedMap>| {
        [WaterBed {
            row: 3,
            maps: [map, None, None],
        }]
    };
    let first = map([-64, -64]);
    let mut surf = Surf::default();
    let mut share = |bed: &[WaterBed], seconds: f32| {
        surf.go_on(bed, seconds);
        let held = surf.held.first();
        let narrowest = held.and_then(|held| held.maps[0].as_ref());
        narrowest.map(|held| (held.share, held.breakers.line, held.breakers.begins[0]))
    };
    assert!(share(&bed(Some(first.clone())), 0.0).unwrap().0 < 0.01);
    assert!(share(&bed(Some(first.clone())), 0.5 * COMES).unwrap().0 < 0.6);
    share(&bed(Some(first)), COMES);
    let next = map([-47, -64]);
    let is = share(&bed(Some(next.clone())), 0.0).unwrap();
    assert_eq!(is, (1.0, 0, -47.0 * CELL));
    let mut other = next;
    other.breakers.as_mut().unwrap().line = 1;
    let is = share(&bed(Some(other.clone())), 0.5 * COMES).unwrap();
    assert!(is.1 == 0 && is.0 < 0.6, "{is:?}");
    let is = share(&bed(Some(other)), 0.6 * COMES).unwrap();
    assert!(is.1 == 1 && is.0 < 0.7, "{is:?}");
    assert_eq!(share(&bed(None), 2.0 * COMES), None);
}

/// A sea that grows does not make the breakers leap.
#[test]
fn the_period_follows_the_seas() {
    let sea = |height: f32, period: f32| OceanSpectrum {
        trains: Some(
            [(height, period, 90.0), (0.0, 0.0, 0.0)].map(|(height, period, toward)| WaveTrain {
                height,
                period,
                toward_degrees: toward,
            }),
        ),
        ..OceanSpectrum::default()
    };
    let mut clock = Clock::default();
    let [before, about] = clock.go_on(&sea(2.0, 6.0), 0.0);
    assert!((before[0] - std::f32::consts::TAU / 6.0).abs() < 1.0e-5);
    assert!(
        about[1] > 0.999 && (about[2] - 1.0).abs() < 1.0e-6,
        "{about:?}"
    );
    let [after, _] = clock.go_on(&sea(4.0, 9.0), 0.1);
    assert!((after[0] - before[0]).abs() < 0.01);
    let [after, _] = clock.go_on(&sea(4.0, 9.0), 10.0 * FOLLOWS);
    assert!((after[0] - std::f32::consts::TAU / 9.0).abs() < 1.0e-3);
    // No sea, no breakers.
    let [often, about] = Clock::default().go_on(&sea(0.0, 0.0), 1.0);
    assert!(about[2] == 0.0 && often[0].is_finite());
}
