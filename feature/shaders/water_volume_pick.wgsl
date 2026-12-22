// Which volume's row an effect takes at a place (marker `water_pick`). A
// shader that includes it binds the rows as `volumes: array<WaterVolume>`.
// Every pick answers `WATER_MAX_VOLUMES` when no volume is there, and ends at
// the first answer, so one volume costs one row.

// The volume lying over `point`: the first that holds it below its rest
// surface, the order `underwater_fog.wgsl` takes them in.
fn water_volume_over(point: vec3f) -> u32 {
    for (var i = 0u; i < water_volume_rows(arrayLength(&volumes)); i++) {
        if water_volume_contains(volumes[i], point) && point.y < volumes[i].bounds_max.w {
            return i;
        }
    }
    return WATER_MAX_VOLUMES;
}

// The volume the eye is in: the one over it, else (an eye in a crest, above
// every rest height) the one with the highest surface that holds it.
fn water_volume_of_eye(eye: vec3f) -> u32 {
    let over = water_volume_over(eye);
    if over < WATER_MAX_VOLUMES {
        return over;
    }
    var highest = WATER_MAX_VOLUMES;
    var rest = 0.0;
    for (var i = 0u; i < water_volume_rows(arrayLength(&volumes)); i++) {
        if water_volume_contains(volumes[i], eye)
            && (highest == WATER_MAX_VOLUMES || volumes[i].bounds_max.w > rest) {
            highest = i;
            rest = volumes[i].bounds_max.w;
        }
    }
    return highest;
}

// The volume whose flat surface lies at the world point `xz`.
fn water_volume_covering(xz: vec2f) -> u32 {
    for (var i = 0u; i < water_volume_rows(arrayLength(&volumes)); i++) {
        if water_volume_covers(volumes[i], xz) {
            return i;
        }
    }
    return WATER_MAX_VOLUMES;
}

// The volume the one shared caustics field is projected for: the first that
// shows caustics (a mesh surface and an unplaced row show none). The field
// takes its sun and index of refraction.
fn water_volume_of_caustics() -> u32 {
    for (var i = 0u; i < water_volume_rows(arrayLength(&volumes)); i++) {
        if water_volume_live(volumes[i]) && !water_volume_is_mesh(volumes[i])
            && volumes[i].caustics_params.x > 0.5 {
            return i;
        }
    }
    return WATER_MAX_VOLUMES;
}
