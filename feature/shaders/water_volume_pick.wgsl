// Which volume's row an effect takes at a place (marker `water_pick`). A
// shader that includes it binds the rows as `volumes: array<WaterVolume>` and
// has `water_place`. Every pick answers `WATER_MAX_VOLUMES` when no volume is
// there, and ends at the first answer, so one volume costs one row. The answer
// is the volume `water` tells of (`water_take`).

// Whether `vol` holds water an effect can be in or on: a volume that is there,
// and no mesh, which is seen from above only.
fn water_volume_holds(vol: WaterVolume) -> bool {
    return water_volume_live(vol) && !water_volume_is_mesh(vol);
}

// The volume lying over `point`: the first that holds it below its rest
// surface, the order `underwater_fog.wgsl` takes them in.
fn water_volume_over(point: vec3f) -> u32 {
    for (var i = 0u; i < water_volume_rows(arrayLength(&volumes)); i++) {
        if !water_volume_holds(volumes[i]) { continue; }
        water = water_place(volumes[i]);
        let at = water_at(point);
        if at.y < 0.0 && water_contains(at) {
            return i;
        }
    }
    return WATER_MAX_VOLUMES;
}

// The volume the eye is in: the one over it, else (an eye in a crest, above
// every rest height) the one whose surface is the least below it.
fn water_volume_of_eye(eye: vec3f) -> u32 {
    let over = water_volume_over(eye);
    if over < WATER_MAX_VOLUMES {
        return over;
    }
    var nearest = WATER_MAX_VOLUMES;
    var least = 0.0;
    for (var i = 0u; i < water_volume_rows(arrayLength(&volumes)); i++) {
        if !water_volume_holds(volumes[i]) { continue; }
        water = water_place(volumes[i]);
        let at = water_at(eye);
        if water_contains(at) && (nearest == WATER_MAX_VOLUMES || at.y < least) {
            nearest = i;
            least = at.y;
        }
    }
    if nearest < WATER_MAX_VOLUMES {
        water = water_place(volumes[nearest]);
    }
    return nearest;
}

// The volume whose flat surface lies at the world point `xz`.
fn water_volume_covering(xz: vec2f) -> u32 {
    for (var i = 0u; i < water_volume_rows(arrayLength(&volumes)); i++) {
        if !water_volume_holds(volumes[i]) { continue; }
        water = water_place(volumes[i]);
        if !water_is_round() && water_covers(xz) {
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
        if water_volume_holds(volumes[i]) && volumes[i].caustics_params.x > 0.5 {
            water = water_place(volumes[i]);
            return i;
        }
    }
    return WATER_MAX_VOLUMES;
}
