//! A volume as the water pass's row.

use super::*;

use helio_pass_water_sim::GpuWaterVolume;

impl WaterVolumeComponent {
    /// The water volume row for an unrotated, unscaled owner at the origin.
    /// The renderer places it with the owner's transform and writes the
    /// scene's sun into `sun_direction` (zero here), and which row it came
    /// from into `source`.
    pub fn local_gpu(&self) -> GpuWaterVolume {
        let [sx, sy, sz] = self.size;
        GpuWaterVolume {
            bounds_min: [-sx * 0.5, -sy * 0.5, -sz * 0.5, 0.0],
            bounds_max: [sx * 0.5, sy * 0.5, sz * 0.5, self.surface_height_offset],
            wave_params: [
                self.waves(),
                self.wave_frequency,
                self.wave_speed,
                self.wave_steepness,
            ],
            wave_direction: [self.wave_direction_x, self.wave_direction_z, 0.0, 0.0],
            water_color: [
                self.water_color[0],
                self.water_color[1],
                self.water_color[2],
                self.foam_threshold,
            ],
            extinction: [
                self.extinction[0],
                self.extinction[1],
                self.extinction[2],
                self.foam_amount,
            ],
            reflection_refraction: [
                self.reflection_strength,
                self.refraction_strength,
                self.fresnel_power,
                // Foam brightness (Ultra-Water default).
                0.85,
            ],
            caustics_params: [
                self.caustics_enabled as u32 as f32,
                self.caustics_intensity,
                self.caustics_scale,
                self.caustics_speed,
            ],
            fog_params: [
                self.fog_density,
                self.god_rays_intensity,
                self.surface_reach,
                self.surface_behind,
            ],
            sim_params: [
                self.ior,
                self.caustics_intensity,
                self.fresnel_min,
                self.density,
            ],
            shadow_params: [
                self.shadow_rim,
                self.crust.clamp(0.0, 1.0),
                self.shadow_ao,
                self.shallow_foam_depth.max(0.0),
            ],
            sun_direction: [0.0; 4],
            ssr_params: [
                self.ssr_enabled as u32 as f32,
                self.ssr_steps.max(0) as f32,
                self.ssr_step_size,
                self.ssr_thickness,
            ],
            glow_source: [self.glow[0], self.glow[1], self.glow[2], 0.0],
            wind_params: [
                self.wind_direction_x,
                self.wind_direction_z,
                self.wind_strength,
                if self.has_own_wind() { 1.0 } else { 0.0 },
            ],
            // z: bounded (`water_volume_covers`); w: the surface is a mesh
            // (the join replaces the 1 with the volume's row + 1, where its
            // surface pools' handles are); the join writes xy.
            shape: [
                0.0,
                0.0,
                if self.bounded { 1.0 } else { 0.0 },
                if self.has_surface_mesh() { 1.0 } else { 0.0 },
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_local_row_is_centred_on_the_owner() {
        let component = WaterVolumeComponent {
            size: [10.0, 4.0, 10.0],
            surface_height_offset: 1.0,
            ..Default::default()
        };

        let row = component.local_gpu();

        assert_eq!(&row.bounds_min[0..3], &[-5.0, -2.0, -5.0]);
        assert_eq!(&row.bounds_max[0..3], &[5.0, 2.0, 5.0]);
        assert_eq!(row.bounds_max[3], 1.0);
    }

    #[test]
    fn the_row_publishes_how_far_a_surface_mesh_reaches() {
        let mut component = WaterVolumeComponent::default();
        assert_eq!(
            component.local_gpu().fog_params[2],
            0.0,
            "a flat surface has no mesh"
        );
        let vertices =
            [[3.0, 0.0, 4.0], [0.0, -1.0, 0.0]].map(|place| SurfaceVertex::new(place, 1.0));
        component.set_surface(WaterSurfaceKey(1), Arc::from(vertices), Arc::from([]));
        assert_eq!(component.local_gpu().fog_params[2], 5.0);
    }

    #[test]
    fn the_row_carries_the_volumes_own_wind() {
        let component = WaterVolumeComponent {
            wind_direction_x: 1.0,
            wind_direction_z: -1.0,
            wind_strength: 3.0,
            ..Default::default()
        };
        let row = component.local_gpu();
        assert_eq!(row.wind_params, [1.0, -1.0, 3.0, 0.0]);
        assert_eq!(row.sun_direction, [0.0; 4], "the join writes the sun");
        let own = WaterVolumeComponent {
            use_global_wind: false,
            ..component.clone()
        };
        assert_eq!(own.local_gpu().wind_params[3], 1.0);
        let windless = WaterVolumeComponent {
            is_windless: true,
            ..component
        };
        assert_eq!(windless.local_gpu().wind_params[3], 1.0);
    }

    #[test]
    fn a_loaded_surface_mesh_marks_the_row() {
        let mut water = WaterVolumeComponent::default();
        assert_eq!(water.local_gpu().shape[3], 0.0, "flat by default");
        water.set_surface(
            WaterSurfaceKey(1),
            Arc::from([SurfaceVertex::default(); 3]),
            Arc::from([0, 1, 2]),
        );
        assert_eq!(water.local_gpu().shape[3], 1.0);
    }

    #[test]
    fn the_surface_file_round_trips_and_the_meshes_do_not_save() {
        let water = WaterVolumeComponent {
            surface_file: "scene/river.watersurface".into(),
            surface_indices: Arc::from([0u32, 1, 2].as_slice()),
            ..Default::default()
        };
        let saved = serde_json::to_value(&water).unwrap();
        assert_eq!(saved["surface_file"], "scene/river.watersurface");
        assert!(saved.get("surface_indices").is_none());
        let loaded: WaterVolumeComponent = serde_json::from_value(saved).unwrap();
        assert_eq!(loaded.surface_file, water.surface_file);
        assert!(
            !loaded.has_surface_mesh(),
            "the mesh comes from the file, bound later"
        );
    }

    // The loader is given a real file.
    #[expect(clippy::disallowed_methods)]
    #[test]
    fn the_loader_decodes_a_surface_file() {
        let mesh = helio_water_api::WaterSurfaceMesh {
            vertices: vec![
                [0.0, 1.0, 0.0, 0.5],
                [1.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.2],
            ],
            indices: vec![0, 2, 1],
        };
        let path = std::env::temp_dir().join(format!(
            "water_surface_test_{}.watersurface",
            std::process::id()
        ));
        std::fs::write(&path, mesh.encode()).unwrap();
        let payload = load_surface(path.to_str().unwrap()).unwrap();
        assert_eq!(
            payload
                .downcast_ref::<helio_water_api::WaterSurfaceMesh>()
                .unwrap(),
            &mesh
        );
        assert_eq!(surface_payload_size(&payload), 3 * 16 + 3 * 4);
        std::fs::write(&path, b"nonsense").unwrap();
        assert!(load_surface(path.to_str().unwrap()).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn levels_saved_with_an_authored_sun_still_load() {
        let mut saved = serde_json::to_value(WaterVolumeComponent::default()).unwrap();
        let fields = saved.as_object_mut().unwrap();
        fields.remove("use_global_wind");
        fields.insert("sun_direction".into(), serde_json::json!([0.5, 1.0, 0.5]));
        let loaded: WaterVolumeComponent = serde_json::from_value(saved).unwrap();
        assert!(loaded.use_global_wind);
    }

    /// A volume saved before its water had a weight holds fresh water.
    #[test]
    fn a_volume_saved_without_a_weight_holds_fresh_water() {
        let mut saved = serde_json::to_value(WaterVolumeComponent::default()).unwrap();
        saved.as_object_mut().unwrap().remove("liquid_density");
        let loaded: WaterVolumeComponent = serde_json::from_value(saved).unwrap();
        assert_eq!(loaded.liquid_density, 1000.0);
    }
}
