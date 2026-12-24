//! Water surfaces given as a mesh: rivers and lakes whose surface follows the
//! land (it falls along a river's course), which one flat rest height cannot
//! describe.
//!
//! A volume names a `.watersurface` file (`WaterVolumeComponent::surface_file`);
//! its triangles are the water's surface in the volume owner's space, each
//! vertex with the water's depth there (metres over the bed, 0 on the bank).
//! The surface is drawn where it is above the opaque scene, so a vertex on the
//! bank is placed a little under the ground and the shoreline is where the
//! surface leaves the ground, as a terrain's own water layer would draw it.
//!
//! File layout (little-endian): `b"PWSF"`, `u32` version ([`SURFACE_VERSION`]),
//! `u32` vertex count, `u32` index count, then the vertices as four `f32`s each
//! (`x, y, z` in the owner's space, metres; `w` the depth) and the indices as
//! `u32`s, three a triangle.

/// The surface's vertices ([`SurfaceVertex`]), one pool for every volume
/// (the pool's `::handles` table gives a volume's range by its row).
pub const SURFACE_VERTICES_BUFFER: &str = "water_surface_vertices";
/// The surface's triangle indices (`u32`, relative to the volume's first
/// vertex), one pool for every volume.
pub const SURFACE_INDICES_BUFFER: &str = "water_surface_indices";
/// Each pool's per-row `{offset, count}` table, by the volume's entity row.
pub const SURFACE_VERTICES_HANDLES: &str = "water_surface_vertices::handles";
pub const SURFACE_INDICES_HANDLES: &str = "water_surface_indices::handles";

/// A vertex of a surface as it is drawn (`SurfaceVertex` in `surface.wgsl`,
/// field for field): where the water is there, and how it moves.
#[repr(C)]
#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, Default, PartialEq)]
pub struct SurfaceVertex {
    /// In the owner's space, metres.
    pub place: [f32; 3],
    /// Metres over the bed; of a falling sheet, its thickness.
    pub depth: f32,
    /// Metres a second along X and Z, in [`Self::FLOW_MOST`]ths.
    flow: [i16; 2],
    /// Metres the surface climbs for each metre along X and Z, in
    /// [`Self::SLOPE_MOST`]ths. Smooth over the triangles, which are flat.
    slope: [i16; 2],
    /// Metres a second that the surface rises here
    /// ([`crate::LiveSurface::behind`]).
    pub rise: f32,
    /// White water, 0 to 1.
    pub foam: f32,
}

// SAFETY: `#[repr(C)]`, `bytemuck::Pod` (no padding, any bits valid).
unsafe impl pulsar_scenedb::Pod for SurfaceVertex {}

/// `value` as the shader's `unpack2x16snorm` reads it.
fn snorm(value: f32) -> i16 {
    (value.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16
}

impl SurfaceVertex {
    /// The fastest flow a vertex tells, in metres a second.
    pub const FLOW_MOST: f32 = 16.0;
    /// The steepest slope it tells: water steeper than this falls.
    pub const SLOPE_MOST: f32 = 4.0;

    /// Water at rest.
    pub fn new(place: [f32; 3], depth: f32) -> Self {
        Self {
            place,
            depth,
            ..Self::default()
        }
    }

    pub fn flowing(self, flow: [f32; 2], slope: [f32; 2]) -> Self {
        Self {
            flow: flow.map(|speed| snorm(speed / Self::FLOW_MOST)),
            slope: slope.map(|climb| snorm(climb / Self::SLOPE_MOST)),
            ..self
        }
    }

    pub fn flow(&self) -> [f32; 2] {
        self.flow
            .map(|part| f32::from(part) / f32::from(i16::MAX) * Self::FLOW_MOST)
    }

    pub fn slope(&self) -> [f32; 2] {
        self.slope
            .map(|part| f32::from(part) / f32::from(i16::MAX) * Self::SLOPE_MOST)
    }
}

// A river's flow for each unit of its surface's fall, the slowest and the
// fastest (m/s), and the way a level reach drifts.
const RIVER_FLOW_PER_SLOPE: f32 = 12.0;
const RIVER_FLOW_MIN: f32 = 0.25;
const RIVER_FLOW_MAX: f32 = 2.5;
const LEVEL_WAY: [f32; 2] = [std::f32::consts::FRAC_1_SQRT_2; 2];
// How far up a surface points that wholly falls, one that only runs, and the
// white water of a fall. The renderer draws a fall by the same two
// (`WATER_FALL_FULL`, `WATER_FALL_NONE` in `surface.wgsl`).
const FALLS: f32 = 0.3;
const RUNS: f32 = 0.55;
const FALL_FOAM: f32 = 0.58;

const MAGIC: &[u8; 4] = b"PWSF";
/// The file's version.
pub const SURFACE_VERSION: u32 = 1;
const HEADER_BYTES: usize = 16;

/// A decoded water surface.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WaterSurfaceMesh {
    /// `[x, y, z, depth]` per vertex, in the owner's space.
    pub vertices: Vec<[f32; 4]>,
    /// Three a triangle, into `vertices`.
    pub indices: Vec<u32>,
}

impl WaterSurfaceMesh {
    /// The surface as it is drawn. A river runs down its surface's fall,
    /// faster where it falls faster, and a level reach still drifts slowly.
    /// Where it is too steep to run it is white.
    /// Each vertex takes the slope of the triangles around it, by their area.
    pub fn flowing(&self) -> Vec<SurfaceVertex> {
        let mut normals = vec![[0.0f32; 3]; self.vertices.len()];
        for corners in self.indices.as_chunks::<3>().0 {
            let [a, b, c] = [0, 1, 2].map(|corner| self.vertices[corners[corner] as usize]);
            let (u, v) = (
                [0, 1, 2].map(|axis| b[axis] - a[axis]),
                [0, 1, 2].map(|axis| c[axis] - a[axis]),
            );
            let normal = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            // Either winding: water is seen from above.
            let up = if normal[1] < 0.0 { -1.0 } else { 1.0 };
            for &corner in corners {
                for (sum, part) in normals[corner as usize].iter_mut().zip(normal) {
                    *sum += up * part;
                }
            }
        }
        let vertices = self.vertices.iter().zip(normals);
        vertices
            .map(|(&[x, y, z, depth], normal)| {
                let slope = [normal[0], normal[2]].map(|along| -along / normal[1].max(1.0e-9));
                let steep = slope[0].hypot(slope[1]);
                let way = if steep > 1.0e-4 {
                    slope.map(|climb| -climb / steep)
                } else {
                    LEVEL_WAY
                };
                let speed = (steep * RIVER_FLOW_PER_SLOPE).clamp(RIVER_FLOW_MIN, RIVER_FLOW_MAX);
                let up = 1.0 / steep.hypot(1.0);
                let part = ((RUNS - up) / (RUNS - FALLS)).clamp(0.0, 1.0);
                SurfaceVertex {
                    foam: FALL_FOAM * part * part * (3.0 - 2.0 * part),
                    ..SurfaceVertex::new([x, y, z], depth)
                        .flowing(way.map(|along| along * speed), slope)
                }
            })
            .collect()
    }

    /// The file's bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut out =
            Vec::with_capacity(HEADER_BYTES + self.vertices.len() * 16 + self.indices.len() * 4);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&SURFACE_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.vertices.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.indices.len() as u32).to_le_bytes());
        for v in &self.vertices {
            for c in v {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for i in &self.indices {
            out.extend_from_slice(&i.to_le_bytes());
        }
        out
    }

    /// Reads a file, refusing a damaged one (wrong magic or version, a size
    /// that disagrees with its counts, an index past the vertices, a partial
    /// triangle, a non-finite coordinate).
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_BYTES || &bytes[..4] != MAGIC {
            return Err("not a water surface file".into());
        }
        let word =
            |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"));
        let version = word(4);
        if version != SURFACE_VERSION {
            return Err(format!(
                "water surface version {version}, expected {SURFACE_VERSION}"
            ));
        }
        let (vertex_count, index_count) = (word(8) as usize, word(12) as usize);
        let expected = HEADER_BYTES + vertex_count * 16 + index_count * 4;
        if bytes.len() != expected {
            return Err(format!("{} bytes, the counts say {expected}", bytes.len()));
        }
        if index_count % 3 != 0 {
            return Err(format!("{index_count} indices is not whole triangles"));
        }
        let mut vertices = Vec::with_capacity(vertex_count);
        for v in 0..vertex_count {
            let at = HEADER_BYTES + v * 16;
            let mut vertex = [0.0f32; 4];
            for (c, value) in vertex.iter_mut().enumerate() {
                *value = f32::from_le_bytes(
                    bytes[at + c * 4..at + c * 4 + 4]
                        .try_into()
                        .expect("four bytes"),
                );
            }
            if !vertex.iter().all(|c| c.is_finite()) {
                return Err(format!("vertex {v} is not finite"));
            }
            vertices.push(vertex);
        }
        let first_index = HEADER_BYTES + vertex_count * 16;
        let mut indices = Vec::with_capacity(index_count);
        for i in 0..index_count {
            let index = word(first_index + i * 4);
            if index as usize >= vertex_count {
                return Err(format!("index {i} names vertex {index} of {vertex_count}"));
            }
            indices.push(index);
        }
        Ok(Self { vertices, indices })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad() -> WaterSurfaceMesh {
        WaterSurfaceMesh {
            vertices: vec![
                [0.0, 1.0, 0.0, 0.5],
                [1.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.2],
                [1.0, 1.0, 1.0, 1.0],
            ],
            indices: vec![0, 2, 1, 1, 2, 3],
        }
    }

    #[test]
    fn a_surface_reads_back_as_written() {
        let mesh = quad();
        assert_eq!(WaterSurfaceMesh::decode(&mesh.encode()).unwrap(), mesh);
    }

    #[test]
    fn a_river_runs_down_its_fall_whichever_way_its_triangles_face() {
        // One metre down in eight, along +X.
        let mut river = WaterSurfaceMesh {
            vertices: vec![
                [0.0, 1.0, 0.0, 0.5],
                [8.0, 0.0, 0.0, 0.5],
                [0.0, 1.0, 8.0, 0.5],
                [8.0, 0.0, 8.0, 0.5],
            ],
            indices: vec![0, 2, 1, 1, 2, 3],
        };
        for _ in 0..2 {
            for vertex in river.flowing() {
                let ([along, across], [climb, level]) = (vertex.flow(), vertex.slope());
                assert!(
                    (along - 1.5).abs() < 1.0e-3 && across.abs() < 1.0e-3,
                    "{vertex:?}"
                );
                assert!(
                    (climb + 0.125).abs() < 1.0e-3 && level.abs() < 1.0e-3,
                    "{vertex:?}"
                );
            }
            river
                .indices
                .chunks_exact_mut(3)
                .for_each(|corners| corners.swap(1, 2));
        }
        for vertex in quad().flowing() {
            let [x, z] = vertex.flow();
            assert!(
                (x.hypot(z) - RIVER_FLOW_MIN).abs() < 1.0e-3,
                "a level reach drifts"
            );
            assert_eq!(vertex.slope(), [0.0; 2]);
            assert_eq!(vertex.foam, 0.0);
        }
    }

    #[test]
    fn a_river_is_white_only_where_it_falls() {
        // Along +X, eight metres to a corner.
        let foam = |drop: f32| {
            let river = WaterSurfaceMesh {
                vertices: vec![
                    [0.0, drop, 0.0, 0.5],
                    [8.0, 0.0, 0.0, 0.5],
                    [0.0, drop, 8.0, 0.5],
                    [8.0, 0.0, 8.0, 0.5],
                ],
                indices: vec![0, 2, 1, 1, 2, 3],
            };
            river.flowing()[0].foam
        };
        // A rapid of 45 degrees runs, a drop of 76 falls.
        assert_eq!(foam(8.0), 0.0);
        assert_eq!(foam(32.0), FALL_FOAM);
    }

    #[test]
    fn damaged_files_are_refused() {
        let good = quad().encode();
        assert!(
            WaterSurfaceMesh::decode(&good[..good.len() - 1]).is_err(),
            "short"
        );
        let mut magic = good.clone();
        magic[0] = b'X';
        assert!(WaterSurfaceMesh::decode(&magic).is_err(), "magic");
        let mut version = good.clone();
        version[4] = 9;
        assert!(WaterSurfaceMesh::decode(&version).is_err(), "version");
        let mut index = good.clone();
        let last = index.len() - 4;
        index[last..].copy_from_slice(&7u32.to_le_bytes());
        assert!(
            WaterSurfaceMesh::decode(&index).is_err(),
            "index past the vertices"
        );
        let mut nan = good;
        nan[HEADER_BYTES..HEADER_BYTES + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(WaterSurfaceMesh::decode(&nan).is_err(), "not finite");
    }
}
