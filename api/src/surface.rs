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

/// The surface's vertices, `[x, y, z, depth]` (`f32`s), one pool for every
/// volume (the pool's `::handles` table gives a volume's range by its row).
pub const SURFACE_VERTICES_BUFFER: &str = "water_surface_vertices";
/// The surface's triangle indices (`u32`, relative to the volume's first
/// vertex), one pool for every volume.
pub const SURFACE_INDICES_BUFFER: &str = "water_surface_indices";
/// Each pool's per-row `{offset, count}` table, by the volume's entity row.
pub const SURFACE_VERTICES_HANDLES: &str = "water_surface_vertices::handles";
pub const SURFACE_INDICES_HANDLES: &str = "water_surface_indices::handles";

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
    /// The file's bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_BYTES + self.vertices.len() * 16 + self.indices.len() * 4);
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
        let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"));
        let version = word(4);
        if version != SURFACE_VERSION {
            return Err(format!("water surface version {version}, expected {SURFACE_VERSION}"));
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
                *value = f32::from_le_bytes(bytes[at + c * 4..at + c * 4 + 4].try_into().expect("four bytes"));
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
            vertices: vec![[0.0, 1.0, 0.0, 0.5], [1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.2], [1.0, 1.0, 1.0, 1.0]],
            indices: vec![0, 2, 1, 1, 2, 3],
        }
    }

    #[test]
    fn a_surface_reads_back_as_written() {
        let mesh = quad();
        assert_eq!(WaterSurfaceMesh::decode(&mesh.encode()).unwrap(), mesh);
    }

    #[test]
    fn damaged_files_are_refused() {
        let good = quad().encode();
        assert!(WaterSurfaceMesh::decode(&good[..good.len() - 1]).is_err(), "short");
        let mut magic = good.clone();
        magic[0] = b'X';
        assert!(WaterSurfaceMesh::decode(&magic).is_err(), "magic");
        let mut version = good.clone();
        version[4] = 9;
        assert!(WaterSurfaceMesh::decode(&version).is_err(), "version");
        let mut index = good.clone();
        let last = index.len() - 4;
        index[last..].copy_from_slice(&7u32.to_le_bytes());
        assert!(WaterSurfaceMesh::decode(&index).is_err(), "index past the vertices");
        let mut nan = good;
        nan[HEADER_BYTES..HEADER_BYTES + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(WaterSurfaceMesh::decode(&nan).is_err(), "not finite");
    }
}
