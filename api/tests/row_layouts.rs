//! The water rows have the layout the water feature's shaders declare.
//!
//! naga lays out each struct as the shader declares it, and every member and
//! the size are compared with the Rust row's.

use std::mem::{offset_of, size_of};

use helio_water_api::{spectrum::SpectrumUniform, surface::SurfaceVertex};

/// Check struct `name` of `source` against a Rust row: its members in order with
/// their offsets, and its size. Only the structs named in `with` and `name` are
/// parsed, so a shader's bindings and functions are not needed.
fn check(source: &str, with: &[&str], name: &str, size: usize, rust: &[(&str, usize)]) {
    let code: String = source
        .lines()
        .map(|line| line.split("//").next().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n");
    let declaration = |name: &str| {
        let start = code
            .match_indices(&format!("struct {name}"))
            .find(|(at, found)| {
                let next = code[at + found.len()..].chars().next();
                next.is_some_and(|c| c == '{' || c.is_whitespace())
            })
            .unwrap_or_else(|| panic!("no struct {name}"))
            .0;
        let end = start + code[start..].find('}').expect("the struct closes");
        format!("{}}}\n", &code[start..end])
    };
    let structs: String = with.iter().chain([&name]).map(|n| declaration(n)).collect();
    let module = naga::front::wgsl::parse_str(&structs)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&structs)));
    let (members, span) = module
        .types
        .iter()
        .find_map(|(_, ty)| match &ty.inner {
            naga::TypeInner::Struct { members, span } if ty.name.as_deref() == Some(name) => {
                Some((members, *span))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("no struct {name}"));
    let wgsl: Vec<(&str, usize)> = members
        .iter()
        .map(|m| (m.name.as_deref().unwrap_or_default(), m.offset as usize))
        .collect();
    assert_eq!(wgsl, rust, "{name}: member offsets");
    assert_eq!(span as usize, size, "{name}: size");
}

const SURFACE_WGSL: &str = include_str!("../../feature/shaders/surface.wgsl");
const OCEAN_WGSL: &str = include_str!("../../feature/shaders/ocean_init.wgsl");

#[test]
fn the_surface_vertex_row() {
    check(
        SURFACE_WGSL,
        &[],
        "SurfaceVertex",
        size_of::<SurfaceVertex>(),
        &[
            ("place", offset_of!(SurfaceVertex, place)),
            ("depth", offset_of!(SurfaceVertex, depth)),
            ("flow", offset_of!(SurfaceVertex, depth) + 4),
            ("slope", offset_of!(SurfaceVertex, depth) + 8),
            ("rise", offset_of!(SurfaceVertex, rise)),
            ("foam", offset_of!(SurfaceVertex, foam)),
        ],
    );
}

#[test]
fn the_spectrum_row() {
    check(
        OCEAN_WGSL,
        &[],
        "SpectrumUniform",
        size_of::<SpectrumUniform>(),
        &[
            ("spec_a", offset_of!(SpectrumUniform, spec_a)),
            ("spec_b", offset_of!(SpectrumUniform, spec_b)),
            ("lengths", offset_of!(SpectrumUniform, lengths)),
            ("cuts", offset_of!(SpectrumUniform, cuts)),
            (
                "capillary_fade",
                offset_of!(SpectrumUniform, capillary_fade),
            ),
            ("seed", offset_of!(SpectrumUniform, seed)),
            ("_pad", offset_of!(SpectrumUniform, _pad)),
        ],
    );
}
