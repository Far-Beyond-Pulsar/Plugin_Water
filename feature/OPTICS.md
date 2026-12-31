# Water optics integration status

Helio's ocean surface now combines the four-band FFT displacement with
roughness-aware Fresnel/GGX sun reflection and stochastic finite-facet glints.
The microfacet roughness includes both FFT slope variance and geometric normal
variation over the projected grid cell. Glints use a Poisson facet estimate,
spatial LOD blending, and temporal blending to avoid hard cell and frame
transitions.

The surface also reads the joined SceneDB light list. Point and spot lights
contribute GGX highlights above and below water and diffuse lighting on foam,
using their color, intensity, range falloff, and spot cones. Directional rows
are excluded from this local-light term because the sky path supplies the sun.
Local-light shadows, IES profiles, and light functions are not yet sampled by
the water surface; underwater volume scattering remains sun-driven.

Refraction bends each view ray by Snell's law (`water_bend`), so what lies under
water is seen nearer than straight on. `refraction_tests.rs` holds the angles.
It validates displaced depth against foreground depth and fades invalid
samples back to the unshifted scene. Water-column transmission uses
Beer-Lambert extinction with view/sun inscatter. Crest scattering and shoreline
travel-time waves contribute to the surface shading and breaking foam.

Where the water ends it gives way to the scene behind it. A mesh surface does
over the last 5 cm of its depth. A flat or round one does with distance
(`water_shown`): waves run up and down ground no higher than they reach, and
where a pixel is wider than that reach, which of its pixels lie under a crest
is chance. There the ground shows as it is until the water is deeper than the
waves reach, so low land behind a far beach, or a far terrain level that rounds
it down to the sea's height, has no white specks. Near water is untouched, and
so is any lake deeper than its waves, at any distance.

Foam coverage combines Ultra-Water's three-band, depth-damped FFT Jacobian
source with independent shoreline contact and authored shoreline-break sources;
there is no extra normal-steepness crest source. The volume maps
`water_color.w` to Jacobian bias (default `0.05`), `extinction.w` to Jacobian
scale only (default `1.3`), and `reflection_refraction.w` to foam brightness
(default `0.85`; legacy zero lanes fall back to `0.85`). Contact foam and
shoreline breaker/lace coverage are not multiplied by the Jacobian scale. A
tileable 512² cellular lace/billow material is baked once with explicit mips;
source strength erodes it into
filaments and open water, and its normal/billow channels shade surviving foam.
The surface shader now advects a coherent low-frequency freshness field through
the global patch phase and attenuates older foam while the fine material breaks
it into filaments. This improves age presentation; a persistent advected foam
state is still not part of Helio's surface contract.

The rendered surface, underwater fog boundary, underwater shafts,
and sparse surface queries now use one shared shore-surface WGSL helper. It
combines the same three geometric FFT bands, shore-depth damping, authored shore
wave displacement, and what was done to the water (`changes.rs`); the 2.1 m capillary
band remains slope/roughness only. Surface vertices choose LOD from their grid
cell size. Underwater queries use stable LOD 0 instead of pixel-derivative LOD,
so changing fullscreen footprints do not shimmer the interface; fog uses four
fixed-point steps to undo horizontal chop. Half-resolution shafts also use LOD
0 but skip that inversion because their 24-sample ray march evaluates many
receiver points per pixel. Their depth/caustic boundary therefore keeps the
same vertical field while accepting the small horizontal-chop approximation.

The waves and their caustics rest while nobody sees them. `reach.rs` drops them
where no water is in the view's frustum; where it is but land hides all of it
(inland on a planet with a sea, nearly always), the surface draw's occlusion
query says so two or three frames later (`surface_seen.rs`), and they are then
updated in one frame of eight. A tank whose floor shows through its side is
never rested.

The 12 m FFT slope band generates repeatable area-ratio caustics from
refracted triangle splats. A cubic B-spline samples the slope field, 4x MSAA
preserves thin fold coverage, and additive splatting sums overlapping light;
sun below the horizon yields the neutral multiplier 1. The near target is
512² RGBA16Float with the 1.5 m slice in R. The deep target is 256² RGBA16Float
with the 4 m slice in R and 10 m slice in G. Each target owns a complete
repeatable mip chain: 10 levels for near and 9 for deep. Consumers choose LOD
from projected footprint using the corresponding target's texel scale
(`water_caustic.wgsl`). The footprint is worked out from the view and not taken
from the neighbouring pixels: beside a submerged pixel there may be dry land,
which a shader leaves early, and a screen-space difference to it is undefined.
The
water surface, deferred receivers under the global ocean, and half-resolution
underwater shafts sample these same textures. Deferred and water consumers use
the world-origin phase reduced in f64 to the 12 m period; the legacy 270 m
volume phase is not reused. Underwater shafts march depth at half resolution,
include the caustics field for submerged samples, and use a four-tap
depth-aware upsample in the full-resolution medium composite.

What the field adds to the ground is sunlight, counted once. The frame's
`transmission` (`transmission.wgsl`) holds the sun's radiance in the water
times the field's gain over 1, the ground's colour, the way it faces and the
sun's visibility, and the deferred lighting adds it. The surface adds caustics
itself (`ADD_CAUSTICS`) only where lighting runs before the frame's inputs
(forward), so no pipeline has them twice.

Breaker spray uses a deterministic packed set of up to 150,000 emitters sampled
uniformly from authored shore-map texels where water depth is 0.3–3.2 m and
signed coast distance is at most 150 m, matching Ultra-Water's surf-zone
selection. Each emitter is jittered within its source texel and stores map-local
coordinates, so camera/world-origin rebases do not move it. CPU packing runs
only when the shore map or requested count changes. Its 16-byte rows use a
storage buffer whose count is capped by the device's maximum storage-binding
and buffer sizes; `effective_spray_emitter_count()` reports the bound count.
`WaterSpraySettings` controls enable, amount, size, max distance, and requested
emitter count (150,000 by default). Breaker spray stays inactive without an
authored shore map. The vertex shader uses the same two travel-time trains,
phase noise, breaking envelope, and horizontal/vertical shore displacement as
the rendered shore wave, then emits ballistic camera-facing droplets. Host impacts can call
`WaterSimPass::add_spray_impact` with an absolute-world `DVec3` on the water
interface, radius in metres, and relative energy; events rebase to the current
frame origin, age on the frame clock, and are capped at 16 (oldest dropped on
overflow). Both effects depth-test against opaque scene depth, use a soft
intersection fade, and blend after the water surface. They do not yet write
Ultra-Water's per-surface water tags, so droplets crossing the interface lack
its tag-aware underwater compositing behavior.

A volume row supplies the water's height and optical parameters. An ocean
(the default) is not capped by its XZ AABB: the surface, the caustics field and
the underwater surface query reach the horizon. A bounded volume (a lake or
pool, `shape.z` = 1, `WaterVolumeComponent::bounded`) draws its surface,
submerges the camera and lights caustics only inside its box
(`water_volume_covers` / `water_volume_contains` in `water_volume.wgsl`). Terrain-derived shoreline depth/travel-time is opt-in through
`WaterShoreMap`, since generic Helio scenes do not expose a terrain-height query.

## Remaining Ultra-Water differences

- Above-water reflection now uses a half-resolution mirrored opaque capture,
  reverse-Z oblique clip plane, and prefiltered mip chain. The capture owns a
  persistent secondary graph with mirrored GBuffer winding and deferred light.
  It mirrors about the rest height of the first flat volume below the eye that
  may be seen, read back from its row; a host can set its own with
  `WaterSimPass::set_ocean_rest_height`. It renders only while there is such a
  volume. There is one capture: the surfaces at its height sample it, those at
  other heights reflect the sky and screen space. Underwater frames invalidate the capture so the surface uses
  sky/SSR rather than a stale reflected view.
- The underwater medium still lacks Ultra-Water's mirrored Snell-window capture,
  medium-specific surface tags/meniscus, and view-dependent underwater
  reflection treatment. The surface draws its own underside: the sky through
  Snell's window, dimmed by Fresnel, and total internal reflection outside it,
  with an edge as soft as the unresolved waves are rough. It mirrors what is on
  screen through the water between, and the deep water's colour (`water_glow`,
  the medium's own) where that has nothing. The fullscreen medium
  only adds the water between the eye and what is drawn.
- Caustics use the existing global 12 m FFT slope band and fixed three-depth
  slices. Terrain-accurate receiver depth is not available without a height
  source; the terrain shoreline field remains separately authored and opt-in.
- Beach swash/run-up now shades top-facing voxel terrain from the shared shore
  travel/front fields when the host enables the voxel scene-material bridge;
  it is not active in the legacy voxel material-table path. Persistent
  advected shore foam, marine snow, and surfacing lens droplets remain to be
  ported.
- Sparse surface queries and buoyancy/drag calculations exist, but no current
  physics runtime submits floater points or applies forces: the physics
  plugin's simulation does not read water samples yet.
