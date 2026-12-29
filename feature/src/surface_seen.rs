//! Whether anybody sees the water's surface: the sea of a planet lies under
//! all of its land, so nearly every view of the land looks toward it, and
//! [`crate::reach`] cannot tell that hills are in the way. The surface draw
//! itself is asked, by an occlusion query, whether any of its pixels were in
//! front; the answer comes back two or three frames later without a wait.
//!
//! While none was, the waves and their caustics rest: the most costly part of
//! the water, and nothing reads them but that draw and what is seen through
//! it. They are brought up to date every [`REST`] frames, so what first
//! shows when the water comes into view, until the answer is back, is never
//! older than that.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use helio_core::gpu_cache::{PooledBuffer, ReadbackPool};
use helio_core::{CommandRecorder, RenderCmds};

/// Frames the waves rest between updates while nobody sees them.
const REST: u32 = 8;

/// Answers in a row that nobody saw it before the waves rest.
const SURE: u32 = 3;

/// Bytes of one answer.
const ANSWER: u64 = std::mem::size_of::<u64>() as u64;

struct Asked {
    buffer: PooledBuffer,
    ready: Arc<AtomicBool>,
    mapping: bool,
}

/// When the waves rest, from the answers.
#[derive(Default)]
struct Rest {
    /// Answers in a row that no pixel was in front.
    unseen: u32,
    /// Frames since the waves were last updated.
    rested: u32,
}

impl Rest {
    fn answer(&mut self, seen: bool) {
        self.unseen = if seen {
            0
        } else {
            self.unseen.saturating_add(1)
        };
    }

    /// Whether the waves rest this frame. `may` is whether nothing but the
    /// surface shows them.
    fn rests(&mut self, may: bool) -> bool {
        if !may {
            self.unseen = 0;
        }
        self.rested += 1;
        let rests = self.unseen >= SURE && self.rested < REST;
        if !rests {
            self.rested = 0;
        }
        rests
    }
}

/// Asks whether the surface is seen, and says when its waves may rest.
pub(crate) struct SurfaceSeen {
    queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    readbacks: ReadbackPool,
    asked: Option<Asked>,
    rest: Rest,
    asking: bool,
}

impl SurfaceSeen {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("Water Surface Seen"),
                ty: wgpu::QueryType::Occlusion,
                count: 1,
            }),
            resolved: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Water Surface Seen"),
                size: ANSWER,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readbacks: ReadbackPool::new("Water Surface Seen Readback"),
            asked: None,
            rest: Rest::default(),
            asking: false,
        }
    }

    /// Whether the waves rest this frame. Asked once a frame; `may` is false
    /// where something else shows them, or nothing asks this frame.
    pub(crate) fn rests(&mut self, may: bool) -> bool {
        self.receive();
        self.rest.rests(may)
    }

    fn receive(&mut self) {
        let Some(asked) = self.asked.as_mut() else {
            return;
        };
        if !asked.mapping {
            // Its copy was submitted with the frame that asked.
            asked.buffer.map_read(Arc::clone(&asked.ready));
            asked.mapping = true;
            return;
        }
        if !asked.ready.load(Ordering::Acquire) {
            return;
        }
        // Unreadable is taken for seen.
        let seen = match asked.buffer.slice(..ANSWER).get_mapped_range() {
            Ok(bytes) => bytes.iter().any(|byte| *byte != 0),
            Err(_) => true,
        };
        asked.buffer.unmap();
        self.asked = None;
        self.rest.answer(seen);
    }

    /// The queries of the pass that draws the surface, while no answer is on
    /// its way.
    pub(crate) fn queries(&mut self) -> Option<&wgpu::QuerySet> {
        self.asking = self.asked.is_none();
        self.asking.then_some(&self.queries)
    }

    /// Around the draws of the surface, in the pass given [`Self::queries`].
    pub(crate) fn begin(&self, pass: &mut RenderCmds<'_>) {
        if self.asking {
            pass.begin_occlusion_query(0);
        }
    }

    pub(crate) fn end(&self, pass: &mut RenderCmds<'_>) {
        if self.asking {
            pass.end_occlusion_query();
        }
    }

    /// Sends for the answer, after that pass.
    pub(crate) fn ask(&mut self, device: &wgpu::Device, cmds: &mut CommandRecorder<'_>) {
        if !std::mem::take(&mut self.asking) {
            return;
        }
        let buffer = self.readbacks.get(device, ANSWER);
        cmds.resolve_query_set(&self.queries, 0..1, &self.resolved, 0);
        cmds.copy_buffer_to_buffer(&self.resolved, 0, &buffer, 0, ANSWER);
        self.asked = Some(Asked {
            buffer,
            ready: Arc::new(AtomicBool::new(false)),
            mapping: false,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waves_nobody_sees_rest_and_wake_when_seen() {
        let mut rest = Rest::default();
        // Nothing is known yet.
        assert!(!rest.rests(true));
        (0..SURE).for_each(|_| rest.answer(false));
        let updates = |rest: &mut Rest| (0..REST * 10).filter(|_| !rest.rests(true)).count();
        assert_eq!(updates(&mut rest), 10, "one frame in {REST}");
        rest.answer(true);
        assert_eq!(updates(&mut rest), 10 * REST as usize);
    }

    #[test]
    fn waves_that_something_else_shows_do_not_rest() {
        let mut rest = Rest::default();
        (0..SURE).for_each(|_| rest.answer(false));
        assert!(!rest.rests(false));
        // And what was known before that is old.
        assert!(!rest.rests(true));
    }
}
