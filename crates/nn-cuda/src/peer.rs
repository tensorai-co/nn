//! Copies from one GPU to another.
//!
//! Each GPU has a queue of its own, and neither knows what the other one does. So the copy waits
//! for both, and afterwards the second GPU waits for the copy. The program waits for nothing.

use std::ffi::c_int;

use nn_core::Result;

use crate::{
    context::{Context, lock},
    driver::Address,
};

impl Context {
    /// Queues a copy to the memory of another GPU.
    pub fn copy_to(&self, from: Address, other: &Self, to: Address, bytes: usize) -> Result<()> {
        self.open_peer(other)?;
        // Blocks are used again at once, so earlier work there may still need this one.
        self.wait_for(other)?;
        self.enter()?;
        // SAFETY: the caller has checked both ranges. The contexts and the stream live until
        // the program ends.
        let code = unsafe {
            (self.api.copy_peer)(to, other.handle, from, self.handle, bytes, self.stream)
        };
        self.api.check("cuMemcpyPeerAsync", code)?;
        other.wait_for(self)
    }

    /// Lets this GPU go on only after everything that is queued on the other one now.
    fn wait_for(&self, other: &Self) -> Result<()> {
        let mark = lock(&other.mark);
        other.enter()?;
        // SAFETY: the event and the streams live until the program ends. The wait is for the
        // work at this moment, even if the event is recorded again later.
        unsafe {
            let code = (self.api.event_record)(mark.0, other.stream);
            self.api.check("cuEventRecord", code)?;
            self.enter()?;
            let code = (self.api.stream_wait_event)(self.stream, mark.0, 0);
            self.api.check("cuStreamWaitEvent", code)
        }
    }

    /// Lets this GPU reach the memory of the other one, once. If the machine does not allow it,
    /// the driver copies through main memory by itself.
    fn open_peer(&self, other: &Self) -> Result<()> {
        if !lock(&self.peers).insert(other.index) {
            return Ok(());
        }
        let mut can = 0;
        self.enter()?;
        // SAFETY: `can` is valid for the call, and the context lives until the program ends.
        unsafe {
            let devices = [self.index, other.index].map(|index| index as c_int);
            let code = (self.api.peer_check)(&mut can, devices[0], devices[1]);
            self.api.check("cuDeviceCanAccessPeer", code)?;
            if can != 0 {
                // It may fail, for example if there are too many GPUs. Copies still work then.
                (self.api.peer_enable)(other.handle, 0);
            }
        }
        Ok(())
    }
}
