//! The process launch a run begins in, whether the run has read it, and what
//! the running operation has read of it.
//!
//! A process the kernel starts finds its launch above its entry stack
//! pointer: the argument count, the argument and environment vectors, the
//! auxiliary vector and the strings they point at. A host that states one
//! ([`ExecutionHost::launch`](crate::analysis::execution::ProcessEnvironment::launch))
//! states one launch of the many the program may be started with. What each
//! byte of memory holds of it is kept with the memory
//! ([`LaunchBytes`](crate::analysis::execution::memory::launchbytes::LaunchBytes));
//! what the operation running now has read of it, every path shares, as one
//! path runs at a time.

use std::{
    hash::{Hash, Hasher},
    ops::Range,
    ptr,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
};

use crate::analysis::execution::{
    dependence::Dependence,
    value::{Address, Root},
};

/// The bytes of a run's launch, and whether any path of the run has read
/// one: shared by every path, as the run's findings are.
#[derive(Debug, Clone)]
pub struct Launched {
    /// The root the launch lies under.
    root: Root,
    /// The offsets of its bytes in that root.
    bytes: Range<i64>,
    /// Whether a path has read one of them.
    read: Arc<AtomicBool>,
    /// How what the operation running now has read depends on the launch,
    /// its reads joined; `None` before it reads anything. One path runs at a
    /// time, so the run keeps one for all.
    operation_read: Arc<Mutex<Option<Dependence>>>,
}

impl Launched {
    /// The launch at `bytes` of `root`, read by no path yet.
    #[must_use]
    pub fn new(root: Root, bytes: Range<i64>) -> Self {
        Self {
            root,
            bytes,
            read: Arc::new(AtomicBool::new(false)),
            operation_read: Arc::new(Mutex::new(None)),
        }
    }

    /// Notes that the operation running now read a value depending on the
    /// launch as `read` does; its reads join ([`Dependence::join`]).
    pub fn note_operation_read(&self, read: Dependence) {
        let mut held = self
            .operation_read
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *held = Some(held.map_or(read, |held| held.join(read)));
    }

    /// How what the operation running now has read depends on the launch,
    /// `None` where it has read nothing.
    #[must_use]
    pub fn operation_read(&self) -> Option<Dependence> {
        *self
            .operation_read
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Begins an operation, which has read nothing yet.
    pub fn begin_operation(&self) {
        *self
            .operation_read
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// Whether `address` names a byte of the launch: memory the process holds,
    /// so never the null address.
    #[must_use]
    pub fn holds(&self, address: Address) -> bool {
        address.root() == self.root && self.bytes.contains(&address.offset())
    }

    /// Whether a path of the run has read a byte of the launch.
    #[must_use]
    pub fn was_read(&self) -> bool {
        self.read.load(Ordering::Relaxed)
    }

    /// Notes a read of the `len` bytes at `offset` of `root`, where it
    /// reaches the launch.
    pub fn note(&self, root: Root, offset: i64, len: usize) {
        let end = i64::try_from(len)
            .ok()
            .and_then(|len| offset.checked_add(len))
            .unwrap_or(i64::MAX);
        if root == self.root && offset < self.bytes.end && self.bytes.start < end {
            self.read.store(true, Ordering::Relaxed);
        }
    }
}

/// One launch is one launch: every path of a run shares the run's.
impl PartialEq for Launched {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.read, &other.read)
    }
}

impl Eq for Launched {}

impl Hash for Launched {
    fn hash<H: Hasher>(&self, state: &mut H) {
        ptr::hash(Arc::as_ptr(&self.read), state);
    }
}
