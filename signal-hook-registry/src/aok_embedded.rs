//! iSH-AOK embedded mode (feature `aok-embedded`).
//!
//! In iSH-AOK a "native program" is a function called on a guest task's thread
//! inside one long-lived host process, many times over the process's life, and
//! signal handlers are per guest TASK: the shim's sigaction installs into the
//! current task's handler table, which dies with the task. This crate's stock
//! design installs the OS handler once per PROCESS and remembers that forever,
//! so the second native-program run that asks for a signal is told "already
//! installed" while its own task has no handler at all — signals silently
//! never arrive.
//!
//! iSH-AOK exports `nlibc_invocation_token()` (kernel/native.h in the iSH-AOK
//! tree): a value distinct for every run of every native program, shared by
//! all threads a run creates, and async-signal-safe to read. `PerInvocation`
//! below keys `GlobalData` by it, so each run registers its own handlers into
//! its own task and consults its own action table.
//!
//! Instances are leaked, never dropped: a previous run's registered actions
//! may hold resources whose `Drop` would act through the CURRENT task (in
//! particular closed-over file descriptors, which the shim's close resolves
//! against the current task's descriptor table). The dead run's real
//! resources were reclaimed when its task exited.
//!
//! Lookup is a lock-free walk of an append-only list — async-signal-safe, in
//! keeping with this crate's rules. Creation takes a mutex, which a signal
//! handler can never reach: a handler only fires after `register()` installed
//! it, and that call created the current run's entry first.

use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::Mutex;

extern "C" {
    fn nlibc_invocation_token() -> u64;
}

fn invocation_token() -> u64 {
    // SAFETY: reads one __thread variable; provided by iSH-AOK's libc shim.
    unsafe { nlibc_invocation_token() }
}

struct Node<T> {
    token: u64,
    value: T,
    next: *const Node<T>,
}

/// An append-only map from invocation token to a leaked `T`.
pub(crate) struct PerInvocation<T> {
    head: AtomicPtr<Node<T>>,
    grow: Mutex<()>,
}

// SAFETY: values are only shared, never handed out mutably; nodes are never
// freed.
unsafe impl<T: Send + Sync> Send for PerInvocation<T> {}
unsafe impl<T: Send + Sync> Sync for PerInvocation<T> {}

impl<T> PerInvocation<T> {
    pub(crate) const fn new() -> Self {
        Self {
            head: AtomicPtr::new(ptr::null_mut()),
            grow: Mutex::new(()),
        }
    }

    /// The current invocation's value, or None. Async-signal-safe.
    pub(crate) fn find(&self) -> Option<&'static T> {
        let token = invocation_token();
        let mut p = self.head.load(Ordering::Acquire) as *const Node<T>;
        while !p.is_null() {
            // SAFETY: nodes are leaked; a pointer read from the list is valid
            // forever.
            let node = unsafe { &*p };
            if node.token == token {
                return Some(&node.value);
            }
            p = node.next;
        }
        None
    }

    /// The current invocation's value, created with `init` on first use. NOT
    /// async-signal-safe; only for the registration side.
    pub(crate) fn get_or_init(&self, init: impl FnOnce() -> T) -> &'static T {
        if let Some(value) = self.find() {
            return value;
        }
        let guard = self.grow.lock().unwrap();
        // Another thread of this run may have created it while we waited.
        if let Some(value) = self.find() {
            return value;
        }
        let node = Box::leak(Box::new(Node {
            token: invocation_token(),
            value: init(),
            next: self.head.load(Ordering::Relaxed),
        }));
        self.head.store(node, Ordering::Release);
        drop(guard);
        &node.value
    }
}
