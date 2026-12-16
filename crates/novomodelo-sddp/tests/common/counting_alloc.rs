use std::alloc::{GlobalAlloc, Layout, System};

/// Forwards to `System` and calls `count` on every `alloc` and `realloc`; `count` must not
/// allocate. `alloc_zeroed` keeps its default, which calls `alloc`, so zeroed allocations count too.
pub struct CountingAllocator {
    count: fn(),
}

impl CountingAllocator {
    pub const fn new(count: fn()) -> Self {
        Self { count }
    }
}

// SAFETY: every method is a verbatim forward to `System`, which upholds
// `GlobalAlloc`'s contract on its own; this wrapper only calls `count` ahead
// of the forward.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        (self.count)();
        // SAFETY: `layout` is forwarded unchanged to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr`/`layout` are forwarded unchanged to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        (self.count)();
        // SAFETY: `ptr`/`layout`/`new_size` are forwarded unchanged to
        // `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}
