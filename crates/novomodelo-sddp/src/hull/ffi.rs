//! Raw FFI binding to the qhull C shim (`csrc/qhull_wrapper.{c,h}`).
//!
//! These are the only `unsafe extern "C"` declarations for the convex-hull
//! path. They map 1:1 to the `novomodelo_qhull_*` functions in
//! `csrc/qhull_wrapper.h`. Use the safe wrapper in the parent module
//! ([`super::convex_hull_3d`]) rather than calling these directly.

use std::os::raw::{c_double, c_int};

// ============================================================
// Status codes (mirroring csrc/qhull_wrapper.h)
// ============================================================

/// Success; the plane out-params are populated.
pub const NOVOMODELO_QHULL_OK: c_int = 0;
/// qhull exited with a non-zero code, written to `*out_qhull_exit`.
pub const NOVOMODELO_QHULL_ERR_QHULL: c_int = 1;
/// The shim could not allocate the output plane buffer.
pub const NOVOMODELO_QHULL_ERR_ALLOC: c_int = 2;

// ============================================================
// Convex hull
// ============================================================

unsafe extern "C" {
    /// Compute the 3-D convex hull of `n_points` points and return its facet
    /// hyperplanes. Wraps `novomodelo_qhull_convex_hull_3d`.
    ///
    /// `points` is a borrowed array of `3 * n_points` doubles, row-major
    /// `[x0,y0,z0, ...]`. On `NOVOMODELO_QHULL_OK`, `*out_planes` is a
    /// shim-malloc'd array of `4 * (*out_n_facets)` doubles laid out
    /// `[nx,ny,nz,d, ...]` (NULL when there are no facets) that the caller MUST
    /// release with [`novomodelo_qhull_free`]. On any non-zero return,
    /// `*out_planes` is NULL and `*out_n_facets` is 0; on
    /// `NOVOMODELO_QHULL_ERR_QHULL`, `*out_qhull_exit` holds qhull's exit code.
    pub fn novomodelo_qhull_convex_hull_3d(
        points: *const c_double,
        n_points: c_int,
        out_planes: *mut *mut c_double,
        out_n_facets: *mut usize,
        out_qhull_exit: *mut c_int,
    ) -> c_int;

    /// Free a plane array returned by [`novomodelo_qhull_convex_hull_3d`].
    /// Wraps `novomodelo_qhull_free`. Passing NULL is a no-op.
    pub fn novomodelo_qhull_free(planes: *mut c_double);
}
