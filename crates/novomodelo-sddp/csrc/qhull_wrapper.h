#ifndef NOVOMODELO_QHULL_WRAPPER_H
#define NOVOMODELO_QHULL_WRAPPER_H

/* Thin C shim around the reentrant qhull library (libqhull_r) for use by
 * novomodelo-sddp FFI bindings.
 *
 * The shim presents a minimal, stable, flat C surface: it takes a flat array of
 * 3-D point coordinates, computes the convex hull, and writes back the facet
 * hyperplanes (unit normal + offset). The Rust side therefore never touches
 * qhull's internal data structures and exposes exactly one `unsafe extern "C"`.
 *
 * All functions use the `novomodelo_qhull_` prefix and fixed-width / standard C types
 * (double, int, size_t) for FFI safety.
 *
 * This header is intentionally self-contained: it does NOT include any qhull
 * header and exposes NO qhull types, so Rust-facing code never needs to pull in
 * qhull's internal headers. Only <stddef.h> is referenced, for `size_t`.
 *
 * ---------------------------------------------------------------------------
 * Determinism contract
 * ---------------------------------------------------------------------------
 * qhull is invoked with the fixed option string "qhull Qt Pp":
 *   - "Qt"  triangulates the hull, so every output facet is simplicial and
 *           carries one unambiguous unit normal. This removes the per-facet
 *           normal ambiguity that merged (non-simplicial) facets introduce and
 *           keeps the output a deterministic function of the input ordering.
 *   - "Pp"  suppresses a separate class of qhull precision-warning text outside
 *           the hard errexit path. This is output-only and does not change the
 *           hull geometry.
 *   - Joggle ("QJ") is deliberately ABSENT: joggle perturbs the input with a
 *     pseudo-random offset, which destroys reproducibility. No randomized
 *     perturbation of any kind is enabled.
 * Canonical input/output SORTING is NOT performed here — it lives on the Rust
 * side. This shim is a pure transform: points in, facet hyperplanes out.
 *
 * ---------------------------------------------------------------------------
 * Error-trapping contract
 * ---------------------------------------------------------------------------
 * qhull reports errors via a setjmp/longjmp mechanism rooted at qh->errexit.
 * qh_new_qhull installs its own setjmp for the duration of hull construction and
 * RETURNS a non-zero qh_ERR* code on failure rather than long-jumping out; the
 * shim also installs an outer setjmp target around the surrounding qhull calls
 * (teardown), so an error there is trapped too. Recoverable qhull errors
 * (degenerate input, precision failure, normal out-of-memory) therefore do not
 * abort the host process. This is NOT an absolute guarantee: qhull has a few
 * unrecoverable paths (memory-arena corruption, an error raised while already
 * handling an error, a NULL error file) that call qh_exit() and terminate the
 * process, as in upstream qhull. qhull resources are released on every return
 * path — success and error alike.
 *
 * Every non-zero qhull exit code fails the call with NOVOMODELO_QHULL_ERR_QHULL
 * and the code in `*out_qhull_exit`, precision exits (qh_ERRprec, qh_ERRsingular,
 * qh_ERRwide) included: the facet list a failed run leaves behind is partial,
 * and no facet of it is returned.
 *
 * qhull's diagnostic text (e.g. QH6154, "Initial simplex is flat") is written to
 * a captured in-memory stream (`open_memstream`, falling back to `tmpfile()`
 * and finally to `stderr` — never NULL; Windows lacks `open_memstream` and
 * starts the chain at `tmpfile()`) instead of the process's stderr, so a
 * near-coplanar cloud does not dump multi-line text from every parallel worker.
 * The captured text is discarded unread.
 *
 * ---------------------------------------------------------------------------
 * Hyperplane convention
 * ---------------------------------------------------------------------------
 * Each output facet is four doubles laid out [nx, ny, nz, d], encoding the
 * plane  nx*x + ny*y + nz*z + d = 0  with the normal (nx, ny, nz) unit-length.
 * This is qhull's native convention: facet->normal is the unit normal and
 * facet->offset is d, so the values are copied through unchanged.
 */

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Status codes
 * ========================================================================= */

/** Success: `*out_planes` and `*out_n_facets` are populated. */
#define NOVOMODELO_QHULL_OK 0

/** qhull exited with a non-zero qh_ERR* code, written to `*out_qhull_exit`. */
#define NOVOMODELO_QHULL_ERR_QHULL 1

/** The shim could not allocate the output plane buffer. */
#define NOVOMODELO_QHULL_ERR_ALLOC 2

/** A pointer argument was NULL. */
#define NOVOMODELO_QHULL_ERR_ARGUMENT 3

/* =========================================================================
 * Convex hull
 * ========================================================================= */

/** Compute the 3-D convex hull of `n_points` points and return its facet
 *  hyperplanes.
 *
 *  Inputs:
 *    - `points`   : pointer to `3 * n_points` doubles, row-major
 *                   `[x0,y0,z0, x1,y1,z1, ...]`. Borrowed; not retained.
 *    - `n_points` : number of input points. qhull itself rejects fewer than 4
 *                   (exit code qh_ERRinput).
 *
 *  Outputs:
 *    - `*out_planes`     : on NOVOMODELO_QHULL_OK, a shim-malloc'd array of
 *                          `4 * (*out_n_facets)` doubles laid out
 *                          `[nx,ny,nz,d, ...]` (one quadruple per hull facet,
 *                          normal unit-length, plane nx*x+ny*y+nz*z+d=0), which the
 *                          caller MUST release with `novomodelo_qhull_free`; NULL
 *                          otherwise.
 *    - `*out_n_facets`   : the number of hull facets written; 0 on failure.
 *    - `*out_qhull_exit` : qhull's exit code on NOVOMODELO_QHULL_ERR_QHULL; 0
 *                          otherwise.
 *
 *  Returns one of the NOVOMODELO_QHULL_* status codes above.
 */
int novomodelo_qhull_convex_hull_3d(
    const double* points,
    int           n_points,
    double**      out_planes,
    size_t*       out_n_facets,
    int*          out_qhull_exit
);

/** Free a plane array returned by `novomodelo_qhull_convex_hull_3d`.
 *
 *  The free MUST happen through this function so the buffer is released with the
 *  same allocator that produced it (the shim's `malloc`/`free`), independent of
 *  the Rust-side allocator. Passing NULL is a no-op. */
void novomodelo_qhull_free(double* planes);

#ifdef __cplusplus
}
#endif

#endif /* NOVOMODELO_QHULL_WRAPPER_H */
