/* Thin C shim around the reentrant qhull library (libqhull_r).
 *
 * Computes the 3-D convex hull of a flat point array and returns the facet
 * hyperplanes (unit normal + offset) through a stable, qhull-free C surface.
 * See qhull_wrapper.h for the full contract (determinism options, error
 * trapping, hyperplane convention, status codes).
 *
 * Every qhull call is confined to this translation unit; the public surface
 * exposes no qhull types.
 */

#include "qhull_wrapper.h"

#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>

/* qhull_ra.h pulls in libqhull_r.h (data types, FORALLfacets, QHULL_LIB_CHECK,
 * qh_zero / qh_new_qhull / qh_freeqhull / qh_memfreeshort) plus the reentrant
 * internals. The header is included by relative name; the vendored
 * `libqhull_r/` directory is on the compiler include path (set in build.rs). */
#include "qhull_ra.h"

/* Dimension of the hull this shim computes. The flat point stride and the
 * per-facet output width (4 = 3 normal components + 1 offset) are derived from
 * it; only DIM == 3 is supported by the fixed [nx,ny,nz,d] output layout. */
#define NOVOMODELO_QHULL_DIM 3

/* Per-facet output width: nx, ny, nz, d. */
#define NOVOMODELO_QHULL_PLANE_STRIDE 4

/* Fixed qhull option string. "qhull" is the conventional command prefix; "Qt"
 * triangulates the hull into simplicial facets so each facet has one
 * unambiguous unit normal; "Pp" suppresses qhull's precision warnings (a
 * narrow/degenerate cloud would otherwise print multi-line diagnostics to
 * stderr from every parallel per-hydro worker — genuine errors are surfaced
 * through the returned status instead). "Pp" is output-only and does not change
 * the hull geometry (the determinism gate verifies the facet output stays
 * bit-identical). Joggle ("QJ") is deliberately omitted — no randomized
 * perturbation. See the header's determinism contract. */
static const char NOVOMODELO_QHULL_FLAGS[] = "qhull Qt Pp";

int novomodelo_qhull_convex_hull_3d(
    const double* points,
    int           n_points,
    double**      out_planes,
    size_t*       out_n_facets,
    int*          out_qhull_exit
) {
    /* Establish the failure post-condition up front: on every non-OK return the
     * plane out-params are NULL/0 so the caller never frees a dangling buffer. */
    if (out_planes != NULL) {
        *out_planes = NULL;
    }
    if (out_n_facets != NULL) {
        *out_n_facets = 0;
    }
    if (out_qhull_exit != NULL) {
        *out_qhull_exit = 0;
    }

    if (points == NULL || out_planes == NULL || out_n_facets == NULL || out_qhull_exit == NULL) {
        return NOVOMODELO_QHULL_ERR_ARGUMENT;
    }

    /* Verify the linked libqhull_r matches the headers this shim compiled
     * against (struct sizes / reentrant ABI). On mismatch qh_lib_check aborts;
     * it is a build-configuration guard, not a runtime input error. */
    QHULL_LIB_CHECK

    /* Capture qhull's error stream instead of leaking it to the process's
     * stderr from every parallel per-hydro worker. `open_memstream` grows as
     * needed, so a multi-line diagnostic never overflows a fixed buffer. On
     * `ERRmem` exhaustion (the only realistic `open_memstream` failure) fall
     * back to `tmpfile()`, and only if THAT also fails fall back to `stderr` —
     * never NULL, which `qh_fprintf` treats as a fatal internal abort (see the
     * header's error-trapping contract). The captured text is discarded unread:
     * a failure reaches the caller as qhull's exit code. */
    char*  diag_buf = NULL;
    size_t diag_size = 0;
    FILE*  diag_stream = NULL;
#if defined(_WIN32)
    /* open_memstream is POSIX-2008 and absent on MSVC — calling it is an
     * unresolved external symbol at link time, not a runtime NULL the check
     * below could catch — so Windows starts the fallback chain at tmpfile();
     * diag_buf/diag_size stay NULL/0 and free(diag_buf) below is a no-op. */
    diag_stream = tmpfile();
#else
    diag_stream = open_memstream(&diag_buf, &diag_size);
    if (diag_stream == NULL) {
        diag_stream = tmpfile();
    }
#endif
    FILE* err_stream = (diag_stream != NULL) ? diag_stream : stderr;

    /* Reentrant qhull instance lives on the stack — no global state, so
     * concurrent hulls on different threads cannot interfere. */
    qhT qh_qh;
    qhT* qh = &qh_qh;
    qh_zero(qh, err_stream);

    double* planes = NULL;
    int     status = NOVOMODELO_QHULL_OK;

    /* Install qhull's longjmp error target, so a qhull error outside
     * qh_new_qhull (which traps its own) returns here instead of aborting. */
    int exitcode = setjmp(qh->errexit);
    if (!exitcode) {
        qh->NOerrexit = False;

        /* ismalloc = False: `points` is borrowed; qhull must not free or take
         * ownership of it. The cast drops const because qh_new_qhull takes a
         * non-const coordT*; qhull does not mutate the array when joggle is off
         * (no "QJ"), so this is sound. NULL outfile suppresses result printing. */
        int qhull_exit = qh_new_qhull(
            qh,
            NOVOMODELO_QHULL_DIM,
            n_points,
            (coordT*)points,
            False,
            (char*)NOVOMODELO_QHULL_FLAGS,
            NULL,
            err_stream
        );

        /* Any non-zero exit is a failure, precision exits included: a facet
         * list left by a failed run is partial, so none of it is read. */
        if (qhull_exit != 0) {
            *out_qhull_exit = qhull_exit;
            status = NOVOMODELO_QHULL_ERR_QHULL;
        } else {
            facetT* facet = NULL;
            size_t  n_facets = 0;
            FORALLfacets {
                n_facets++;
            }

            if (n_facets > 0) {
                /* Allocate the output buffer with the shim's allocator so the
                 * Rust side releases it via novomodelo_qhull_free. */
                planes = (double*)malloc(n_facets * NOVOMODELO_QHULL_PLANE_STRIDE * sizeof(double));
                if (planes == NULL) {
                    status = NOVOMODELO_QHULL_ERR_ALLOC;
                } else {
                    /* qhull's facet->normal is already unit-length and
                     * facet->offset is d for normal·x + offset = 0, so the values
                     * are copied through unchanged. */
                    size_t idx = 0;
                    FORALLfacets {
                        double* dst = planes + idx * NOVOMODELO_QHULL_PLANE_STRIDE;
                        dst[0] = (double)facet->normal[0];
                        dst[1] = (double)facet->normal[1];
                        dst[2] = (double)facet->normal[2];
                        dst[3] = (double)facet->offset;
                        idx++;
                    }

                    *out_planes = planes;
                    *out_n_facets = n_facets;
                }
            }
        }
    } else {
        *out_qhull_exit = exitcode;
        status = NOVOMODELO_QHULL_ERR_QHULL;
    }

    /* Block further longjmp-based error handling while we tear down: any error
     * during freeing must not jump back into the (now-consumed) setjmp frame. */
    qh->NOerrexit = True;

    /* Release qhull resources on EVERY path — success and error alike — so no
     * qhull memory leaks. qh_freeqhull frees the qhull data structures;
     * qh_memfreeshort frees qhull's short-memory pools. !qh_ALL retains the
     * memory-arena bookkeeping that qh_memfreeshort then reclaims. */
    qh_freeqhull(qh, !qh_ALL);
    int curlong = 0;
    int totlong = 0;
    qh_memfreeshort(qh, &curlong, &totlong);

    /* Close and discard the captured diagnostic stream on every path. Closing
     * an `open_memstream` finalizes `diag_buf`/`diag_size`, which we then free
     * without reading; closing a `tmpfile()` fallback deletes it. `err_stream`
     * is `stderr` only when both captures failed, in which case `diag_stream`
     * is NULL and there is nothing to close here. */
    if (diag_stream != NULL) {
        fclose(diag_stream);
    }
    free(diag_buf);

    return status;
}

void novomodelo_qhull_free(double* planes) {
    /* free(NULL) is a no-op, so no NULL guard is needed; the same allocator
     * (malloc) that produced the buffer releases it here. */
    free(planes);
}
