// Switchable-precision interface template for rocfinufft. Used by rocfinufft.h
// Internal use only: users should link to rocfinufft.h

#if (!defined(__ROCFINUFFT_H__) && !defined(SINGLE)) || \
  (!defined(__ROCFINUFFTF_H__) && defined(SINGLE))
// (note we entered one level of conditional until the end of this header)
// Make sure we don't include double or single headers more than once...

#include <cstdlib>
#include <rocfft/rocfft.h>
#include <hip/hip_runtime.h>
#include <assert.h>
#include "rocfinufft_opts.h"
#include "../src/precision_independent.h"
#include "rocfinufft_errors.h"

#include "../contrib/utils.h"
#include "../contrib/dataTypes.h"
#include "../contrib/spreadinterp.h"
#include "../contrib/utils_fp.h"

#ifndef SINGLE
#define __ROCFINUFFT_H__
#else
#define __ROCFINUFFTF_H__
#endif

/* Undefine things so we don't get warnings/errors later */
#undef ROCFINUFFT_DEFAULT_OPTS
#undef ROCFINUFFT_MAKEPLAN
#undef ROCFINUFFT_SETPTS
#undef ROCFINUFFT_EXECUTE
#undef ROCFINUFFT_DESTROY
#undef ROCFINUFFT1D1_EXEC
#undef ROCFINUFFT1D2_EXEC
#undef ROCFINUFFT2D1_EXEC
#undef ROCFINUFFT2D2_EXEC
#undef ROCFINUFFT3D1_EXEC
#undef ROCFINUFFT3D2_EXEC
#undef SETUP_BINSIZE

/* ROCm/HIP complex types mapping */
#ifdef SINGLE
typedef hipFloatComplex HIPCPX;
typedef float FLT;
#define ROCFFT_TYPE ROCFFT_TYPE_COMPLEX
#else
typedef hipDoubleComplex HIPCPX;
typedef double FLT;
#define ROCFFT_TYPE ROCFFT_TYPE_DOUBLE_COMPLEX
#endif

#ifdef SINGLE
#define ROCFINUFFT_DEFAULT_OPTS rocfinufftf_default_opts
#define ROCFINUFFT_MAKEPLAN rocfinufftf_makeplan
#define ROCFINUFFT_SETPTS rocfinufftf_setpts
#define ROCFINUFFT_EXECUTE rocfinufftf_execute
#define ROCFINUFFT_DESTROY rocfinufftf_destroy
#define ROCFINUFFT1D1_EXEC rocfinufftf1d1_exec
#define ROCFINUFFT1D2_EXEC rocfinufftf1d2_exec
#define ROCFINUFFT2D1_EXEC rocfinufftf2d1_exec
#define ROCFINUFFT2D2_EXEC rocfinufftf2d2_exec
#define ROCFINUFFT3D1_EXEC rocfinufftf3d1_exec
#define ROCFINUFFT3D2_EXEC rocfinufftf3d2_exec
#define SETUP_BINSIZE setup_binsizef
#define ROCFINUFFT_PLAN_S rocfinufftf_plan_s
#define ROCFINUFFT_PLAN rocfinufftf_plan
#else
#define ROCFINUFFT_DEFAULT_OPTS rocfinufft_default_opts
#define ROCFINUFFT_MAKEPLAN rocfinufft_makeplan
#define ROCFINUFFT_SETPTS rocfinufft_setpts
#define ROCFINUFFT_EXECUTE rocfinufft_execute
#define ROCFINUFFT_DESTROY rocfinufft_destroy
#define ROCFINUFFT1D1_EXEC rocfinufft1d1_exec
#define ROCFINUFFT1D2_EXEC rocfinufft1d2_exec
#define ROCFINUFFT2D1_EXEC rocfinufft2d1_exec
#define ROCFINUFFT2D2_EXEC rocfinufft2d2_exec
#define ROCFINUFFT3D1_EXEC rocfinufft3d1_exec
#define ROCFINUFFT3D2_EXEC rocfinufft3d2_exec
#define SETUP_BINSIZE setup_binsize
#define ROCFINUFFT_PLAN_S rocfinufft_plan_s
#define ROCFINUFFT_PLAN rocfinufft_plan
#endif

typedef struct ROCFINUFFT_PLAN_S {
	rocfinufft_opts  opts;
	SPREAD_OPTS     spopts;

	int type;
	int dim;
	int M;
	int nf1;
	int nf2;
	int nf3;
	int ms;
	int mt;
	int mu;
	int ntransf;
	int maxbatchsize;
	int iflag;

	int totalnumsubprob;
	int byte_now;
	FLT *fwkerhalf1;
	FLT *fwkerhalf2;
	FLT *fwkerhalf3;

	FLT *kx;
	FLT *ky;
	FLT *kz;
	HIPCPX *c;
	HIPCPX *fw;
	HIPCPX *fk;

	// Arrays that used in subprob method
	int *idxnupts;//length: #nupts, index of the nupts in the bin-sorted order
	int *sortidx; //length: #nupts, order inside the bin the nupt belongs to
	int *numsubprob; //length: #bins,  number of subproblems in each bin
	int *binsize; //length: #bins, number of nonuniform ponits in each bin
	int *binstartpts; //length: #bins, exclusive scan of array binsize
	int *subprob_to_bin;//length: #subproblems, the bin the subproblem works on 
	int *subprobstartpts;//length: #bins, exclusive scan of array numsubprob

	// Extra arrays for Paul's method
	int *finegridsize;
	int *fgstartpts;

	// Arrays for 3d (need to sort out)
	int *numnupts;
	int *subprob_to_nupts;

	rocfft_plan fftplan;
	hipStream_t *streams;

} ROCFINUFFT_PLAN_S;

//The plan that is passed around is a pointer to a struct.
//makeplan will utilize a double pointer.
//This encourages bindings to treat the struct as opaque.
typedef struct ROCFINUFFT_PLAN_S * ROCFINUFFT_PLAN;

/* We include common.h here because it depends on SPREAD_OPTS and
   ROCFINUFFT_PLAN_S structs being completely defined first. */
#include "../contrib/common.h"

#define checkRocfftErrors(call)

#ifdef __cplusplus
extern "C" {
#endif
int ROCFINUFFT_DEFAULT_OPTS(int type, int dim, rocfinufft_opts *opts);
int ROCFINUFFT_MAKEPLAN(int type, int dim, int *n_modes, int iflag,
		       int ntransf, FLT tol, int maxbatchsize,
		       ROCFINUFFT_PLAN *d_plan_ptr, rocfinufft_opts *opts);
int ROCFINUFFT_SETPTS(int M, FLT* h_kx, FLT* h_ky, FLT* h_kz, int N, FLT *h_s,
	FLT *h_t, FLT *h_u, ROCFINUFFT_PLAN d_plan);
int ROCFINUFFT_EXECUTE(HIPCPX* h_c, HIPCPX* h_fk, ROCFINUFFT_PLAN d_plan);
int ROCFINUFFT_DESTROY(ROCFINUFFT_PLAN d_plan);
#ifdef __cplusplus
}
#endif

// 1d
int ROCFINUFFT1D1_EXEC(HIPCPX* d_c, HIPCPX* d_fk, ROCFINUFFT_PLAN d_plan);
int ROCFINUFFT1D2_EXEC(HIPCPX* d_c, HIPCPX* d_fk, ROCFINUFFT_PLAN d_plan);

// 2d
int ROCFINUFFT2D1_EXEC(HIPCPX* d_c, HIPCPX* d_fk, ROCFINUFFT_PLAN d_plan);
int ROCFINUFFT2D2_EXEC(HIPCPX* d_c, HIPCPX* d_fk, ROCFINUFFT_PLAN d_plan);

// 3d
int ROCFINUFFT3D1_EXEC(HIPCPX* d_c, HIPCPX* d_fk, ROCFINUFFT_PLAN d_plan);
int ROCFINUFFT3D2_EXEC(HIPCPX* d_c, HIPCPX* d_fk, ROCFINUFFT_PLAN d_plan);

#endif