// Main header file for ROCFINUFFT library - ROCm/HIP port of cuFINUFFT

#ifndef ROCFINUFFT_H
#define ROCFINUFFT_H

// ROCm/HIP includes
#include <hip/hip_runtime.h>
#include <rocfft/rocfft.h>

// Standard includes
#include <stdlib.h>

// Precision-independent interface
#include "rocfinufft_eitherprec.h"

#ifdef __cplusplus
extern "C" {
#endif

// Double precision interface
int rocfinufft_default_opts(int type, int dim, rocfinufft_opts* opts);

int rocfinufft_makeplan(int type, int dim, int *n_modes, int iflag,
                        int ntransf, double tol, int maxbatchsize,
                        rocfinufft_plan *d_plan_ptr, rocfinufft_opts *opts);

int rocfinufft_setpts(int M, double* h_kx, double* h_ky, double* h_kz, 
                      int N, double *h_s, double *h_t, double *h_u, 
                      rocfinufft_plan d_plan);

int rocfinufft_execute(hipDoubleComplex* h_c, hipDoubleComplex* h_fk, 
                       rocfinufft_plan d_plan);

int rocfinufft_destroy(rocfinufft_plan d_plan);

// Single precision interface
int rocfinufftf_default_opts(int type, int dim, rocfinufft_opts* opts);

int rocfinufftf_makeplan(int type, int dim, int *n_modes, int iflag,
                         int ntransf, float tol, int maxbatchsize,
                         rocfinufftf_plan *d_plan_ptr, rocfinufft_opts *opts);

int rocfinufftf_setpts(int M, float* h_kx, float* h_ky, float* h_kz,
                       int N, float *h_s, float *h_t, float *h_u,
                       rocfinufftf_plan d_plan);

int rocfinufftf_execute(hipFloatComplex* h_c, hipFloatComplex* h_fk,
                        rocfinufftf_plan d_plan);

int rocfinufftf_destroy(rocfinufftf_plan d_plan);

#ifdef __cplusplus
}
#endif

#endif // ROCFINUFFT_H