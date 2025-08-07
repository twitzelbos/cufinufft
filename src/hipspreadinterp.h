// Hip-specific headers and definitions for spreading/interpolation - ROCm port

#ifndef HIPSPREADINTERP_H
#define HIPSPREADINTERP_H

#include <hip/hip_runtime.h>
#include <rocfinufft_eitherprec.h>

// ROCm/HIP equivalent of CUDA spreading functions
#ifdef SINGLE
#define HIPSPREAD1D hipspread1df
#define HIPSPREAD2D hipspread2df
#define HIPSPREAD3D hipspread3df
#define HIPINTERP1D hipinterp1df
#define HIPINTERP2D hipinterp2df
#define HIPINTERP3D hipinterp3df
#else
#define HIPSPREAD1D hipspread1d
#define HIPSPREAD2D hipspread2d
#define HIPSPREAD3D hipspread3d
#define HIPINTERP1D hipinterp1d
#define HIPINTERP2D hipinterp2d
#define HIPINTERP3D hipinterp3d
#endif

// Function declarations for spreading operations
int HIPSPREAD1D(int nf1, FLT *d_u, int M, FLT *d_x, HIPCPX *d_c, int ns);
int HIPSPREAD2D(int nf1, int nf2, FLT *d_u, int M, FLT *d_x, FLT *d_y, HIPCPX *d_c, int ns);
int HIPSPREAD3D(int nf1, int nf2, int nf3, FLT *d_u, int M, FLT *d_x, FLT *d_y, FLT *d_z, HIPCPX *d_c, int ns);

// Function declarations for interpolation operations  
int HIPINTERP1D(int nf1, FLT *d_u, int M, FLT *d_x, HIPCPX *d_c, int ns);
int HIPINTERP2D(int nf1, int nf2, FLT *d_u, int M, FLT *d_x, FLT *d_y, HIPCPX *d_c, int ns);
int HIPINTERP3D(int nf1, int nf2, int nf3, FLT *d_u, int M, FLT *d_x, FLT *d_y, FLT *d_z, HIPCPX *d_c, int ns);

#endif // HIPSPREADINTERP_H