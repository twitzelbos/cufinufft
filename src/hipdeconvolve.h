#ifndef __HIPDECONVOLVE_H__
#define __HIPDECONVOLVE_H__

#include <rocfinufft_eitherprec.h>

__global__
void Deconvolve_1d(int ms, int nf1, HIPCPX* fw, HIPCPX *fk, 
	FLT *fwkerhalf1);
__global__
void Amplify_1d(int ms, int nf1, HIPCPX* fw, HIPCPX *fk, 
	FLT *fwkerhalf1);

__global__
void Deconvolve_2d(int ms, int mt, int nf1, int nf2, HIPCPX* fw, 
	HIPCPX *fk, FLT *fwkerhalf1, FLT *fwkerhalf2);
__global__
void Amplify_2d(int ms, int mt, int nf1, int nf2, HIPCPX* fw, 
	HIPCPX *fk, FLT *fwkerhalf1, FLT *fwkerhalf2);

__global__
void Deconvolve_3d(int ms, int mt, int mu, int nf1, int nf2, int nf3, 
	HIPCPX* fw, HIPCPX *fk, FLT *fwkerhalf1, FLT *fwkerhalf2, 
	FLT *fwkerhalf3);
__global__
void Amplify_3d(int ms, int mt, int mu, int nf1, int nf2, int nf3, 
	HIPCPX* fw, HIPCPX *fk, FLT *fwkerhalf1, FLT *fwkerhalf2, FLT *fwkerhalf3);

int HIPDECONVOLVE1D(ROCFINUFFT_PLAN d_mem, int blksize);
int HIPDECONVOLVE2D(ROCFINUFFT_PLAN d_mem, int blksize);
int HIPDECONVOLVE3D(ROCFINUFFT_PLAN d_mem, int blksize);
#endif