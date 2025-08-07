#include <hip/hip_runtime.h>
#include <iostream>
#include <iomanip>

#include "hipdeconvolve.h"

using namespace std;

/* Kernel for copying fw to fk with amplication by prefac/ker */
// Note: assume modeord=0: CMCL-compatible mode ordering in fk (from -N/2 up 
// to N/2-1)
__global__
void Deconvolve_1d(int ms, int nf1, HIPCPX* fw, HIPCPX *fk, FLT *fwkerhalf1)
{
	for(int i=blockDim.x*blockIdx.x+threadIdx.x; i<ms; i+=blockDim.x*gridDim.x){
		int w1 = i-ms/2 >= 0 ? i-ms/2 : nf1+i-ms/2;

		FLT kervalue = fwkerhalf1[abs(i-ms/2)];
		fk[i].x = fw[w1].x/kervalue;
		fk[i].y = fw[w1].y/kervalue;
	}
}

__global__
void Deconvolve_2d(int ms, int mt, int nf1, int nf2, HIPCPX* fw, HIPCPX *fk, 
	FLT *fwkerhalf1, FLT *fwkerhalf2)
{
	for(int i=blockDim.x*blockIdx.x+threadIdx.x; i<ms*mt; i+=blockDim.x*gridDim.x){
		int k1 = i % ms;
		int k2 = i / ms;
		int outidx = k1 + k2*ms;
		int w1 = k1-ms/2 >= 0 ? k1-ms/2 : nf1+k1-ms/2;
		int w2 = k2-mt/2 >= 0 ? k2-mt/2 : nf2+k2-mt/2;
		int inidx = w1 + w2*nf1;

		FLT kervalue = fwkerhalf1[abs(k1-ms/2)]*fwkerhalf2[abs(k2-mt/2)];
		fk[outidx].x = fw[inidx].x/kervalue;
		fk[outidx].y = fw[inidx].y/kervalue;
	}
}

__global__
void Deconvolve_3d(int ms, int mt, int mu, int nf1, int nf2, int nf3, HIPCPX* fw, 
	HIPCPX *fk, FLT *fwkerhalf1, FLT *fwkerhalf2, FLT *fwkerhalf3)
{
	for(int i=blockDim.x*blockIdx.x+threadIdx.x; i<ms*mt*mu; i+=blockDim.x*
		gridDim.x){
		int k1 = i % ms;
		int k2 = (i / ms) % mt;
		int k3 = (i / ms / mt);
		int outidx = k1 + k2*ms + k3*ms*mt;
		int w1 = k1-ms/2 >= 0 ? k1-ms/2 : nf1+k1-ms/2;
		int w2 = k2-mt/2 >= 0 ? k2-mt/2 : nf2+k2-mt/2;
		int w3 = k3-mu/2 >= 0 ? k3-mu/2 : nf3+k3-mu/2;
		int inidx = w1 + w2*nf1 + w3*nf1*nf2;

		FLT kervalue = fwkerhalf1[abs(k1-ms/2)]*fwkerhalf2[abs(k2-mt/2)]*
			fwkerhalf3[abs(k3-mu/2)];
		fk[outidx].x = fw[inidx].x/kervalue;
		fk[outidx].y = fw[inidx].y/kervalue;
	}
}

/* Kernel for copying fk to fw with same amplication */
__global__
void Amplify_1d(int ms, int nf1, HIPCPX* fw, HIPCPX *fk, FLT *fwkerhalf1)
{
	for(int i=blockDim.x*blockIdx.x+threadIdx.x; i<ms; i+=blockDim.x*gridDim.x){
		int w1 = i-ms/2 >= 0 ? i-ms/2 : nf1+i-ms/2;

		FLT kervalue = fwkerhalf1[abs(i-ms/2)];
		fw[w1].x = fk[i].x/kervalue;
		fw[w1].y = fk[i].y/kervalue;
	}
}

__global__
void Amplify_2d(int ms, int mt, int nf1, int nf2, HIPCPX* fw, HIPCPX *fk, 
	FLT *fwkerhalf1, FLT *fwkerhalf2)
{
	for(int i=blockDim.x*blockIdx.x+threadIdx.x; i<ms*mt; i+=blockDim.x*gridDim.x){
		int k1 = i % ms;
		int k2 = i / ms;
		int inidx = k1 + k2*ms;
		int w1 = k1-ms/2 >= 0 ? k1-ms/2 : nf1+k1-ms/2;
		int w2 = k2-mt/2 >= 0 ? k2-mt/2 : nf2+k2-mt/2;
		int outidx = w1 + w2*nf1;

		FLT kervalue = fwkerhalf1[abs(k1-ms/2)]*fwkerhalf2[abs(k2-mt/2)];
		fw[outidx].x = fk[inidx].x/kervalue;
		fw[outidx].y = fk[inidx].y/kervalue;
	}
}

__global__
void Amplify_3d(int ms, int mt, int mu, int nf1, int nf2, int nf3, HIPCPX* fw, 
	HIPCPX *fk, FLT *fwkerhalf1, FLT *fwkerhalf2, FLT *fwkerhalf3)
{
	for(int i=blockDim.x*blockIdx.x+threadIdx.x; i<ms*mt*mu; 
		i+=blockDim.x*gridDim.x){
		int k1 = i % ms;
		int k2 = (i / ms) % mt;
		int k3 = (i / ms / mt);
		int inidx = k1 + k2*ms + k3*ms*mt;
		int w1 = k1-ms/2 >= 0 ? k1-ms/2 : nf1+k1-ms/2;
		int w2 = k2-mt/2 >= 0 ? k2-mt/2 : nf2+k2-mt/2;
		int w3 = k3-mu/2 >= 0 ? k3-mu/2 : nf3+k3-mu/2;
		int outidx = w1 + w2*nf1 + w3*nf1*nf2;

		FLT kervalue = fwkerhalf1[abs(k1-ms/2)]*fwkerhalf2[abs(k2-mt/2)]*
			fwkerhalf3[abs(k3-mu/2)];
		fw[outidx].x = fk[inidx].x/kervalue;
		fw[outidx].y = fk[inidx].y/kervalue;
	}
}

int HIPDECONVOLVE1D(ROCFINUFFT_PLAN d_plan, int blksize)
/* 
	wrapper for deconvolution & amplication in 1D.

	Adapted from cuFINUFFT by Melody Shih 11/21/21
*/
{
	int ms=d_plan->ms;
	int nf1=d_plan->nf1;
	int nmodes=ms;
	int maxbatchsize=d_plan->maxbatchsize;

	dim3 grid((nmodes+256-1)/256);
	dim3 block(256);

	if(d_plan->spopts.spread_direction == 1){
		for(int t=0; t<blksize; t++){
			hipLaunchKernelGGL(Deconvolve_1d, grid, block, 0, 0,
				ms, nf1, d_plan->fw+t*nf1, d_plan->fk+t*nmodes, d_plan->fwkerhalf1);
		}
	}else{
		hipMemset(d_plan->fw, 0, maxbatchsize*nf1*sizeof(HIPCPX));
		for(int t=0; t<blksize; t++){
			hipLaunchKernelGGL(Amplify_1d, grid, block, 0, 0,
				ms, nf1, d_plan->fw+t*nf1, d_plan->fk+t*nmodes, d_plan->fwkerhalf1);
#ifdef DEBUG
			CPX* h_fw;
			h_fw = (CPX*) malloc(nf1*sizeof(CPX));
			hipMemcpy(h_fw, d_plan->fw, nf1*sizeof(HIPCPX), hipMemcpyDeviceToHost);
			for(int i=0; i<nf1; i++){
				printf("(%g,%g)",h_fw[i].real(),h_fw[i].imag());
			}
			free(h_fw);
#endif
		}
	}
	return 0;
}

int HIPDECONVOLVE2D(ROCFINUFFT_PLAN d_plan, int blksize)
/* 
	wrapper for deconvolution & amplication in 2D.

	Adapted from cuFINUFFT by Melody Shih 07/25/19
*/
{
	int ms=d_plan->ms;
	int mt=d_plan->mt;
	int nf1=d_plan->nf1;
	int nf2=d_plan->nf2;
	int nmodes=ms*mt;
	int maxbatchsize=d_plan->maxbatchsize;

	dim3 grid((nmodes+256-1)/256);
	dim3 block(256);

	if(d_plan->spopts.spread_direction == 1){
		for(int t=0; t<blksize; t++){
			hipLaunchKernelGGL(Deconvolve_2d, grid, block, 0, 0,
				ms, mt, nf1, nf2, d_plan->fw+t*nf1*nf2, d_plan->fk+t*nmodes,
				d_plan->fwkerhalf1, d_plan->fwkerhalf2);
		}
	}else{
		hipMemset(d_plan->fw, 0, maxbatchsize*nf1*nf2*sizeof(HIPCPX));
		for(int t=0; t<blksize; t++){
			hipLaunchKernelGGL(Amplify_2d, grid, block, 0, 0,
				ms, mt, nf1, nf2, d_plan->fw+t*nf1*nf2, d_plan->fk+t*nmodes,
				d_plan->fwkerhalf1, d_plan->fwkerhalf2);
#ifdef DEBUG
			CPX* h_fw;
			h_fw = (CPX*) malloc(nf1*nf2*sizeof(CPX));
			hipMemcpy2D(h_fw, nf1*sizeof(HIPCPX), d_plan->fw, nf1*sizeof(HIPCPX),
				nf1*sizeof(HIPCPX), nf2, hipMemcpyDeviceToHost);
			for(int j=0; j<nf2; j++){
				for(int i=0; i<nf1; i++){
					printf("(%g,%g)",h_fw[i+j*nf1].real(),h_fw[i+j*nf1].imag());
				}
				printf("\n");
			}
			free(h_fw);
#endif
		}
	}
	return 0;
}

int HIPDECONVOLVE3D(ROCFINUFFT_PLAN d_plan, int blksize)
/* 
	wrapper for deconvolution & amplication in 3D.

	Adapted from cuFINUFFT by Melody Shih 07/25/19
*/
{
	int ms=d_plan->ms;
	int mt=d_plan->mt;
	int mu=d_plan->mu;
	int nf1=d_plan->nf1;
	int nf2=d_plan->nf2;
	int nf3=d_plan->nf3;
	int nmodes=ms*mt*mu;
	int maxbatchsize=d_plan->maxbatchsize;

	dim3 grid((nmodes+256-1)/256);
	dim3 block(256);

	if(d_plan->spopts.spread_direction == 1){
		for(int t=0; t<blksize; t++){
			hipLaunchKernelGGL(Deconvolve_3d, grid, block, 0, 0,
				ms, mt, mu, nf1, nf2, nf3, d_plan->fw+t*nf1*nf2*nf3, 
				d_plan->fk+t*nmodes, d_plan->fwkerhalf1, d_plan->fwkerhalf2, 
				d_plan->fwkerhalf3);
		}
	}else{
		hipMemset(d_plan->fw, 0, maxbatchsize*nf1*nf2*nf3*sizeof(HIPCPX));
		for(int t=0; t<blksize; t++){
			hipLaunchKernelGGL(Amplify_3d, grid, block, 0, 0,
				ms, mt, mu, nf1, nf2, nf3, d_plan->fw+t*nf1*nf2*nf3, 
				d_plan->fk+t*nmodes, d_plan->fwkerhalf1, d_plan->fwkerhalf2, 
				d_plan->fwkerhalf3);
#ifdef DEBUG
			CPX* h_fw;
			h_fw = (CPX*) malloc(nf1*nf2*nf3*sizeof(CPX));
			hipMemcpy(h_fw, d_plan->fw, nf1*nf2*nf3*sizeof(HIPCPX), hipMemcpyDeviceToHost);
			for(int k=0; k<nf3; k++){
				for(int j=0; j<nf2; j++){
					for(int i=0; i<nf1; i++){
						printf("(%g,%g)",h_fw[i+j*nf1+k*nf1*nf2].real(),
							h_fw[i+j*nf1+k*nf1*nf2].imag());
					}
					printf("\n");
				}
				printf("\n");
			}
			free(h_fw);
#endif
		}
	}
	return 0;
}