#include <hip/hip_runtime.h>
#include <iostream>
#include <iomanip>
#include <assert.h>

#include "../hipspreadinterp.h"
#include "../memtransfer.h"

using namespace std;

int ROCFINUFFT_INTERP2D(int nf1, int nf2, HIPCPX* d_fw, int M,
	FLT *d_kx, FLT *d_ky, HIPCPX *d_c, ROCFINUFFT_PLAN d_plan)
/*
	This c function is written for only doing 2D interpolation. See
	test/interp2d_test.cu for usage.

	Adapted from cuFINUFFT for ROCm/HIP
*/
{
	hipEvent_t start, stop;
	hipEventCreate(&start);
	hipEventCreate(&stop);

	d_plan->kx = d_kx;
	d_plan->ky = d_ky;
	d_plan->c  = d_c;
	d_plan->fw = d_fw;

	int ier;
	d_plan->nf1 = nf1;
	d_plan->nf2 = nf2;
	d_plan->M = M;
	d_plan->maxbatchsize = 1;

	hipEventRecord(start);
	ier = ALLOCGPUMEM2D_PLAN(d_plan);
	ier = ALLOCGPUMEM2D_NUPTS(d_plan);

	if(d_plan->opts.gpu_method == 1){
		ier = HIPSPREAD2D_NUPTSDRIVEN_PROP(nf1,nf2,M,d_plan);
		if(ier != 0 ){
			printf("error: hipspread2d_nuptsdriven_prop, method(%d)\n",
				d_plan->opts.gpu_method);
			return ier;
		}
	}

	if(d_plan->opts.gpu_method == 2){
		ier = HIPSPREAD2D_SUBPROB_PROP(nf1,nf2,M,d_plan);
		if(ier != 0 ){
			printf("error: hipspread2d_subprob_prop, method(%d)\n",
				d_plan->opts.gpu_method);
			return ier;
		}
	}

#ifdef TIME
	float milliseconds = 0;
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] Obtain Interp Prop\t %.3g ms\n", milliseconds);
#endif

	hipEventRecord(start);
	ier = HIPINTERP2D(d_plan,1);
#ifdef TIME
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] Interp (%d)\t\t %5.3f ms\n", d_plan->opts.gpu_method,
		milliseconds);
#endif

	hipEventRecord(start);
	FREEGPUMEMORY2D(d_plan);
#ifdef TIME
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] Free GPU memory\t %.3g ms\n", milliseconds);
#endif
	return ier;
}

int HIPINTERP2D(ROCFINUFFT_PLAN d_plan, int blksize)
/*
	A wrapper for different interpolation methods.

	Methods available:
	(1) Non-uniform points driven
	(2) Subproblem

	Adapted from cuFINUFFT for ROCm/HIP
*/
{
	int nf1 = d_plan->nf1;
	int nf2 = d_plan->nf2;
	int M = d_plan->M;

	hipEvent_t start, stop;
	hipEventCreate(&start);
	hipEventCreate(&stop);

	int ier;
	switch(d_plan->opts.gpu_method)
	{
		case 1:
			{
				hipEventRecord(start);
				ier = HIPINTERP2D_NUPTSDRIVEN(nf1, nf2, M, d_plan, blksize);
				if(ier != 0 ){
					cout<<"error: hipinterp2d_nuptsdriven"<<endl;
					return 1;
				}
			}
			break;
		case 2:
			{
				hipEventRecord(start);
				ier = HIPINTERP2D_SUBPROB(nf1, nf2, M, d_plan, blksize);
				if(ier != 0 ){
					cout<<"error: hipinterp2d_subprob"<<endl;
					return 1;
				}
			}
			break;
		default:
			cout<<"error: incorrect method, should be 1,2"<<endl;
			return 2;
	}
#ifdef SPREADTIME
	float milliseconds = 0;
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	cout<<"[time  ]"<< " Interp " << milliseconds <<" ms"<<endl;
#endif
	return ier;
}

int HIPINTERP2D_NUPTSDRIVEN(int nf1, int nf2, int M, ROCFINUFFT_PLAN d_plan, int blksize)
{
	hipEvent_t start, stop;
	hipEventCreate(&start);
	hipEventCreate(&stop);

	dim3 threadsPerBlock;
	dim3 blocks;

	int ns=d_plan->spopts.nspread;   // psi's support in terms of number of cells
	int pirange=d_plan->spopts.pirange;
	int *d_idxnupts=d_plan->idxnupts;
	FLT es_c=d_plan->spopts.ES_c;
	FLT es_beta=d_plan->spopts.ES_beta;
	FLT sigma=d_plan->spopts.upsampfac;

	FLT* d_kx = d_plan->kx;
	FLT* d_ky = d_plan->ky;
	HIPCPX* d_c = d_plan->c;
	HIPCPX* d_fw = d_plan->fw;

	threadsPerBlock.x = 16;
	threadsPerBlock.y = 1;
	blocks.x = (M + threadsPerBlock.x - 1)/threadsPerBlock.x;
	blocks.y = 1;
	hipEventRecord(start);
	if(d_plan->opts.gpu_kerevalmeth){
		for(int t=0; t<blksize; t++){
			hipLaunchKernelGGL(Interp_2d_NUptsdriven_Horner, blocks, threadsPerBlock, 0, 0,
				d_kx, d_ky, d_c+t*M, d_fw+t*nf1*nf2, M, ns, nf1, nf2, sigma, d_idxnupts, pirange);
		}
	}else{
		for(int t=0; t<blksize; t++){
			hipLaunchKernelGGL(Interp_2d_NUptsdriven, blocks, threadsPerBlock, 0, 0,
				d_kx, d_ky, d_c+t*M, d_fw+t*nf1*nf2, M, ns, nf1, nf2, es_c, es_beta, d_idxnupts, pirange);
		}
	}

#ifdef SPREADTIME
	float milliseconds = 0;
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] \tKernel Interp_2d_NUptsdriven (%d)\t%.3g ms\n",
		d_plan->opts.gpu_kerevalmeth, milliseconds);
#endif
	return 0;
}

int HIPINTERP2D_SUBPROB(int nf1, int nf2, int M, ROCFINUFFT_PLAN d_plan, int blksize)
{
	hipEvent_t start, stop;
	hipEventCreate(&start);
	hipEventCreate(&stop);

	int ns=d_plan->spopts.nspread;// psi's support in terms of number of cells
	FLT es_c=d_plan->spopts.ES_c;
	FLT es_beta=d_plan->spopts.ES_beta;
	int maxsubprobsize=d_plan->opts.gpu_maxsubprobsize;

	// assume that bin_size_x > ns/2;
	int bin_size_x=d_plan->opts.gpu_binsizex;
	int bin_size_y=d_plan->opts.gpu_binsizey;
	int numbinx = ceil((FLT) nf1/bin_size_x);
	int numbiny = ceil((FLT) nf2/bin_size_y);

	FLT* d_kx = d_plan->kx;
	FLT* d_ky = d_plan->ky;
	HIPCPX* d_c = d_plan->c;
	HIPCPX* d_fw = d_plan->fw;

	int *d_binsize = d_plan->binsize;
	int *d_binstartpts = d_plan->binstartpts;
	int *d_numsubprob = d_plan->numsubprob;
	int *d_subprobstartpts = d_plan->subprobstartpts;
	int *d_idxnupts = d_plan->idxnupts;

	int totalnumsubprob=d_plan->totalnumsubprob;
	int *d_subprob_to_bin = d_plan->subprob_to_bin;

	int pirange=d_plan->spopts.pirange;

	FLT sigma=d_plan->opts.upsampfac;
	hipEventRecord(start);

	size_t sharedplanorysize = (bin_size_x+2*(int)ceil(ns/2.0))*(bin_size_y+2*(int)ceil(ns/2.0))*sizeof(HIPCPX);
	if(sharedplanorysize > 65536){  // HIP shared memory limit is typically 64KB
		cout<<"error: not enough shared memory"<<endl;
		return 1;
	}

	for(int t=0; t<blksize; t++){
		hipLaunchKernelGGL(Interp_2d_Subprob,
			dim3(totalnumsubprob), dim3(256), sharedplanorysize, 0,
			d_kx, d_ky, d_c+t*M, d_fw+t*nf1*nf2, M, ns, nf1, nf2, es_c, es_beta, 
			d_binstartpts, d_binsize, bin_size_x, bin_size_y, d_subprob_to_bin, 
			d_subprobstartpts, d_numsubprob, maxsubprobsize, numbinx, numbiny,
			d_idxnupts, pirange);
	}

#ifdef SPREADTIME
	float milliseconds = 0;
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] \tKernel Interp_2d_Subprob\t\t%.3g ms\n", milliseconds);
#endif
	return 0;
}