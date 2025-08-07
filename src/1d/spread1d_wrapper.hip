#include <hip/hip_runtime.h>
#include <iostream>
#include <iomanip>
#include <assert.h>

#include <rocprim/rocprim.hpp>

#include "../hipspreadinterp.h"
#include "../memtransfer.h"

using namespace std;

int ROCFINUFFT_SPREAD1D(int nf1, HIPCPX* d_fw, int M, FLT *d_kx, HIPCPX *d_c, 
	ROCFINUFFT_PLAN d_plan)
/*
	This c function is written for only doing 1D spreading. See
	test/spread1d_test.cu for usage.

	note: not allocate,transfer and free memories on gpu.
	Adapted from cuFINUFFT by Melody Shih 11/21/21
*/
{
	hipEvent_t start, stop;
	hipEventCreate(&start);
	hipEventCreate(&stop);

	d_plan->kx = d_kx;
	d_plan->c  = d_c;
	d_plan->fw = d_fw;

	int ier;
	d_plan->nf1 = nf1;
	d_plan->M = M;
	d_plan->maxbatchsize = 1;

	hipEventRecord(start);
	ier = ALLOCGPUMEM1D_PLAN(d_plan);
	ier = ALLOCGPUMEM1D_NUPTS(d_plan);

	if(d_plan->opts.gpu_method == 1){
		ier = HIPSPREAD1D_NUPTSDRIVEN_PROP(nf1,M,d_plan);
		if(ier != 0 ){
			printf("error: hipspread1d_nuptsdriven_prop, method(%d)\n",
				d_plan->opts.gpu_method);
			return ier;
		}
	}

	if(d_plan->opts.gpu_method == 2){
		ier = HIPSPREAD1D_SUBPROB_PROP(nf1,M,d_plan);
		if(ier != 0 ){
			printf("error: hipspread1d_subprob_prop, method(%d)\n",
				d_plan->opts.gpu_method);
			return ier;
		}
	}

#ifdef TIME
	float milliseconds = 0;
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] Obtain Spread Prop\t %.3g ms\n", milliseconds);
#endif

	hipEventRecord(start);
	ier = HIPSPREAD1D(d_plan,1);
#ifdef TIME
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] Spread (%d)\t\t %5.3f ms\n", d_plan->opts.gpu_method,
		milliseconds);
#endif

	hipEventRecord(start);
	FREEGPUMEMORY1D(d_plan);
#ifdef TIME
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] Free GPU memory\t %.3g ms\n", milliseconds);
#endif
	return ier;
}

int HIPSPREAD1D(ROCFINUFFT_PLAN d_plan, int blksize)
/*
	A wrapper for different spreading methods.

	Methods available:
	(1) Non-uniform points driven
	(2) Subproblem

	Adapted from cuFINUFFT by Melody Shih 11/21/21
*/
{
	int nf1 = d_plan->nf1;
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
				ier = HIPSPREAD1D_NUPTSDRIVEN(nf1, M, d_plan, blksize);
				if(ier != 0 ){
					cout<<"error: hipspread1d_nuptsdriven"<<endl;
					return 1;
				}
			}
			break;
		case 2:
			{
				hipEventRecord(start);
				ier = HIPSPREAD1D_SUBPROB(nf1, M, d_plan, blksize);
				if(ier != 0 ){
					cout<<"error: hipspread1d_subprob"<<endl;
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
	cout<<"[time  ]"<< " Spread " << milliseconds <<" ms"<<endl;
#endif
	return ier;
}

int HIPSPREAD1D_NUPTSDRIVEN_PROP(int nf1, int M, ROCFINUFFT_PLAN d_plan)
{
	hipEvent_t start, stop;
	hipEventCreate(&start);
	hipEventCreate(&stop);

	if(d_plan->opts.gpu_sort){
		int bin_size_x=d_plan->opts.gpu_binsizex;
		if(bin_size_x < 0){
			cout<<"error: invalid binsize (binsizex) = ("<<bin_size_x<<")"<<endl;
			return 1; 
		}

		int numbins = ceil((FLT) nf1/bin_size_x);
#ifdef DEBUG
		cout<<"[debug ] Dividing the uniform grids to bin size["
			<<d_plan->opts.gpu_binsizex<<"]"<<endl;
		cout<<"[debug ] numbins = ["<<numbins<<"]"<<endl;
#endif

		FLT*   d_kx = d_plan->kx;
		int *d_binsize = d_plan->binsize;
		int *d_binstartpts = d_plan->binstartpts;
		int *d_sortidx = d_plan->sortidx;
		int *d_idxnupts = d_plan->idxnupts;

		int pirange = d_plan->spopts.pirange;

		hipEventRecord(start);
		hipMemset(d_binsize,0,numbins*sizeof(int));
		
		dim3 block(1024);
		dim3 grid((M+block.x-1)/block.x);
		hipLaunchKernelGGL(CalcBinSize_noghost_1d, grid, block, 0, 0,
			M,nf1,bin_size_x,numbins,d_binsize,d_kx,d_sortidx,pirange);

#ifdef SPREADTIME
		float milliseconds = 0;
		hipEventRecord(stop);
		hipEventSynchronize(stop);
		hipEventElapsedTime(&milliseconds, start, stop);
		printf("[time  ] \tKernel CalcBinSize_noghost_1d \t\t%.3g ms\n",
			milliseconds);
#endif

		hipEventRecord(start);
		// Use rocPRIM for exclusive scan
		void* temp_storage = nullptr;
		size_t temp_storage_bytes = 0;
		rocprim::exclusive_scan(temp_storage, temp_storage_bytes, 
			d_binsize, d_binstartpts, 0, numbins, rocprim::plus<int>());
		hipMalloc(&temp_storage, temp_storage_bytes);
		rocprim::exclusive_scan(temp_storage, temp_storage_bytes, 
			d_binsize, d_binstartpts, 0, numbins, rocprim::plus<int>());
		hipFree(temp_storage);

#ifdef SPREADTIME
		hipEventRecord(stop);
		hipEventSynchronize(stop);
		hipEventElapsedTime(&milliseconds, start, stop);
		printf("[time  ] \tKernel BinStartPts_1d \t\t\t%.3g ms\n", milliseconds);
#endif

		hipEventRecord(start);
		hipLaunchKernelGGL(CalcInvertofGlobalSortIdx_1d, grid, block, 0, 0,
			M,bin_size_x,numbins,d_binstartpts,d_sortidx,d_kx,d_idxnupts,pirange,nf1);
#ifdef SPREADTIME
		hipEventRecord(stop);
		hipEventSynchronize(stop);
		hipEventElapsedTime(&milliseconds, start, stop);
		printf("[time  ] \tKernel CalcInvertofGlobalSortIdx_1d \t%.3g ms\n",
			milliseconds);
#endif
	}else{
		int *d_idxnupts = d_plan->idxnupts;

		hipEventRecord(start);
		dim3 block(1024);
		dim3 grid((M+block.x-1)/block.x);
		hipLaunchKernelGGL(TrivialGlobalSortIdx_1d, grid, block, 0, 0, M,d_idxnupts);
#ifdef SPREADTIME
		float milliseconds = 0;
		hipEventRecord(stop);
		hipEventSynchronize(stop);
		hipEventElapsedTime(&milliseconds, start, stop);
		printf("[time  ] \tKernel TrivialGlobalSortIDx_1d \t\t%.3g ms\n",
			milliseconds);
#endif
	}
	return 0;
}

int HIPSPREAD1D_NUPTSDRIVEN(int nf1, int M, ROCFINUFFT_PLAN d_plan, int blksize)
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
	HIPCPX* d_c = d_plan->c;
	HIPCPX* d_fw = d_plan->fw;

	threadsPerBlock.x = 16;
	threadsPerBlock.y = 1;
	blocks.x = (M + threadsPerBlock.x - 1)/threadsPerBlock.x;
	blocks.y = 1;
	hipEventRecord(start);
	if(d_plan->opts.gpu_kerevalmeth){
		for(int t=0; t<blksize; t++){
			hipLaunchKernelGGL(Spread_1d_NUptsdriven_Horner, blocks, threadsPerBlock, 0, 0,
				d_kx, d_c+t*M, d_fw+t*nf1, M, ns, nf1, sigma, d_idxnupts, pirange);
		}
	}else{
		for(int t=0; t<blksize; t++){
			hipLaunchKernelGGL(Spread_1d_NUptsdriven, blocks, threadsPerBlock, 0, 0,
				d_kx, d_c+t*M, d_fw+t*nf1, M, ns, nf1, es_c, es_beta, d_idxnupts, pirange);
		}
	}

#ifdef SPREADTIME
	float milliseconds = 0;
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] \tKernel Spread_1d_NUptsdriven (%d)\t%.3g ms\n",
		milliseconds, d_plan->opts.gpu_kerevalmeth);
#endif
	return 0;
}

// Additional functions would continue here...