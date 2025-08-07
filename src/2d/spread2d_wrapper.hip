#include <hip/hip_runtime.h>
#include <iostream>
#include <iomanip>
#include <assert.h>

#include <rocprim/rocprim.hpp>

#include "../hipspreadinterp.h"
#include "../memtransfer.h"

using namespace std;

int ROCFINUFFT_SPREAD2D(int nf1, int nf2, HIPCPX* d_fw, int M,
	FLT *d_kx, FLT *d_ky, HIPCPX *d_c, ROCFINUFFT_PLAN d_plan)
/*
	This c function is written for only doing 2D spreading. See
	test/spread2d_test.cu for usage.

	Adapted from cuFINUFFT by Melody Shih 07/25/19
	not allocate,transfer and free memories on gpu. Shih 09/24/20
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

	if(d_plan->opts.gpu_method == 3){
		ier = HIPSPREAD2D_PAUL_PROP(nf1,nf2,M,d_plan);
		if(ier != 0 ){
			printf("error: hipspread2d_paul_prop, method(%d)\n",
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
	ier = HIPSPREAD2D(d_plan,1);
#ifdef TIME
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] Spread (%d)\t\t %5.3f ms\n", d_plan->opts.gpu_method,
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

int HIPSPREAD2D(ROCFINUFFT_PLAN d_plan, int blksize)
/*
	A wrapper for different spreading methods.

	Methods available:
	(1) Non-uniform points driven
	(2) Subproblem
	(3) Paul's method

	Adapted from cuFINUFFT by Melody Shih 07/25/19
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
				ier = HIPSPREAD2D_NUPTSDRIVEN(nf1, nf2, M, d_plan, blksize);
				if(ier != 0 ){
					cout<<"error: hipspread2d_nuptsdriven"<<endl;
					return 1;
				}
			}
			break;
		case 2:
			{
				hipEventRecord(start);
				ier = HIPSPREAD2D_SUBPROB(nf1, nf2, M, d_plan, blksize);
				if(ier != 0 ){
					cout<<"error: hipspread2d_subprob"<<endl;
					return 1;
				}
			}
			break;
		case 3:
			{
				hipEventRecord(start);
				ier = HIPSPREAD2D_PAUL(nf1, nf2, M, d_plan, blksize);
				if(ier != 0 ){
					cout<<"error: hipspread2d_paul"<<endl;
					return 1;
				}
			}
			break;
		default:
			cout<<"error: incorrect method, should be 1,2,3"<<endl;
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

int HIPSPREAD2D_NUPTSDRIVEN_PROP(int nf1, int nf2, int M, ROCFINUFFT_PLAN d_plan)
{
	hipEvent_t start, stop;
	hipEventCreate(&start);
	hipEventCreate(&stop);

	if(d_plan->opts.gpu_sort){
		int bin_size_x=d_plan->opts.gpu_binsizex;
		int bin_size_y=d_plan->opts.gpu_binsizey;
		if(bin_size_x < 0 || bin_size_y < 0){
			cout<<"error: invalid binsize (binsizex, binsizey) = ("<<bin_size_x<<","<<bin_size_y<<")"<<endl;
			return 1; 
		}

		int numbinx = ceil((FLT) nf1/bin_size_x);
		int numbiny = ceil((FLT) nf2/bin_size_y);
		int numbins = numbinx*numbiny;
#ifdef DEBUG
		cout<<"[debug ] Dividing the uniform grids to bin size["
			<<d_plan->opts.gpu_binsizex<<"x"<<d_plan->opts.gpu_binsizey<<"]"<<endl;
		cout<<"[debug ] numbinx = ["<<numbinx<<"] numbiny = ["<<numbiny<<"]"<<endl;
#endif

		FLT*   d_kx = d_plan->kx;
		FLT*   d_ky = d_plan->ky;
		int *d_binsize = d_plan->binsize;
		int *d_binstartpts = d_plan->binstartpts;
		int *d_sortidx = d_plan->sortidx;
		int *d_idxnupts = d_plan->idxnupts;

		int pirange = d_plan->spopts.pirange;

		hipEventRecord(start);
		hipMemset(d_binsize,0,numbins*sizeof(int));
		
		dim3 block(1024);
		dim3 grid((M+block.x-1)/block.x);
		hipLaunchKernelGGL(CalcBinSize_noghost_2d, grid, block, 0, 0,
			M,nf1,nf2,bin_size_x,bin_size_y,numbinx,numbiny,d_binsize,d_kx,d_ky,d_sortidx,pirange);

#ifdef SPREADTIME
		float milliseconds = 0;
		hipEventRecord(stop);
		hipEventSynchronize(stop);
		hipEventElapsedTime(&milliseconds, start, stop);
		printf("[time  ] \tKernel CalcBinSize_noghost_2d \t\t%.3g ms\n",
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
		printf("[time  ] \tKernel BinStartPts_2d \t\t\t%.3g ms\n", milliseconds);
#endif

		hipEventRecord(start);
		hipLaunchKernelGGL(CalcInvertofGlobalSortIdx_2d, grid, block, 0, 0,
			M,bin_size_x,bin_size_y,numbinx,numbiny,d_binstartpts,d_sortidx,d_kx,d_ky,d_idxnupts,pirange,nf1,nf2);
#ifdef SPREADTIME
		hipEventRecord(stop);
		hipEventSynchronize(stop);
		hipEventElapsedTime(&milliseconds, start, stop);
		printf("[time  ] \tKernel CalcInvertofGlobalSortIdx_2d \t%.3g ms\n",
			milliseconds);
#endif
	}else{
		int *d_idxnupts = d_plan->idxnupts;

		hipEventRecord(start);
		dim3 block(1024);
		dim3 grid((M+block.x-1)/block.x);
		hipLaunchKernelGGL(TrivialGlobalSortIdx_2d, grid, block, 0, 0, M,d_idxnupts);
#ifdef SPREADTIME
		float milliseconds = 0;
		hipEventRecord(stop);
		hipEventSynchronize(stop);
		hipEventElapsedTime(&milliseconds, start, stop);
		printf("[time  ] \tKernel TrivialGlobalSortIDx_2d \t\t%.3g ms\n",
			milliseconds);
#endif
	}
	return 0;
}

int HIPSPREAD2D_NUPTSDRIVEN(int nf1, int nf2, int M, ROCFINUFFT_PLAN d_plan, int blksize)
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
			hipLaunchKernelGGL(Spread_2d_NUptsdriven_Horner, blocks, threadsPerBlock, 0, 0,
				d_kx, d_ky, d_c+t*M, d_fw+t*nf1*nf2, M, ns, nf1, nf2, sigma, d_idxnupts, pirange);
		}
	}else{
		for(int t=0; t<blksize; t++){
			hipLaunchKernelGGL(Spread_2d_NUptsdriven, blocks, threadsPerBlock, 0, 0,
				d_kx, d_ky, d_c+t*M, d_fw+t*nf1*nf2, M, ns, nf1, nf2, es_c, es_beta, d_idxnupts, pirange);
		}
	}

#ifdef SPREADTIME
	float milliseconds = 0;
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] \tKernel Spread_2d_NUptsdriven (%d)\t%.3g ms\n",
		d_plan->opts.gpu_kerevalmeth, milliseconds);
#endif
	return 0;
}

int HIPSPREAD2D_SUBPROB_PROP(int nf1, int nf2, int M, ROCFINUFFT_PLAN d_plan)
/*
	This function determines the properties for spreading that are independent
	of the strength of the nodes, only relates to the locations of the nodes,
	which only needs to be done once.
*/
{
	hipEvent_t start, stop;
	hipEventCreate(&start);
	hipEventCreate(&stop);

	int maxsubprobsize=d_plan->opts.gpu_maxsubprobsize;
	int bin_size_x=d_plan->opts.gpu_binsizex;
	int bin_size_y=d_plan->opts.gpu_binsizey;
	if(bin_size_x < 0 || bin_size_y < 0){
		cout<<"error: invalid binsize (binsizex, binsizey) = (";
		cout<<bin_size_x<<","<<bin_size_y<<")"<<endl;
		return 1; 
	}
	int numbinx = ceil((FLT) nf1/bin_size_x);
	int numbiny = ceil((FLT) nf2/bin_size_y);
	int numbins = numbinx*numbiny;
#ifdef DEBUG
	cout<<"[debug  ] Dividing the uniform grids to bin size["
		<<d_plan->opts.gpu_binsizex<<"x"<<d_plan->opts.gpu_binsizey<<"]"<<endl;
	cout<<"[debug  ] numbinx = ["<<numbinx<<"] numbiny = ["<<numbiny<<"]"<<endl;
#endif

	FLT*   d_kx = d_plan->kx;
	FLT*   d_ky = d_plan->ky;

	int *d_binsize = d_plan->binsize;
	int *d_binstartpts = d_plan->binstartpts;
	int *d_sortidx = d_plan->sortidx;
	int *d_numsubprob = d_plan->numsubprob;
	int *d_subprobstartpts = d_plan->subprobstartpts;
	int *d_idxnupts = d_plan->idxnupts;

	int *d_subprob_to_bin = NULL;

	int pirange=d_plan->spopts.pirange;

	hipEventRecord(start);
	hipMemset(d_binsize,0,numbins*sizeof(int));
	
	dim3 block(1024);
	dim3 grid((M+block.x-1)/block.x);
	hipLaunchKernelGGL(CalcBinSize_noghost_2d, grid, block, 0, 0,
		M,nf1,nf2,bin_size_x,bin_size_y,numbinx,numbiny,d_binsize,d_kx,d_ky,d_sortidx,pirange);

#ifdef SPREADTIME
	float milliseconds = 0;
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] \tKernel CalcBinSize_noghost_2d \t\t%.3g ms\n",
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
	printf("[time  ] \tKernel BinStartPts_2d \t\t\t%.3g ms\n", milliseconds);
#endif

	hipEventRecord(start);
	hipLaunchKernelGGL(CalcInvertofGlobalSortIdx_2d, grid, block, 0, 0,
		M,bin_size_x,bin_size_y,numbinx,numbiny,d_binstartpts,d_sortidx,d_kx,d_ky,d_idxnupts,pirange,nf1,nf2);

	hipEventRecord(start);
	hipLaunchKernelGGL(CalcSubProb_2d, grid, block, 0, 0,
		d_binsize,d_numsubprob,maxsubprobsize,numbins);
#ifdef SPREADTIME
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] \tKernel CalcSubProb_2d\t\t%.3g ms\n", milliseconds);
#endif

	// Use rocPRIM for inclusive scan
	temp_storage = nullptr;
	temp_storage_bytes = 0;
	rocprim::inclusive_scan(temp_storage, temp_storage_bytes, 
		d_numsubprob, d_subprobstartpts+1, numbins, rocprim::plus<int>());
	hipMalloc(&temp_storage, temp_storage_bytes);
	rocprim::inclusive_scan(temp_storage, temp_storage_bytes, 
		d_numsubprob, d_subprobstartpts+1, numbins, rocprim::plus<int>());
	hipFree(temp_storage);
	hipMemset(d_subprobstartpts,0,sizeof(int));

#ifdef SPREADTIME
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] \tKernel Scan Subprob array\t\t%.3g ms\n", milliseconds);
#endif

	hipEventRecord(start);
	int totalnumsubprob;
	hipMemcpy(&totalnumsubprob,&d_subprobstartpts[numbins],sizeof(int),hipMemcpyDeviceToHost);
	hipMalloc(&d_subprob_to_bin,totalnumsubprob*sizeof(int));
	
	dim3 gridsubprob((numbins+block.x-1)/block.x);
	hipLaunchKernelGGL(MapBintoSubProb_2d, gridsubprob, block, 0, 0,
		d_subprob_to_bin,d_subprobstartpts,d_numsubprob,numbins);
	assert(d_subprob_to_bin != NULL);
	if (d_plan->subprob_to_bin != NULL) hipFree(d_plan->subprob_to_bin);
	d_plan->subprob_to_bin = d_subprob_to_bin;
	assert(d_plan->subprob_to_bin != NULL);
	d_plan->totalnumsubprob = totalnumsubprob;

#ifdef SPREADTIME
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] \tKernel Subproblem to Bin map\t\t%.3g ms\n", milliseconds);
#endif
	return 0;
}

int HIPSPREAD2D_SUBPROB(int nf1, int nf2, int M, ROCFINUFFT_PLAN d_plan, int blksize)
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

	if(d_plan->opts.gpu_kerevalmeth){
		for(int t=0; t<blksize; t++){
			hipLaunchKernelGGL(Spread_2d_Subprob_Horner, 
				dim3(totalnumsubprob), dim3(256), sharedplanorysize, 0,
				d_kx, d_ky, d_c+t*M, d_fw+t*nf1*nf2, M,
				ns, nf1, nf2, sigma, d_binstartpts, d_binsize, bin_size_x, bin_size_y,
				d_subprob_to_bin, d_subprobstartpts, d_numsubprob, maxsubprobsize,
				numbinx, numbiny, d_idxnupts, pirange);
		}
	}else{
		for(int t=0; t<blksize; t++){
			hipLaunchKernelGGL(Spread_2d_Subprob,
				dim3(totalnumsubprob), dim3(256), sharedplanorysize, 0,
				d_kx, d_ky, d_c+t*M, d_fw+t*nf1*nf2, M, ns, nf1, nf2, es_c, es_beta, sigma, 
				d_binstartpts, d_binsize, bin_size_x, bin_size_y, d_subprob_to_bin, 
				d_subprobstartpts, d_numsubprob, maxsubprobsize, numbinx, numbiny,
				d_idxnupts, pirange);
		}
	}
#ifdef SPREADTIME
	float milliseconds = 0;
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] \tKernel Spread_2d_Subprob (%d)\t\t%.3g ms\n",
		d_plan->opts.gpu_kerevalmeth, milliseconds);
#endif
	return 0;
}

// Note: HIPSPREAD2D_PAUL functions would need to be implemented for method 3
// This would require porting the Paul's method kernels as well