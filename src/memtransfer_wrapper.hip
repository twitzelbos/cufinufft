#include <hip/hip_runtime.h>
#include <iostream>
#include <iomanip>

#include "memtransfer.h"
#include "../contrib/hip_samples/helper_hip.h"

using namespace std;

int ALLOCGPUMEM1D_PLAN(ROCFINUFFT_PLAN d_plan)
/*
	wrapper for gpu memory allocation in "plan" stage.

	Adapted from cuFINUFFT by Melody Shih 11/21/21
*/
{
	// Multi-GPU support: set the HIP Device ID:
	int orig_gpu_device_id;
	hipGetDevice(&orig_gpu_device_id);
	hipSetDevice(d_plan->opts.gpu_device_id);

	int nf1 = d_plan->nf1;
	int maxbatchsize = d_plan->maxbatchsize;

	d_plan->byte_now = 0;
	switch(d_plan->opts.gpu_method)
	{
		case 1:
			{
				if(d_plan->opts.gpu_sort){
					int numbins = ceil((FLT) nf1/d_plan->opts.gpu_binsizex);
					checkHipErrors(hipMalloc(&d_plan->binsize, numbins*sizeof(int)));
					checkHipErrors(hipMalloc(&d_plan->binstartpts, numbins*sizeof(int)));
				}
			}
			break;
		case 2:
			{
				int numbins = ceil((FLT) nf1/d_plan->opts.gpu_binsizex);
				checkHipErrors(hipMalloc(&d_plan->numsubprob, numbins*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->binsize, numbins*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->binstartpts, numbins*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->subprobstartpts, (numbins+1)*sizeof(int)));
			}
			break;
		default:
			cerr << "err: invalid method " << endl;
	}

	if(!d_plan->opts.gpu_spreadinterponly){
		checkHipErrors(hipMalloc(&d_plan->fw, maxbatchsize*nf1*sizeof(HIPCPX)));
		checkHipErrors(hipMalloc(&d_plan->fwkerhalf1, (nf1/2+1)*sizeof(FLT)));
	}

	// Multi-GPU support: reset the device ID
	hipSetDevice(orig_gpu_device_id);
	return 0;
}

int ALLOCGPUMEM1D_NUPTS(ROCFINUFFT_PLAN d_plan)
/*
	wrapper for gpu memory allocation in "setNUpts" stage.

	Adapted from cuFINUFFT by Melody Shih 11/21/21
*/
{
	// Multi-GPU support: set the HIP Device ID:
	int orig_gpu_device_id;
	hipGetDevice(&orig_gpu_device_id);
	hipSetDevice(d_plan->opts.gpu_device_id);

	int M = d_plan->M;

	if(d_plan->sortidx ) checkHipErrors(hipFree(d_plan->sortidx));
	if(d_plan->idxnupts) checkHipErrors(hipFree(d_plan->idxnupts));

	switch(d_plan->opts.gpu_method)
	{
		case 1:
			{
				if(d_plan->opts.gpu_sort)
					checkHipErrors(hipMalloc(&d_plan->sortidx, M*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->idxnupts, M*sizeof(int)));
			}
			break;
		case 2:
		case 3:
			{
				checkHipErrors(hipMalloc(&d_plan->idxnupts, M*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->sortidx, M*sizeof(int)));
			}
			break;
		default:
			cerr<<"err: invalid method" << endl;
	}

	// Multi-GPU support: reset the device ID
	hipSetDevice(orig_gpu_device_id);

	return 0;
}

void FREEGPUMEMORY1D(ROCFINUFFT_PLAN d_plan)
/*
	wrapper for freeing gpu memory.

	Adapted from cuFINUFFT by Melody Shih 11/21/21
*/
{
	// Multi-GPU support: set the HIP Device ID:
	int orig_gpu_device_id;
	hipGetDevice(&orig_gpu_device_id);
	hipSetDevice(d_plan->opts.gpu_device_id);

	if(!d_plan->opts.gpu_spreadinterponly){
		checkHipErrors(hipFree(d_plan->fw));
		checkHipErrors(hipFree(d_plan->fwkerhalf1));
	}
	switch(d_plan->opts.gpu_method)
	{
		case 1:
			{
				if(d_plan->opts.gpu_sort){
					checkHipErrors(hipFree(d_plan->idxnupts));
					checkHipErrors(hipFree(d_plan->sortidx));
					checkHipErrors(hipFree(d_plan->binsize));
					checkHipErrors(hipFree(d_plan->binstartpts));
				}else{
					checkHipErrors(hipFree(d_plan->idxnupts));
				}
			}
			break;
		case 2:
			{
				checkHipErrors(hipFree(d_plan->idxnupts));
				checkHipErrors(hipFree(d_plan->sortidx));
				checkHipErrors(hipFree(d_plan->numsubprob));
				checkHipErrors(hipFree(d_plan->binsize));
				checkHipErrors(hipFree(d_plan->binstartpts));
				checkHipErrors(hipFree(d_plan->subprobstartpts));
				checkHipErrors(hipFree(d_plan->subprob_to_bin));
			}
			break;
	}

	// Multi-GPU support: reset the device ID
	hipSetDevice(orig_gpu_device_id);
}

int ALLOCGPUMEM2D_PLAN(ROCFINUFFT_PLAN d_plan)
/*
	wrapper for gpu memory allocation in "plan" stage.

	Adapted from cuFINUFFT by Melody Shih 07/25/19
*/
{
	// Multi-GPU support: set the HIP Device ID:
	int orig_gpu_device_id;
	hipGetDevice(&orig_gpu_device_id);
	hipSetDevice(d_plan->opts.gpu_device_id);

	int nf1 = d_plan->nf1;
	int nf2 = d_plan->nf2;
	int maxbatchsize = d_plan->maxbatchsize;

	d_plan->byte_now = 0;
	switch(d_plan->opts.gpu_method)
	{
		case 1:
			{
				if(d_plan->opts.gpu_sort){
					int numbins[2];
					numbins[0] = ceil((FLT) nf1/d_plan->opts.gpu_binsizex);
					numbins[1] = ceil((FLT) nf2/d_plan->opts.gpu_binsizey);
					checkHipErrors(hipMalloc(&d_plan->binsize, numbins[0]*
						numbins[1]*sizeof(int)));
					checkHipErrors(hipMalloc(&d_plan->binstartpts, numbins[0]*
						numbins[1]*sizeof(int)));
				}
			}
			break;
		case 2:
			{
				int numbins[2];
				numbins[0] = ceil((FLT) nf1/d_plan->opts.gpu_binsizex);
				numbins[1] = ceil((FLT) nf2/d_plan->opts.gpu_binsizey);
				checkHipErrors(hipMalloc(&d_plan->numsubprob, numbins[0]*
						numbins[1]*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->binsize, numbins[0]*
						numbins[1]*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->binstartpts, numbins[0]*
						numbins[1]*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->subprobstartpts,
						(numbins[0]*numbins[1]+1)*sizeof(int)));
			}
			break;
		case 3:
			{
				int numbins[2];
				numbins[0] = ceil((FLT) nf1/d_plan->opts.gpu_binsizex);
				numbins[1] = ceil((FLT) nf2/d_plan->opts.gpu_binsizey);
				checkHipErrors(hipMalloc(&d_plan->finegridsize, nf1*nf2*
						sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->fgstartpts, nf1*nf2*
						sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->numsubprob, numbins[0]*
						numbins[1]*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->binsize, numbins[0]*
						numbins[1]*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->binstartpts, numbins[0]*
						numbins[1]*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->subprobstartpts,
						(numbins[0]*numbins[1]+1)*sizeof(int)));
			}
			break;
		default:
			cerr << "err: invalid method " << endl;
	}

	if(!d_plan->opts.gpu_spreadinterponly){
		checkHipErrors(hipMalloc(&d_plan->fw, maxbatchsize*nf1*nf2*
				sizeof(HIPCPX)));
		checkHipErrors(hipMalloc(&d_plan->fwkerhalf1, (nf1/2+1)*sizeof(FLT)));
		checkHipErrors(hipMalloc(&d_plan->fwkerhalf2, (nf2/2+1)*sizeof(FLT)));
	}

	hipStream_t* streams = (hipStream_t*) malloc(d_plan->opts.gpu_nstreams*
		sizeof(hipStream_t));
	for(int i=0; i<d_plan->opts.gpu_nstreams; i++)
		checkHipErrors(hipStreamCreate(&streams[i]));
	d_plan->streams = streams;

	// Multi-GPU support: reset the device ID
	hipSetDevice(orig_gpu_device_id);
	return 0;
}

int ALLOCGPUMEM2D_NUPTS(ROCFINUFFT_PLAN d_plan)
/*
	wrapper for gpu memory allocation in "setNUpts" stage.

	Adapted from cuFINUFFT by Melody Shih 07/25/19
*/
{
	// Multi-GPU support: set the HIP Device ID:
	int orig_gpu_device_id;
	hipGetDevice(&orig_gpu_device_id);
	hipSetDevice(d_plan->opts.gpu_device_id);

	int M = d_plan->M;

	if(d_plan->sortidx ) checkHipErrors(hipFree(d_plan->sortidx));
	if(d_plan->idxnupts) checkHipErrors(hipFree(d_plan->idxnupts));

	switch(d_plan->opts.gpu_method)
	{
		case 1:
			{
				if(d_plan->opts.gpu_sort)
					checkHipErrors(hipMalloc(&d_plan->sortidx, M*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->idxnupts, M*sizeof(int)));
			}
			break;
		case 2:
		case 3:
			{
				checkHipErrors(hipMalloc(&d_plan->idxnupts, M*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->sortidx, M*sizeof(int)));
			}
			break;
		default:
			cerr<<"err: invalid method" << endl;
	}

	// Multi-GPU support: reset the device ID
	hipSetDevice(orig_gpu_device_id);

	return 0;
}

void FREEGPUMEMORY2D(ROCFINUFFT_PLAN d_plan)
/*
	wrapper for freeing gpu memory.

	Adapted from cuFINUFFT by Melody Shih 07/25/19
*/
{
	// Multi-GPU support: set the HIP Device ID:
	int orig_gpu_device_id;
	hipGetDevice(&orig_gpu_device_id);
	hipSetDevice(d_plan->opts.gpu_device_id);

	if(!d_plan->opts.gpu_spreadinterponly){
		checkHipErrors(hipFree(d_plan->fw));
		checkHipErrors(hipFree(d_plan->fwkerhalf1));
		checkHipErrors(hipFree(d_plan->fwkerhalf2));
	}
	switch(d_plan->opts.gpu_method)
	{
		case 1:
			{
				if(d_plan->opts.gpu_sort){
					checkHipErrors(hipFree(d_plan->idxnupts));
					checkHipErrors(hipFree(d_plan->sortidx));
					checkHipErrors(hipFree(d_plan->binsize));
					checkHipErrors(hipFree(d_plan->binstartpts));
				}else{
					checkHipErrors(hipFree(d_plan->idxnupts));
				}
			}
			break;
		case 2:
			{
				checkHipErrors(hipFree(d_plan->idxnupts));
				checkHipErrors(hipFree(d_plan->sortidx));
				checkHipErrors(hipFree(d_plan->numsubprob));
				checkHipErrors(hipFree(d_plan->binsize));
				checkHipErrors(hipFree(d_plan->binstartpts));
				checkHipErrors(hipFree(d_plan->subprobstartpts));
				checkHipErrors(hipFree(d_plan->subprob_to_bin));
			}
			break;
		case 3:
			{
				checkHipErrors(hipFree(d_plan->idxnupts));
				checkHipErrors(hipFree(d_plan->sortidx));
				checkHipErrors(hipFree(d_plan->numsubprob));
				checkHipErrors(hipFree(d_plan->binsize));
				checkHipErrors(hipFree(d_plan->finegridsize));
				checkHipErrors(hipFree(d_plan->binstartpts));
				checkHipErrors(hipFree(d_plan->subprobstartpts));
				checkHipErrors(hipFree(d_plan->subprob_to_bin));
			}
			break;
	}

	for(int i=0; i<d_plan->opts.gpu_nstreams; i++)
		checkHipErrors(hipStreamDestroy(d_plan->streams[i]));

	// Multi-GPU support: reset the device ID
	hipSetDevice(orig_gpu_device_id);
}

int ALLOCGPUMEM3D_PLAN(ROCFINUFFT_PLAN d_plan)
/*
	wrapper for gpu memory allocation in "plan" stage.

	Adapted from cuFINUFFT by Melody Shih 07/25/19
*/
{
	// Multi-GPU support: set the HIP Device ID:
	int orig_gpu_device_id;
	hipGetDevice(&orig_gpu_device_id);
	hipSetDevice(d_plan->opts.gpu_device_id);

	int nf1 = d_plan->nf1;
	int nf2 = d_plan->nf2;
	int nf3 = d_plan->nf3;
	int maxbatchsize = d_plan->maxbatchsize;

	d_plan->byte_now = 0;

	switch(d_plan->opts.gpu_method)
	{
		case 1:
			{
				if(d_plan->opts.gpu_sort){
					int numbins[3];
					numbins[0] = ceil((FLT) nf1/d_plan->opts.gpu_binsizex);
					numbins[1] = ceil((FLT) nf2/d_plan->opts.gpu_binsizey);
					numbins[2] = ceil((FLT) nf3/d_plan->opts.gpu_binsizez);
					checkHipErrors(hipMalloc(&d_plan->binsize, numbins[0]*
						numbins[1]*numbins[2]*sizeof(int)));
					checkHipErrors(hipMalloc(&d_plan->binstartpts, numbins[0]*
						numbins[1]*numbins[2]*sizeof(int)));
				}
			}
			break;
		case 2:
			{
				int numbins[3];
				numbins[0] = ceil((FLT) nf1/d_plan->opts.gpu_binsizex);
				numbins[1] = ceil((FLT) nf2/d_plan->opts.gpu_binsizey);
				numbins[2] = ceil((FLT) nf3/d_plan->opts.gpu_binsizez);
				checkHipErrors(hipMalloc(&d_plan->numsubprob, numbins[0]*
					numbins[1]*numbins[2]*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->binsize, numbins[0]*
					numbins[1]*numbins[2]*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->binstartpts, numbins[0]*
					numbins[1]*numbins[2]*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->subprobstartpts,
					(numbins[0]*numbins[1]*numbins[2]+1)*sizeof(int)));
			}
			break;
		case 4:
			{
				int numobins[3], numbins[3];
				int binsperobins[3];
				numobins[0] = ceil((FLT) nf1/d_plan->opts.gpu_obinsizex);
				numobins[1] = ceil((FLT) nf2/d_plan->opts.gpu_obinsizey);
				numobins[2] = ceil((FLT) nf3/d_plan->opts.gpu_obinsizez);

				binsperobins[0] = d_plan->opts.gpu_obinsizex/
					d_plan->opts.gpu_binsizex;
				binsperobins[1] = d_plan->opts.gpu_obinsizey/
					d_plan->opts.gpu_binsizey;
				binsperobins[2] = d_plan->opts.gpu_obinsizez/
					d_plan->opts.gpu_binsizez;

				numbins[0] = numobins[0]*(binsperobins[0]+2);
				numbins[1] = numobins[1]*(binsperobins[1]+2);
				numbins[2] = numobins[2]*(binsperobins[2]+2);

				checkHipErrors(hipMalloc(&d_plan->numsubprob,
					numobins[0]*numobins[1]*numobins[2]*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->binsize,
					numbins[0]*numbins[1]*numbins[2]*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->binstartpts,
					(numbins[0]*numbins[1]*numbins[2]+1)*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->subprobstartpts, (numobins[0]
					*numobins[1]*numobins[2]+1)*sizeof(int)));
			}
			break;
		default:
			cerr << "err: invalid method" << endl;
	}

	if(!d_plan->opts.gpu_spreadinterponly){
		checkHipErrors(hipMalloc(&d_plan->fw, maxbatchsize*nf1*nf2*nf3*
			sizeof(HIPCPX)));
		checkHipErrors(hipMalloc(&d_plan->fwkerhalf1, (nf1/2+1)*sizeof(FLT)));
		checkHipErrors(hipMalloc(&d_plan->fwkerhalf2, (nf2/2+1)*sizeof(FLT)));
		checkHipErrors(hipMalloc(&d_plan->fwkerhalf3, (nf3/2+1)*sizeof(FLT)));
	}

	// Multi-GPU support: reset the device ID
	hipSetDevice(orig_gpu_device_id);

	return 0;
}

int ALLOCGPUMEM3D_NUPTS(ROCFINUFFT_PLAN d_plan)
/*
	wrapper for gpu memory allocation in "setNUpts" stage.

	Adapted from cuFINUFFT by Melody Shih 07/25/19
*/
{
	// Multi-GPU support: set the HIP Device ID:
	int orig_gpu_device_id;
	hipGetDevice(&orig_gpu_device_id);
	hipSetDevice(d_plan->opts.gpu_device_id);

	int M = d_plan->M;

	d_plan->byte_now = 0;

	if(d_plan->sortidx ) checkHipErrors(hipFree(d_plan->sortidx));
	if(d_plan->idxnupts) checkHipErrors(hipFree(d_plan->idxnupts));

	switch(d_plan->opts.gpu_method)
	{
		case 1:
			{
				if(d_plan->opts.gpu_sort)
					checkHipErrors(hipMalloc(&d_plan->sortidx, M*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->idxnupts, M*sizeof(int)));
			}
			break;
		case 2:
			{
				checkHipErrors(hipMalloc(&d_plan->idxnupts, M*sizeof(int)));
				checkHipErrors(hipMalloc(&d_plan->sortidx, M*sizeof(int)));
			}
			break;
		case 4:
			{
				checkHipErrors(hipMalloc(&d_plan->sortidx, M*sizeof(int)));
			}
			break;
		default:
			cerr << "err: invalid method" << endl;
	}

	// Multi-GPU support: reset the device ID
	hipSetDevice(orig_gpu_device_id);

	return 0;
}

void FREEGPUMEMORY3D(ROCFINUFFT_PLAN d_plan)
/*
	wrapper for freeing gpu memory.

	Adapted from cuFINUFFT by Melody Shih 07/25/19
*/
{
	// Multi-GPU support: set the HIP Device ID:
	int orig_gpu_device_id;
	hipGetDevice(&orig_gpu_device_id);
	hipSetDevice(d_plan->opts.gpu_device_id);

	if(!d_plan->opts.gpu_spreadinterponly){
		checkHipErrors(hipFree(d_plan->fw));
		checkHipErrors(hipFree(d_plan->fwkerhalf1));
		checkHipErrors(hipFree(d_plan->fwkerhalf2));
		checkHipErrors(hipFree(d_plan->fwkerhalf3));
	}

	switch(d_plan->opts.gpu_method)
	{
		case 1:
			{
				if(d_plan->opts.gpu_sort){
					checkHipErrors(hipFree(d_plan->idxnupts));
					checkHipErrors(hipFree(d_plan->sortidx));
					checkHipErrors(hipFree(d_plan->binsize));
					checkHipErrors(hipFree(d_plan->binstartpts));
				}else{
					checkHipErrors(hipFree(d_plan->idxnupts));
				}
			}
			break;
		case 2:
			{
				checkHipErrors(hipFree(d_plan->idxnupts));
				checkHipErrors(hipFree(d_plan->sortidx));
				checkHipErrors(hipFree(d_plan->numsubprob));
				checkHipErrors(hipFree(d_plan->binsize));
				checkHipErrors(hipFree(d_plan->binstartpts));
				checkHipErrors(hipFree(d_plan->subprobstartpts));
				checkHipErrors(hipFree(d_plan->subprob_to_bin));
			}
			break;
		case 4:
			{
				checkHipErrors(hipFree(d_plan->idxnupts));
				checkHipErrors(hipFree(d_plan->sortidx));
				checkHipErrors(hipFree(d_plan->numsubprob));
				checkHipErrors(hipFree(d_plan->binsize));
				checkHipErrors(hipFree(d_plan->binstartpts));
				checkHipErrors(hipFree(d_plan->subprobstartpts));
				checkHipErrors(hipFree(d_plan->subprob_to_bin));
			}
			break;
	}

	for(int i=0; i<d_plan->opts.gpu_nstreams; i++)
		checkHipErrors(hipStreamDestroy(d_plan->streams[i]));

	// Multi-GPU support: reset the device ID
	hipSetDevice(orig_gpu_device_id);
}