#include <iostream>
#include <iomanip>
#include <math.h>
#include <hip/hip_runtime.h>
#include <complex>
#include <rocfft/rocfft.h>

#include <rocfinufft_eitherprec.h>
#include "hipspreadinterp.h"
#include "hipdeconvolve.h"
#include "memtransfer.h"
#include "common.h"

using namespace std;

void SETUP_BINSIZE(int type, int dim, rocfinufft_opts *opts)
{
	switch(dim)
	{
		case 1:
		{
			opts->gpu_binsizex = (opts->gpu_binsizex < 0) ? 1024:
				opts->gpu_binsizex;
			opts->gpu_binsizey = 1;
			opts->gpu_binsizez = 1;
		}
		break;
		case 2:
		{
			opts->gpu_binsizex = (opts->gpu_binsizex < 0) ? 32:
				opts->gpu_binsizex;
			opts->gpu_binsizey = (opts->gpu_binsizey < 0) ? 32:
				opts->gpu_binsizey;
			opts->gpu_binsizez = 1;
		}
		break;
		case 3:
		{
			switch(opts->gpu_method)
			{
				case 1:
				case 2:
				{
					opts->gpu_binsizex = (opts->gpu_binsizex < 0) ? 16:
						opts->gpu_binsizex;
					opts->gpu_binsizey = (opts->gpu_binsizey < 0) ? 16:
						opts->gpu_binsizey;
					opts->gpu_binsizez = (opts->gpu_binsizez < 0) ? 2:
						opts->gpu_binsizez;
				}
				break;
				case 4:
				{
					opts->gpu_obinsizex = (opts->gpu_obinsizex < 0) ? 8:
						opts->gpu_obinsizex;
					opts->gpu_obinsizey = (opts->gpu_obinsizey < 0) ? 8:
						opts->gpu_obinsizey;
					opts->gpu_obinsizez = (opts->gpu_obinsizez < 0) ? 8:
						opts->gpu_obinsizez;
					opts->gpu_binsizex = (opts->gpu_binsizex < 0) ? 4:
						opts->gpu_binsizex;
					opts->gpu_binsizey = (opts->gpu_binsizey < 0) ? 4:
						opts->gpu_binsizey;
					opts->gpu_binsizez = (opts->gpu_binsizez < 0) ? 4:
						opts->gpu_binsizez;
				}
				break;
			}
		}
		break;
	}
}

#ifdef __cplusplus
extern "C" {
#endif
int ROCFINUFFT_MAKEPLAN(int type, int dim, int *nmodes, int iflag,
		       int ntransf, FLT tol, int maxbatchsize,
		       ROCFINUFFT_PLAN *d_plan_ptr, rocfinufft_opts *opts)
/*
	"plan" stage for ROCm/HIP port (in single or double precision).

This performs:
		(0) creating a new plan struct (d_plan), a pointer to which is passed
		    back by writing that pointer into *d_plan_ptr.
		(1) set up the spread option, d_plan.spopts.
		(2) calculate the correction factor on cpu, copy the value from cpu to
		    gpu
		(3) allocate gpu arrays with size determined by number of fourier modes
		    and method related options that had been set in d_plan.opts
		(4) call rocfft_plan_create and save the rocfft plan inside rocfinufft plan
        Variables and arrays inside the plan struct are set and allocated.

	Adapted from cuFINUFFT by Melody Shih 07/25/19.
*/
{
	ROCFINUFFT_PLAN d_plan = new ROCFINUFFT_PLAN_S;
	
	// Initialize ROCm events for timing
#ifdef TIME
	hipEvent_t start, stop;
	hipEventCreate(&start);
	hipEventCreate(&stop);
	hipEventRecord(start);
#endif

	// Set default options if none provided
	rocfinufft_opts default_opts;
	if(!opts){
		ROCFINUFFT_DEFAULT_OPTS(type, dim, &default_opts);
		opts = &default_opts;
	}

	d_plan->opts = *opts;
	d_plan->type = type;
	d_plan->dim = dim;
	d_plan->iflag = iflag;
	d_plan->ntransf = ntransf;
	d_plan->maxbatchsize = maxbatchsize;

	// Set Fourier mode sizes
	switch(dim)
	{
		case 1:
			d_plan->ms = nmodes[0];
			d_plan->nf1 = (int) d_plan->opts.upsampfac * nmodes[0];
			if(d_plan->nf1 < 2*d_plan->ms) d_plan->nf1 = 2*d_plan->ms;
			d_plan->nf2 = 1;
			d_plan->nf3 = 1;
			break;
		case 2:
			d_plan->ms = nmodes[0];
			d_plan->mt = nmodes[1];
			d_plan->nf1 = (int) d_plan->opts.upsampfac * nmodes[0];
			d_plan->nf2 = (int) d_plan->opts.upsampfac * nmodes[1];
			if(d_plan->nf1 < 2*d_plan->ms) d_plan->nf1 = 2*d_plan->ms;
			if(d_plan->nf2 < 2*d_plan->mt) d_plan->nf2 = 2*d_plan->mt;
			d_plan->nf3 = 1;
			break;
		case 3:
			d_plan->ms = nmodes[0];
			d_plan->mt = nmodes[1];
			d_plan->mu = nmodes[2];
			d_plan->nf1 = (int) d_plan->opts.upsampfac * nmodes[0];
			d_plan->nf2 = (int) d_plan->opts.upsampfac * nmodes[1];
			d_plan->nf3 = (int) d_plan->opts.upsampfac * nmodes[2];
			if(d_plan->nf1 < 2*d_plan->ms) d_plan->nf1 = 2*d_plan->ms;
			if(d_plan->nf2 < 2*d_plan->mt) d_plan->nf2 = 2*d_plan->mt;
			if(d_plan->nf3 < 2*d_plan->mu) d_plan->nf3 = 2*d_plan->mu;
			break;
		default:
			fprintf(stderr,"[%s] Invalid dimension %d\n",__func__,dim);
			return ROCFINUFFT_ERR_DIMS_NOTVALID;
	}

	// Setup bin sizes
	SETUP_BINSIZE(type, dim, &d_plan->opts);

	// Allocate GPU memory for plan
	int ier = 0;
	switch(dim)
	{
		case 1:
			ier = ALLOCGPUMEM1D_PLAN(d_plan);
			break;
		case 2:
			ier = ALLOCGPUMEM2D_PLAN(d_plan);
			break;
		case 3:
			ier = ALLOCGPUMEM3D_PLAN(d_plan);
			break;
	}
	if(ier != ROCFINUFFT_SUCCESS)
	{
		fprintf(stderr,"[%s] GPU memory allocation for plan failed\n",__func__);
		return ier;
	}

#ifdef TIME
	float milliseconds = 0;
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] \tAllocate GPU memory plan %.3g s\n", milliseconds/1000);
#endif

	hipEventRecord(start);
	
	// Create ROCfft plan
	rocfft_plan fftplan;
	rocfft_status rocfft_status = rocfft_status_success;
	
	size_t lengths[3];
	size_t number_of_transforms = maxbatchsize;
	size_t input_strides[3];
	size_t output_strides[3];
	
	switch(d_plan->dim)
	{
		case 1:
		{
			lengths[0] = d_plan->nf1;
			input_strides[0] = 1;
			output_strides[0] = 1;
			
			rocfft_status = rocfft_plan_create(&fftplan,
				rocfft_placement_inplace,
				(iflag > 0) ? rocfft_transform_type_complex_forward : rocfft_transform_type_complex_inverse,
				ROCFFT_TYPE,
				1, // dimensions
				lengths,
				number_of_transforms,
				nullptr); // description
		}
		break;
		case 2:
		{
			lengths[0] = d_plan->nf1;
			lengths[1] = d_plan->nf2;
			input_strides[0] = 1;
			input_strides[1] = d_plan->nf1;
			output_strides[0] = 1;
			output_strides[1] = d_plan->nf1;
			
			rocfft_status = rocfft_plan_create(&fftplan,
				rocfft_placement_inplace,
				(iflag > 0) ? rocfft_transform_type_complex_forward : rocfft_transform_type_complex_inverse,
				ROCFFT_TYPE,
				2, // dimensions
				lengths,
				number_of_transforms,
				nullptr); // description
		}
		break;
		case 3:
		{
			lengths[0] = d_plan->nf1;
			lengths[1] = d_plan->nf2;
			lengths[2] = d_plan->nf3;
			input_strides[0] = 1;
			input_strides[1] = d_plan->nf1;
			input_strides[2] = d_plan->nf1 * d_plan->nf2;
			output_strides[0] = 1;
			output_strides[1] = d_plan->nf1;
			output_strides[2] = d_plan->nf1 * d_plan->nf2;
			
			rocfft_status = rocfft_plan_create(&fftplan,
				rocfft_placement_inplace,
				(iflag > 0) ? rocfft_transform_type_complex_forward : rocfft_transform_type_complex_inverse,
				ROCFFT_TYPE,
				3, // dimensions
				lengths,
				number_of_transforms,
				nullptr); // description
		}
		break;
	}
	
	if(rocfft_status != rocfft_status_success)
	{
		fprintf(stderr,"[%s] rocfft_plan_create failed\n",__func__);
		return ROCFINUFFT_ERR_GENERAL;
	}
	
	d_plan->fftplan = fftplan;

#ifdef TIME
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] \tROCFFT Plan\t\t %.3g s\n", milliseconds/1000);
#endif

	// Calculate Fourier series coefficients (kernel values)
	CNTime timer; timer.start();
	complex<double> a[3*MAX_NQUAD];
	int ns = d_plan->spopts.nspread;
	
	onedim_fseries_kernel(ns, a, &d_plan->spopts);

	FLT *fwkerhalf1 = (FLT*)malloc(sizeof(FLT)*(d_plan->nf1/2+1));
	FLT *fwkerhalf2 = (FLT*)malloc(sizeof(FLT)*(d_plan->nf2/2+1));
	FLT *fwkerhalf3 = (FLT*)malloc(sizeof(FLT)*(d_plan->nf3/2+1));

	onedim_fseries_kernel_compute(d_plan->nf1, fwkerhalf1, a, &d_plan->spopts);
	if(d_plan->dim > 1)
		onedim_fseries_kernel_compute(d_plan->nf2, fwkerhalf2, a, &d_plan->spopts);
	if(d_plan->dim > 2)
		onedim_fseries_kernel_compute(d_plan->nf3, fwkerhalf3, a, &d_plan->spopts);

	// Copy kernel values to GPU
	hipMemcpy(d_plan->fwkerhalf1, fwkerhalf1, sizeof(FLT)*(d_plan->nf1/2+1), hipMemcpyHostToDevice);
	if(d_plan->dim > 1)
		hipMemcpy(d_plan->fwkerhalf2, fwkerhalf2, sizeof(FLT)*(d_plan->nf2/2+1), hipMemcpyHostToDevice);
	if(d_plan->dim > 2)
		hipMemcpy(d_plan->fwkerhalf3, fwkerhalf3, sizeof(FLT)*(d_plan->nf3/2+1), hipMemcpyHostToDevice);

	free(fwkerhalf1);
	free(fwkerhalf2);
	free(fwkerhalf3);

	printf("[time  ] \tKernel values\t\t %.6g s\n", timer.elapsedsec());

	*d_plan_ptr = d_plan;
	return ROCFINUFFT_SUCCESS;
}

int ROCFINUFFT_DESTROY(ROCFINUFFT_PLAN d_plan)
{
	if(d_plan)
	{
		// Destroy ROCfft plan
		rocfft_plan_destroy(d_plan->fftplan);
		
		// Free GPU memory
		switch(d_plan->dim)
		{
			case 1:
				FREEGPUMEMORY1D(d_plan);
				break;
			case 2:
				FREEGPUMEMORY2D(d_plan);
				break;
			case 3:
				FREEGPUMEMORY3D(d_plan);
				break;
		}
		
		delete d_plan;
	}
	return ROCFINUFFT_SUCCESS;
}

#ifdef __cplusplus
}
#endif