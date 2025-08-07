#include <iostream>
#include <iomanip>
#include <math.h>
#include <hip/hip_runtime.h>
#include <complex>
#include <rocfft.h>

#include <rocfinufft_eitherprec.h>
#include "../hipspreadinterp.h"
#include "../hipdeconvolve.h"
#include "../memtransfer.h"

using namespace std;

int ROCFINUFFT2D1_EXEC(HIPCPX* d_c, HIPCPX* d_fk, ROCFINUFFT_PLAN d_plan)
/*  
	2D Type-1 NUFFT

	This function is called in "exec" stage (See ../rocfinufft.hip).
	It includes (copied from doc in finufft library)
		Step 1: spread data to oversampled regular mesh using kernel
		Step 2: compute FFT on uniform mesh
		Step 3: deconvolve by division of each Fourier mode independently by the
		        Fourier series coefficient of the kernel.

	Adapted from cuFINUFFT by Melody Shih 07/25/19		
*/
{
	assert(d_plan->spopts.spread_direction == 1);
	hipEvent_t start, stop;
	hipEventCreate(&start);
	hipEventCreate(&stop);

	hipEventRecord(start);
	int blksize;
	int ier;
	HIPCPX* d_fkstart;
	HIPCPX* d_cstart;
	for(int i=0; i*d_plan->maxbatchsize < d_plan->ntransf; i++){
		blksize = min(d_plan->ntransf - i*d_plan->maxbatchsize, 
			d_plan->maxbatchsize);
		d_cstart   = d_c + i*d_plan->maxbatchsize*d_plan->M;
		d_fkstart  = d_fk + i*d_plan->maxbatchsize*d_plan->ms*d_plan->mt;
		d_plan->c  = d_cstart;
		d_plan->fk = d_fkstart;

		checkHipErrors(hipMemset(d_plan->fw,0,d_plan->maxbatchsize*
					d_plan->nf1*d_plan->nf2*sizeof(HIPCPX)));// this is needed
#ifdef TIME
		float milliseconds = 0;
		hipEventRecord(stop);
		hipEventSynchronize(stop);
		hipEventElapsedTime(&milliseconds, start, stop);
		printf("[time  ] \tInitialize fw to 0\t %.3g s\n", 
			milliseconds/1000);
#endif
		// Step 1: Spread
		hipEventRecord(start);
		ier = HIPSPREAD2D(d_plan,blksize);
		if(ier != 0 ){
			printf("error: hipspread2d, method(%d)\n", d_plan->opts.gpu_method);
			return ier;
		}
#ifdef TIME
		hipEventRecord(stop);
		hipEventSynchronize(stop);
		hipEventElapsedTime(&milliseconds, start, stop);
		printf("[time  ] \tSpread (%d)\t\t %.3g s\n", milliseconds/1000, 
			d_plan->opts.gpu_method);
#endif
		// Step 2: FFT
		hipEventRecord(start);
		ROCFFT_EX(d_plan->fftplan, d_plan->fw, d_plan->fw, d_plan->iflag);
#ifdef TIME
		hipEventRecord(stop);
		hipEventSynchronize(stop);
		hipEventElapsedTime(&milliseconds, start, stop);
		printf("[time  ] \tROCFFT Exec\t\t %.3g s\n", milliseconds/1000);
#endif

		// Step 3: deconvolve and shuffle
		hipEventRecord(start);
		HIPDECONVOLVE2D(d_plan,blksize);
#ifdef TIME
		hipEventRecord(stop);
		hipEventSynchronize(stop);
		hipEventElapsedTime(&milliseconds, start, stop);
		printf("[time  ] \tDeconvolve\t\t %.3g s\n", milliseconds/1000);
#endif
	}
	return ier;
}

int ROCFINUFFT2D2_EXEC(HIPCPX* d_c, HIPCPX* d_fk, ROCFINUFFT_PLAN d_plan)
/*  
	2D Type-2 NUFFT

	This function is called in "exec" stage (See ../rocfinufft.hip).
	It includes (copied from doc in finufft library)
		Step 1: deconvolve (amplify) each Fourier mode, dividing by kernel 
		        Fourier coeff
		Step 2: compute FFT on uniform mesh
		Step 3: interpolate data to regular mesh

	Adapted from cuFINUFFT by Melody Shih 07/25/19
*/
{
	assert(d_plan->spopts.spread_direction == 2);

	hipEvent_t start, stop;
	hipEventCreate(&start);
	hipEventCreate(&stop);

	hipEventRecord(start);
	int blksize;
	int ier;
	HIPCPX* d_fkstart;
	HIPCPX* d_cstart;
	for(int i=0; i*d_plan->maxbatchsize < d_plan->ntransf; i++){
		blksize = min(d_plan->ntransf - i*d_plan->maxbatchsize, 
			d_plan->maxbatchsize);
		d_cstart  = d_c  + i*d_plan->maxbatchsize*d_plan->M;
		d_fkstart = d_fk + i*d_plan->maxbatchsize*d_plan->ms*d_plan->mt;

		d_plan->c = d_cstart;
		d_plan->fk = d_fkstart;

		// Step 1: amplify Fourier coeffs fk and copy into upsampled array fw
		hipEventRecord(start);
		HIPDECONVOLVE2D(d_plan,blksize);
#ifdef TIME
		float milliseconds = 0;
		hipEventRecord(stop);
		hipEventSynchronize(stop);
		hipEventElapsedTime(&milliseconds, start, stop);
		printf("[time  ] \tAmplify & Copy fktofw\t %.3g s\n", milliseconds/1000);
#endif
		// Step 2: FFT
		hipDeviceSynchronize();
		hipEventRecord(start);
		ROCFFT_EX(d_plan->fftplan, d_plan->fw, d_plan->fw, d_plan->iflag);
#ifdef TIME
		hipEventRecord(stop);
		hipEventSynchronize(stop);
		hipEventElapsedTime(&milliseconds, start, stop);
		printf("[time  ] \tROCFFT Exec\t\t %.3g s\n", milliseconds/1000);
#endif

		// Step 3: deconvolve and shuffle
		hipEventRecord(start);
		ier = HIPINTERP2D(d_plan, blksize);
		if(ier != 0 ){
			printf("error: hipinterp2d, method(%d)\n", d_plan->opts.gpu_method);
			return ier;
		}
#ifdef TIME
		hipEventRecord(stop);
		hipEventSynchronize(stop);
		hipEventElapsedTime(&milliseconds, start, stop);
		printf("[time  ] \tUnspread (%d)\t\t %.3g s\n", milliseconds/1000,
			d_plan->opts.gpu_method);
#endif
	}
	return ier;
}