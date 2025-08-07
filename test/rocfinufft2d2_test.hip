#include <iostream>
#include <iomanip>
#include <math.h>
#include <hip/hip_runtime.h>
#include <complex>

#include <rocfinufft_eitherprec.h>

#include <profile.h>
#include "../contrib/utils.h"

using namespace std;

int main(int argc, char* argv[])
{
	int N1, N2, M;
	if (argc<4) {
		fprintf(stderr,
			"Usage: rocfinufft2d2_test method N1 N2 [M [tol]]\n"
			"Arguments:\n"
			"  method: One of\n"
			"    1: nupts driven, or\n"
			"    2: sub-problem.\n"
			"  N1, N2: The size of the 2D array.\n"
			"  M: The number of non-uniform points (default N1 * N2).\n"
			"  tol: NUFFT tolerance (default 1e-6).\n");
		return 1;
	}
	double w;
	int method;
	sscanf(argv[1],"%d",&method);
	sscanf(argv[2],"%lf",&w); N1 = (int)w;  // so can read 1e6 right!
	sscanf(argv[3],"%lf",&w); N2 = (int)w;  // so can read 1e6 right!
	M = N1*N2;// let density always be 1
	if(argc>4){
		sscanf(argv[4],"%lf",&w); M  = (int)w;  // so can read 1e6 right!
	}

	FLT tol=1e-6;
	if(argc>5){
		sscanf(argv[5],"%lf",&w); tol  = (FLT)w;  // so can read 1e6 right!
	}
	int iflag=1;


	cout<<scientific<<setprecision(3);
	int ier;


	FLT *x, *y;
	CPX *c, *fk;
	hipHostMalloc(&x, M*sizeof(FLT));
	hipHostMalloc(&y, M*sizeof(FLT));
	hipHostMalloc(&c, M*sizeof(CPX));
	hipHostMalloc(&fk,N1*N2*sizeof(CPX));

	FLT *d_x, *d_y;
	HIPCPX *d_c, *d_fk;
	checkHipErrors(hipMalloc(&d_x,M*sizeof(FLT)));
	checkHipErrors(hipMalloc(&d_y,M*sizeof(FLT)));
	checkHipErrors(hipMalloc(&d_c,M*sizeof(HIPCPX)));
	checkHipErrors(hipMalloc(&d_fk,N1*N2*sizeof(HIPCPX)));
	// Making data
	for (int i = 0; i < M; i++) {
		x[i] = M_PI*randm11();// x in [-pi,pi)
		y[i] = M_PI*randm11();
	}
	for(int i=0; i<N1*N2; i++){
		fk[i].real(randm11());
		fk[i].imag(randm11());
	}
	checkHipErrors(hipMemcpy(d_x,x,M*sizeof(FLT),hipMemcpyHostToDevice));
	checkHipErrors(hipMemcpy(d_y,y,M*sizeof(FLT),hipMemcpyHostToDevice));
	checkHipErrors(hipMemcpy(d_fk, fk, N1*N2*sizeof(CPX),
		hipMemcpyHostToDevice));

	hipEvent_t start, stop;
	float milliseconds = 0;
        float totaltime = 0;
	hipEventCreate(&start);
	hipEventCreate(&stop);

	// warm up rocFFT (is slow, takes around 0.2 sec... )
	hipEventRecord(start);
	{
		int nf1=1;
		rocfft_plan fftplan;
		rocfft_plan_create(&fftplan, rocfft_placement_inplace, ROCFFT_TRANSFORM_TYPE, rocfft_precision_single, 1, &nf1, 1, NULL);
	}
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	printf("[time  ] dummy warmup call to rocFFT\t %.3g s\n", milliseconds/1000);

        // now to the test...
	ROCFINUFFT_PLAN dplan;
	int dim = 2;
	int type = 2;

	// Here we setup our own opts, for gpu_method.
	rocfinufft_opts opts;
	ier=ROCFINUFFT_DEFAULT_OPTS(type, dim, &opts);
	if(ier!=0){
	  printf("err %d: ROCFINUFFT_DEFAULT_OPTS\n", ier);
	  return ier;
	}
	opts.gpu_method=method;

	int nmodes[3];
	int ntransf = 1;
	int maxbatchsize = 1;
	nmodes[0] = N1;
	nmodes[1] = N2;
	nmodes[2] = 1;
	hipEventRecord(start);
	{
		ier=ROCFINUFFT_MAKEPLAN(type, dim, nmodes, iflag, ntransf, tol,
				       maxbatchsize, &dplan, &opts);
		if (ier!=0){
			printf("err: rocfinufft_makeplan\n");
			return ier;
		}
	}
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	totaltime += milliseconds;
	printf("[time  ] rocfinufft plan:\t\t %.3g s\n", milliseconds/1000);

	hipEventRecord(start);
	{
		ier=ROCFINUFFT_SETPTS(M, d_x, d_y, NULL, 0, NULL, NULL, NULL, dplan); 
		if (ier!=0){
			printf("err: rocfinufft_setpts\n");
			return ier;
		}
	}
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	totaltime += milliseconds;
	printf("[time  ] rocfinufft setNUpts:\t\t %.3g s\n", milliseconds/1000);

	hipEventRecord(start);
	{
		ier=ROCFINUFFT_EXECUTE(d_c, d_fk, dplan);
		if (ier!=0){
			printf("err: rocfinufft2d2_exec\n");
			return ier;
		}
	}
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	totaltime += milliseconds;
	float exec_ms = milliseconds;
	printf("[time  ] rocfinufft exec:\t\t %.3g s\n", milliseconds/1000);

	hipEventRecord(start);
	{
		PROFILE_CUDA_GROUP("rocfinufft2d_destroy",5);
		ier=ROCFINUFFT_DESTROY(dplan);
		if(ier!=0){
		  printf("err %d: rocfinufft2d2_destroy\n", ier);
		  return ier;
		}
	}
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	totaltime += milliseconds;
	printf("[time  ] rocfinufft destroy:\t\t %.3g s\n", milliseconds/1000);

	printf("[Method %d] %d U pts to %d NU pts in %.3g s:      %.3g NU pts/s\n", opts.gpu_method,N1*N2,M,totaltime/1000,M/totaltime*1000);
	printf("\t\t\t\t\t(exec-only thoughput: %.3g NU pts/s)\n",M/exec_ms*1000);


	checkHipErrors(hipMemcpy(c,d_c,M*sizeof(HIPCPX),hipMemcpyDeviceToHost));
	int jt = M/2;          // check arbitrary choice of one targ pt
	CPX J = IMA*(FLT)iflag;
	CPX ct = CPX(0,0);
	int m=0;
	for (int m1=-(N1/2); m1<=(N1-1)/2; ++m1) {
		for (int m2=-(N2/2); m2<=(N2-1)/2; ++m2) {
			ct += fk[m++] * exp(J*(m1*x[jt]+m2*y[jt]));   // crude direct
		}
	}
	printf("[gpu   ] one targ: rel err in c[%ld] is %.3g\n",(int64_t)jt,abs(c[jt]-ct)/infnorm(M,c));

	hipHostFree(x);
	hipHostFree(y);
	hipHostFree(c);
	hipHostFree(fk);
	hipFree(d_x);
	hipFree(d_y);
	hipFree(d_c);
	hipFree(d_fk);
	return 0;
}