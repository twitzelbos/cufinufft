#include <iostream>
#include <iomanip>
#include <math.h>
#include <hip/hip_runtime.h>
#include <complex>

#include <rocfinufft_eitherprec.h>

#include "../contrib/utils.h"

using namespace std;

int main(int argc, char* argv[])
{
	int N1, N2, M, N, ntransf, maxbatchsize;
	if (argc<4) {
		fprintf(stderr,
			"Usage: rocfinufft2d1many_test method N1 N2 [ntransf [maxbatchsize [M [tol]]]]\n"
			"Arguments:\n"
			"  method: One of\n"
			"    1: nupts driven,\n"
			"    2: sub-problem, or\n"
			"    3: sub-problem with Paul's idea.\n"
			"  N1, N2: The size of the 2D array.\n"
			"  ntransf: Number of inputs (default 2 ^ 27 / (N1 * N2)).\n"
			"  maxbatchsize: Number of simultaneous transforms (or 0 for default).\n"
			"  M: The number of non-uniform points (default N1 * N2).\n"
			"  tol: NUFFT tolerance (default 1e-6).\n");
		return 1;
	}
	double w;
	int method;
	sscanf(argv[1],"%d",&method);
	sscanf(argv[2],"%lf",&w); N1 = (int)w;  // so can read 1e6 right!
	sscanf(argv[3],"%lf",&w); N2 = (int)w;  // so can read 1e6 right!
	N = N1*N2;
	M = N1*N2*2;// let density always be 2
	ntransf = pow(2,28)/M;
	if(argc>4){
		sscanf(argv[4],"%d",&ntransf);
	}
	maxbatchsize = 0;    // default (rocfinufft chooses)
	if(argc>5){
		sscanf(argv[5],"%d",&maxbatchsize);
	}

	if(argc>6){
		sscanf(argv[6],"%lf",&w); M  = (int)w;  // so can read 1e6 right!
	}

	FLT tol=1e-6;
	if(argc>7){
		sscanf(argv[7],"%lf",&w); tol  = (FLT)w;  // so can read 1e6 right!
	}
	int iflag=1;


	cout<<scientific<<setprecision(3);
	int ier;

	printf("#modes = %d, #inputs = %d, #NUpts = %d\n", N, ntransf, M);

	FLT *x, *y;
	CPX *c, *fk;
	hipHostMalloc(&x, M*sizeof(FLT));
	hipHostMalloc(&y, M*sizeof(FLT));
	hipHostMalloc(&c, M*ntransf*sizeof(CPX));
	hipHostMalloc(&fk,N1*N2*ntransf*sizeof(CPX));

	FLT *d_x, *d_y;
	HIPCPX *d_c, *d_fk;
	checkHipErrors(hipMalloc(&d_x,M*sizeof(FLT)));
	checkHipErrors(hipMalloc(&d_y,M*sizeof(FLT)));
	checkHipErrors(hipMalloc(&d_c,M*ntransf*sizeof(HIPCPX)));
	checkHipErrors(hipMalloc(&d_fk,N1*N2*ntransf*sizeof(HIPCPX)));


	// Making data
	for (int i=0; i<M; i++) {
		x[i] = M_PI*randm11();// x in [-pi,pi)
		y[i] = M_PI*randm11();
	}
	for (int i=0; i<ntransf*M; i++) {
		c[i].real(randm11());
		c[i].imag(randm11());
	}

	checkHipErrors(hipMemcpy(d_x,x,M*sizeof(FLT),hipMemcpyHostToDevice));
	checkHipErrors(hipMemcpy(d_y,y,M*sizeof(FLT),hipMemcpyHostToDevice));
	checkHipErrors(hipMemcpy(d_c,c,M*ntransf*sizeof(CPX),hipMemcpyHostToDevice));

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

	// now to our tests...
	ROCFINUFFT_PLAN dplan;
	int dim = 2;
	int type = 1;

	// Here we setup our own opts, for gpu_method.
	rocfinufft_opts opts;
	ier=ROCFINUFFT_DEFAULT_OPTS(type, dim, &opts);
	if(ier!=0){
	  printf("err %d: ROCFINUFFT_DEFAULT_OPTS\n", ier);
	  return ier;
	}

	opts.gpu_method=method;

	int nmodes[3];
	nmodes[0] = N1;
	nmodes[1] = N2;
	nmodes[2] = 1;
	hipEventRecord(start);
	ier=ROCFINUFFT_MAKEPLAN(type, dim, nmodes, iflag, ntransf, tol,
			       maxbatchsize, &dplan, &opts);
	if (ier!=0){
	  printf("err: rocfinufft2d1many_plan\n");
	  return ier;
	}
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	totaltime += milliseconds;
	printf("[time  ] rocfinufft plan:\t\t %.3g s\n", milliseconds/1000);


	hipEventRecord(start);
	ier=ROCFINUFFT_SETPTS(M, d_x, d_y, NULL, 0, NULL, NULL, NULL, dplan);
	if (ier!=0){
	  printf("err: rocfinufft_setpts\n");
	  return ier;
	}
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	totaltime += milliseconds;
	printf("[time  ] rocfinufft setNUpts:\t\t %.3g s\n", milliseconds/1000);


	hipEventRecord(start);
	ier=ROCFINUFFT_EXECUTE(d_c, d_fk, dplan);
	if (ier!=0){
	  printf("err: rocfinufft2d1many_exec\n");
	  return ier;
	}
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	totaltime += milliseconds;
	float exec_ms = milliseconds;
	printf("[time  ] rocfinufft exec:\t\t %.3g s\n", milliseconds/1000);

	hipEventRecord(start);
	ier=ROCFINUFFT_DESTROY(dplan);
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	totaltime += milliseconds;
	printf("[time  ] rocfinufft destroy:\t\t %.3g s\n", milliseconds/1000);

	checkHipErrors(hipMemcpy(fk,d_fk,N1*N2*ntransf*sizeof(HIPCPX),
		hipMemcpyDeviceToHost));

	printf("[Method %d] %d NU pts to %d U pts, %d inputs, in %.3g s:\n",
			opts.gpu_method,M,N1*N2,ntransf,totaltime/1000);
        printf("\t\t\t\t\t%.3g NU pts/s, %.3g trans/s\n",(double)ntransf*M/totaltime*1000, (double)ntransf/totaltime*1000);
	printf("\t\t\t\t\t(exec-only thoughput: %.3g NU pts/s, %.3g trans/s)\n",(double)ntransf*M/exec_ms*1000, (double)ntransf/exec_ms*1000);

	// Test a single mode from a single input for correctness
	int nt1 = (int)(0.37*N1), nt2 = (int)(0.26*N2);  // choose some mode index to check
	CPX Ft = CPX(0,0), J = IMA*(FLT)iflag;
	for (int j=0; j<M; ++j)
		Ft += c[j] * exp(J*(nt1*x[j]+nt2*y[j]));   // crude direct
	int it = N1/2+nt1 + N1*(N2/2+nt2);   // index in complex F as 1d array
	printf("[gpu   ] one mode: rel err in F[%ld,%ld] is %.3g\n",(int)nt1,(int)nt2,abs(Ft-fk[it])/infnorm(N,fk));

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