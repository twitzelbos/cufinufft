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
	int N1, N2, N3, M, N;
	if (argc<4) {
		fprintf(stderr,
			"Usage: rocfinufft3d1_test method N1 N2 N3 [M [tol]]\n"
			"Arguments:\n"
			"  method: One of\n"
			"    1: nupts driven,\n"
			"    2: sub-problem, or\n"
			"    4: block gather.\n"
			"  N1, N2, N3: The size of the 3D array.\n"
			"  M: The number of non-uniform points (default N1 * N2 * N3).\n"
			"  tol: NUFFT tolerance (default 1e-6).\n");
		return 1;
	}
	double w;
	int method;
	sscanf(argv[1],"%d",&method);
	sscanf(argv[2],"%lf",&w); N1 = (int)w;  // so can read 1e6 right!
	sscanf(argv[3],"%lf",&w); N2 = (int)w;  // so can read 1e6 right!
	sscanf(argv[4],"%lf",&w); N3 = (int)w;  // so can read 1e6 right!

	M = N1*N2*N3;// let density always be 1
	if(argc>5){
		sscanf(argv[5],"%lf",&w); M  = (int)w;  // so can read 1e6 right!
	}

	FLT tol=1e-6;
	if(argc>6){
		sscanf(argv[6],"%lf",&w); tol  = (FLT)w;  // so can read 1e6 right!
	}
	int iflag=1;


	cout<<scientific<<setprecision(3);
	int ier;


	FLT *x, *y, *z;
	CPX *c, *fk;
	hipHostMalloc(&x, M*sizeof(FLT));
	hipHostMalloc(&y, M*sizeof(FLT));
	hipHostMalloc(&z, M*sizeof(FLT));
	hipHostMalloc(&c, M*sizeof(CPX));
	hipHostMalloc(&fk,N1*N2*N3*sizeof(CPX));

	FLT *d_x, *d_y, *d_z;
	HIPCPX *d_c, *d_fk;
	checkHipErrors(hipMalloc(&d_x,M*sizeof(FLT)));
	checkHipErrors(hipMalloc(&d_y,M*sizeof(FLT)));
	checkHipErrors(hipMalloc(&d_z,M*sizeof(FLT)));
	checkHipErrors(hipMalloc(&d_c,M*sizeof(HIPCPX)));
	checkHipErrors(hipMalloc(&d_fk,N1*N2*N3*sizeof(HIPCPX)));

	// Making data
	for (int i = 0; i < M; i++) {
		x[i] = M_PI*randm11();// x in [-pi,pi)
		y[i] = M_PI*randm11();
		z[i] = M_PI*randm11();
		c[i].real(randm11());
		c[i].imag(randm11());
	}

	checkHipErrors(hipMemcpy(d_x,x,M*sizeof(FLT),hipMemcpyHostToDevice));
	checkHipErrors(hipMemcpy(d_y,y,M*sizeof(FLT),hipMemcpyHostToDevice));
	checkHipErrors(hipMemcpy(d_z,z,M*sizeof(FLT),hipMemcpyHostToDevice));
	checkHipErrors(hipMemcpy(d_c,c,M*sizeof(HIPCPX),hipMemcpyHostToDevice));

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
	int dim = 3;
	int type = 1;

	// Here we setup our own opts, for gpu_method and gpu_kerevalmeth.
	rocfinufft_opts opts;
	ier=ROCFINUFFT_DEFAULT_OPTS(type, dim, &opts);
	if(ier!=0){
	  printf("err %d: ROCFINUFFT_DEFAULT_OPTS\n", ier);
	  return ier;
	}
	opts.gpu_method=method;
	opts.gpu_kerevalmeth=1;

	int nmodes[3];
	int ntransf = 1;
	int maxbatchsize = 1;
	nmodes[0] = N1;
	nmodes[1] = N2;
	nmodes[2] = N3;
	hipEventRecord(start);
	ier=ROCFINUFFT_MAKEPLAN(type, dim, nmodes, iflag, ntransf, tol,
			       maxbatchsize, &dplan, &opts);
	if (ier!=0){
	  printf("err: rocfinufft_makeplan\n");
	  return ier;
	}
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	totaltime += milliseconds;
	printf("[time  ] rocfinufft plan:\t\t %.3g s\n", milliseconds/1000);


	hipEventRecord(start);
	ier=ROCFINUFFT_SETPTS(M, d_x, d_y, d_z, 0, NULL, NULL, NULL, dplan);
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
	  printf("err: rocfinufft_execute\n");
	  return ier;
	}
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	totaltime += milliseconds;
	float exec_ms =	milliseconds;
	printf("[time  ] rocfinufft exec:\t\t %.3g s\n", milliseconds/1000);

	hipEventRecord(start);
	ier=ROCFINUFFT_DESTROY(dplan);
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	totaltime += milliseconds;
	printf("[time  ] rocfinufft destroy:\t\t %.3g s\n", milliseconds/1000);

	checkHipErrors(hipMemcpy(fk,d_fk,N1*N2*N3*sizeof(HIPCPX),
		hipMemcpyDeviceToHost));

	printf("[Method %d] %ld NU pts to %d U pts in %.3g s:\t%.3g NU pts/s\n",
			opts.gpu_method,M,N1*N2*N3,totaltime/1000,M/totaltime*1000);
        printf("\t\t\t\t\t(exec-only thoughput: %.3g NU pts/s)\n",M/exec_ms*1000);

	int nt1 = (int)(0.37*N1), nt2 = (int)(0.26*N2), nt3 = (int) (0.13*N3);  // choose some mode index to check
	CPX Ft = CPX(0,0), J = IMA*(FLT)iflag;
	for (int j=0; j<M; ++j)
		Ft += c[j] * exp(J*(nt1*x[j]+nt2*y[j]+nt3*z[j]));   // crude direct
	int it = N1/2+nt1 + N1*(N2/2+nt2) + N1*N2*(N3/2+nt3);   // index in complex F as 1d array
	N = N1*N2*N3;
//	printf("[gpu   ] one mode: abs err in F[%ld,%ld,%ld] is %.3g\n",(int)nt1,
//		(int)nt2, (int)nt3, (abs(Ft-fk[it])));
	printf("[gpu   ] one mode: rel err in F[%ld,%ld,%ld] is %.3g\n",(int)nt1,
		(int)nt2, (int)nt3, abs(Ft-fk[it])/infnorm(N,fk));

	hipHostFree(x);
	hipHostFree(y);
	hipHostFree(z);
	hipHostFree(c);
	hipHostFree(fk);
	hipFree(d_x);
	hipFree(d_y);
	hipFree(d_z);
	hipFree(d_c);
	hipFree(d_fk);

	return 0;
}