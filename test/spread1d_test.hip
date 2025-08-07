#include <iostream>
#include <iomanip>
#include <math.h>
#include <hip/hip_runtime.h>
#include <complex>
#include <algorithm>
#include "../src/hipspreadinterp.h"
#include "../contrib/utils.h"

using namespace std;

int main(int argc, char* argv[])
{
	int nf1, N1, M;
	FLT upsampfac=2.0;
	if (argc<4) {
		fprintf(stderr,
			"Usage: spread1d_test method nupts_distr nf1 [maxsubprobsize [M [tol [kerevalmeth]]]]\n"
			"Arguments:\n"
			"  method: One of\n"
			"    1: nupts driven, or\n"
			"    2: sub-problem\n"
			"  nupts_distr: The distribution of the points; one of\n"
			"    0: uniform, or\n"
			"    1: concentrated in a small region.\n"
			"  nf1: The size of the 1D array.\n"
			"  maxsubprobsize: Maximum size of subproblems (default 65536).\n"
			"  M: The number of non-uniform points (default nf1 / 2).\n"
			"  tol: NUFFT tolerance (default 1e-6).\n"
			"  kerevalmeth: Kernel evaluation method; one of\n"
			"     0: Exponential of square root (default), or\n"
			"     1: Horner evaluation.\n");
		return 1;
	}
	double w;
	int method;
	sscanf(argv[1],"%d",&method);

	int nupts_distribute;
	sscanf(argv[2],"%d",&nupts_distribute);
	sscanf(argv[3],"%lf",&w); nf1 = (int)w;  // so can read 1e6 right!

	int maxsubprobsize=65536;
	if(argc>4){
		sscanf(argv[4],"%d",&maxsubprobsize);
	}

	N1 = (int) nf1/upsampfac;
	M = N1;
	if(argc>5){
		sscanf(argv[5],"%lf",&w); M  = (int)w;  // so can read 1e6 right!
	}

	FLT tol=1e-6;
	if(argc>6){
		sscanf(argv[6],"%lf",&w); tol  = (FLT)w;  // so can read 1e6 right!
	}

	int kerevalmeth=0;
	if(argc>7){
		sscanf(argv[7],"%d",&kerevalmeth);
	}

	int ier;
	int dim=1;

	ROCFINUFFT_PLAN dplan = new ROCFINUFFT_PLAN_S;
        // Zero out your struct, (sets all pointers to NULL, crucial)
        memset(dplan, 0, sizeof(*dplan));
	ier = ROCFINUFFT_DEFAULT_OPTS(1 /*type*/, dim, &(dplan->opts));

	dplan->opts.gpu_method           = method;
	dplan->opts.gpu_maxsubprobsize   = maxsubprobsize;
	dplan->opts.gpu_kerevalmeth      = kerevalmeth;
	dplan->opts.gpu_sort             = 1;  // ahb changed from 0
	dplan->opts.gpu_spreadinterponly = 1;
	dplan->opts.gpu_binsizex         = 1024; //binsize needs to be set here, since
                                           //SETUP_BINSIZE() is not called in 
                                           //spread, interp only wrappers.
	ier = setup_spreader_for_nufft(dplan->spopts, tol, dplan->opts);

	cout<<scientific<<setprecision(3);

	FLT *x;
	CPX *c, *fw;
	hipHostMalloc(&x, M*sizeof(FLT));
	hipHostMalloc(&c, M*sizeof(CPX));
	hipHostMalloc(&fw,nf1*sizeof(CPX));

	FLT *d_x;
	HIPCPX *d_c, *d_fw;
	checkHipErrors(hipMalloc(&d_x,M*sizeof(FLT)));
	checkHipErrors(hipMalloc(&d_c,M*sizeof(HIPCPX)));
	checkHipErrors(hipMalloc(&d_fw,nf1*sizeof(HIPCPX)));

	switch(nupts_distribute){
		// Making data
		case 0: //uniform
			{
				for (int i = 0; i < M; i++) {
					x[i] = M_PI*randm11();// x in [-pi,pi)
					c[i].real(randm11());
					c[i].imag(randm11());
				}
			}
			break;
		case 1: // concentrate on a small region
			{
				for (int i = 0; i < M; i++) {
					x[i] = M_PI*rand01()/(nf1*2/32);// x in [-pi,pi)
					c[i].real(randm11());
					c[i].imag(randm11());
				}
			}
			break;
		default:
			fprintf(stderr, "Invalid nupts distr.\n");
			return 1;
	}

	checkHipErrors(hipMemcpy(d_x,x,M*sizeof(FLT),hipMemcpyHostToDevice));
	checkHipErrors(hipMemcpy(d_c,c,M*sizeof(CPX),hipMemcpyHostToDevice));

	hipEvent_t start, stop;
	float milliseconds = 0;
	hipEventCreate(&start);
	hipEventCreate(&stop);

	dplan->M = M;
	dplan->nf1 = nf1;
	dplan->maxbatchsize = 1;

	printf("\n# Spread timing, method %d, kernel eval meth %d, sort %d\n", method, kerevalmeth, dplan->opts.gpu_sort);
	printf("# M=%d, nf1=%d\n", M, nf1);

	hipEventRecord(start);
	checkHipErrors(hipMemset(d_fw,0,nf1*sizeof(HIPCPX)));
	ier = HIPSPREAD1D(dplan,1);
	if(ier != 0 ){
		printf("error: hipspread1d, method(%d)\n", dplan->opts.gpu_method);
		return ier;
	}
	hipEventRecord(stop);
	hipEventSynchronize(stop);
	hipEventElapsedTime(&milliseconds, start, stop);
	
	printf("[Method %d] %d NU pts to %d U pts in %.3g s \t%.3g NU pts/s \n",
		opts.gpu_method,M,nf1,milliseconds/1000,M/milliseconds*1000);

	checkHipErrors(hipMemcpy(fw,d_fw,nf1*sizeof(HIPCPX),hipMemcpyDeviceToHost));

	int nt = (int)(0.37*nf1);  // check arbitrary choice of one targ pt
	CPX Ft = CPX(0,0);
	for (int j=0; j<M; ++j) {
		FLT phase = nt * x[j];
		Ft += c[j] * CPX(cos(phase), sin(phase));
	}
	int targ = nt >= 0 ? nt : nf1+nt;  // handles neg freqs
	FLT rel_err = abs(Ft-fw[targ]) / infnorm(nf1, fw);
	printf("[gpu   ] one targ: rel err in fw[%ld] is %.3g\n", targ, rel_err);

	hipHostFree(x);
	hipHostFree(c);
	hipHostFree(fw);
	hipFree(d_x);
	hipFree(d_c);
	hipFree(d_fw);
	delete dplan;
	return 0;
}