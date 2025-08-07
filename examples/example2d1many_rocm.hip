// ROCm/HIP example for 2D type 1 transform with multiple vectors
// Adapted from cuFINUFFT example

#include <iostream>
#include <iomanip>
#include <math.h>
#include <hip/hip_runtime.h>
#include <rocfft/rocfft.h>
#include <complex>

#include "../include/rocfinufft.h"

using namespace std;

int main(int argc, char* argv[])
{
    // Initialize ROCm
    int deviceCount;
    hipGetDeviceCount(&deviceCount);
    if (deviceCount == 0) {
        printf("No ROCm-capable devices found.\n");
        return 1;
    }
    
    printf("Found %d ROCm device(s)\n", deviceCount);
    
    // Initialize rocFFT
    rocfft_setup();
    
    // Problem parameters
    int M = 65536;      // number of nonuniform points
    int N1 = 128, N2 = 128;  // output grid size
    int ntransf = 8;    // number of transforms to compute
    double tol = 1e-9;  // desired accuracy
    
    // Allocate and initialize nonuniform points
    double *x = (double*)malloc(M * sizeof(double));
    double *y = (double*)malloc(M * sizeof(double));
    
    // Random nonuniform points in [-pi, pi]
    for (int i = 0; i < M; i++) {
        x[i] = M_PI * (2.0 * ((double)rand()/RAND_MAX) - 1.0);
        y[i] = M_PI * (2.0 * ((double)rand()/RAND_MAX) - 1.0);
    }
    
    // Allocate strength arrays (one per transform)
    hipDoubleComplex **c = (hipDoubleComplex**)malloc(ntransf * sizeof(hipDoubleComplex*));
    for (int t = 0; t < ntransf; t++) {
        c[t] = (hipDoubleComplex*)malloc(M * sizeof(hipDoubleComplex));
        // Initialize with random values
        for (int i = 0; i < M; i++) {
            c[t][i].x = ((double)rand()/RAND_MAX) - 0.5;
            c[t][i].y = ((double)rand()/RAND_MAX) - 0.5;
        }
    }
    
    // Allocate output arrays
    hipDoubleComplex **fk = (hipDoubleComplex**)malloc(ntransf * sizeof(hipDoubleComplex*));
    for (int t = 0; t < ntransf; t++) {
        fk[t] = (hipDoubleComplex*)malloc(N1 * N2 * sizeof(hipDoubleComplex));
    }
    
    // Set up rocfinufft
    rocfinufft_plan plan;
    rocfinufft_opts opts;
    rocfinufft_default_opts(1, 2, &opts);  // type 1, 2D
    
    int n_modes[] = {N1, N2};
    int ier = rocfinufft_makeplan(1, 2, n_modes, 1, ntransf, tol, ntransf, &plan, &opts);
    if (ier != 0) {
        printf("rocfinufft_makeplan failed with error %d\n", ier);
        return 1;
    }
    
    // Set the nonuniform points
    ier = rocfinufft_setpts(M, x, y, NULL, 0, NULL, NULL, NULL, plan);
    if (ier != 0) {
        printf("rocfinufft_setpts failed with error %d\n", ier);
        return 1;
    }
    
    // Execute transforms
    printf("Executing %d transforms of size %d -> %d x %d...\n", ntransf, M, N1, N2);
    
    auto start = chrono::high_resolution_clock::now();
    
    for (int t = 0; t < ntransf; t++) {
        ier = rocfinufft_execute(c[t], fk[t], plan);
        if (ier != 0) {
            printf("rocfinufft_execute failed with error %d for transform %d\n", ier, t);
            return 1;
        }
    }
    
    // Synchronize to ensure all transforms are complete
    hipDeviceSynchronize();
    
    auto end = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::microseconds>(end - start);
    
    printf("Total time for %d transforms: %.3f ms\n", ntransf, duration.count() / 1000.0);
    printf("Average time per transform: %.3f ms\n", duration.count() / (1000.0 * ntransf));
    
    // Verify one result (simple check)
    double max_val = 0.0;
    for (int i = 0; i < N1 * N2; i++) {
        double val = sqrt(fk[0][i].x * fk[0][i].x + fk[0][i].y * fk[0][i].y);
        if (val > max_val) max_val = val;
    }
    printf("Max output magnitude: %.6e\n", max_val);
    
    // Cleanup
    rocfinufft_destroy(plan);
    
    for (int t = 0; t < ntransf; t++) {
        free(c[t]);
        free(fk[t]);
    }
    free(c);
    free(fk);
    free(x);
    free(y);
    
    rocfft_cleanup();
    
    printf("ROCm/HIP example completed successfully!\n");
    return 0;
}