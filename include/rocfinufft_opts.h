// ROCm/HIP options struct for rocfinufft

#ifndef ROCFINUFFT_OPTS_H
#define ROCFINUFFT_OPTS_H

// ROCm/HIP options struct - adapted from cufinufft_opts
typedef struct rocfinufft_opts {
	// sphinx tag (don't remove): @rocfinufft_opts_start
	double upsampfac;   // upsampling factor: sigma in Dutt & Rokhlin, or R in Greengard & Lee 
	int gpu_method;     // for gpu: 1,2 for 2d, 1,2,4 for 3d
	int gpu_sort;       // for gpu: 0 (no sort), 1 (sort)  
	int gpu_binsizex;   // for gpu: bin size in x-direction  
	int gpu_binsizey;   // for gpu: bin size in y-direction  
	int gpu_binsizez;   // for gpu: bin size in z-direction  
	int gpu_obinsizex;  // for gpu: outer bin size in x-direction, method 4
	int gpu_obinsizey;  // for gpu: outer bin size in y-direction, method 4  
	int gpu_obinsizez;  // for gpu: outer bin size in z-direction, method 4  
	int gpu_maxsubprobsize; // for gpu: max subproblem size
	int gpu_kerevalmeth; // for gpu: kernel evaluation method, 0=Horner, 1=direct
	// sphinx tag (don't remove): @rocfinufft_opts_end
} rocfinufft_opts;

#endif // ROCFINUFFT_OPTS_H