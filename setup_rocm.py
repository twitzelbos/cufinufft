# This defines the Python module installation for ROCFINUFFT.

import os
import ctypes

from setuptools import setup, Extension

# Description
DESCRIPTION = "Non-uniform fast Fourier transforms on AMD ROCm GPUs"

with open(os.path.join('python', 'rocfinufft', 'README.md'), encoding='utf8') as fh:
    LONG_DESCRIPTION = fh.read()

# Parse the requirements
with open(os.path.join('python', 'rocfinufft', 'requirements.txt'), 'r') as fh:
    requirements = [item.strip() for item in fh.readlines()]

# Sanity check that we can find the ROCm rocfinufft libraries before we get too far.
try:
    lib = ctypes.cdll.LoadLibrary('librocfinufft.so')
except Exception as e:
    print('ROCm shared libraries not found in library path.'
          '  Please refer to installation documentation at http://github.com/flatironinstitute/cufinufft'
          ' and ensure ROCm installation is successful first before attempting to install the Python wrappers.')
    raise(e)
print('rocfinufft ROCm shared libraries found, continuing...')


# Python Package Setup
setup(
    name='rocfinufft',
    version='1.0',
    author='Thomas Witzel (ported from cuFINUFFT by Yu-shuan Melody Shih, Garrett Wright, Joakim Anden, Johannes Blaschke, Alex Barnett)',
    author_email='twitzel@mgh.harvard.edu',
    url='https://github.com/flatironinstitute/cufinufft',
    description=DESCRIPTION,
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    license="Apache 2",
    packages=['rocfinufft'],
    package_dir={'': 'python'},
    install_requires=requirements,
    # If you'd like to build or alter the docs you may additionally require these.
    extras_require={
        'docs': ['sphinx', 'sphinx_rtd_theme']
    },
    classifiers=['Intended Audience :: Science/Research',
        'License :: OSI Approved :: Apache Software License',
        'Programming Language :: Python :: 3',
        'Programming Language :: C++',
        'Operating System :: POSIX :: Linux',
        'Environment :: GPU',
        'Topic :: Scientific/Engineering :: Mathematics'],
    python_requires='>=3.6',
    zip_safe=False,
    # This explicitly tells the wheel systems that we're platform specific.
    #   Additionally, will create a new cPython library with a decorated name
    #   that is rpath linked to ROCm library, also decorated (by auditwheel).
    #   Most importantly, pip will manage to install all this stuff in
    #   in places Python can find it (with a little help).
    py_modules=['rocfinufftc'],
    ext_modules=[
        Extension(name='rocfinufftc',
                  sources=[],
                  libraries=['rocfinufft'],
                  library_dirs=['lib'])
        ]
)