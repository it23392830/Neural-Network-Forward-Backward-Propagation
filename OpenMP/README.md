# OpenMP Implementation - Neural Network Forward/Backward Propagation

This folder contains the shared-memory parallel implementation using OpenMP.

## Files
- nn_openmp.c : OpenMP parallel version.
- Makefile : Used for compiling with OpenMP flags.

## Compilation
gcc nn_openmp.c -fopenmp -lm -o nn_openmp

## Run (example)
export OMP_NUM_THREADS=4
./nn_openmp
