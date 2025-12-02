# MPI Implementation - Neural Network Forward/Backward Propagation

This folder contains the distributed-memory parallel implementation using MPI.

## Files
- nn_mpi.c : MPI parallel version.
- Makefile : Compile instructions using mpicc.

## Compilation
mpicc nn_mpi.c -lm -o nn_mpi

## Run (example)
mpirun -np 4 ./nn_mpi
