# SGEMM
An SGEMM implementation with some benchmarks, based on a UIUC ECE 508 [lab](https://github.com/illinois-impact/gpu-algorithms-labs/tree/master/labs/sgemm-regtiled-coarsened).

# How to Run
On NCSA Delta, run the following command to compile and test.

```
cmake . && make clean && make all && sbatch job.slurm 
```

# How to Profile
On NCSA Delta, run the following command to compile and test.

```
cmake . && make clean && make all && sbatch prof.slurm 
```