#include <cstdio>
#include <cstdlib>

#include "template.hu"

#define TILE_SZ_A 128
#define TILE_SZ_B 16
#define TILE_SZ_RATIO (TILE_SZ_A/TILE_SZ_B)

__global__ void mysgemm(int m, int n, int k, const float *A, const float *B, float* C) {

  /********************************************************************
  *
  * Compute C = A x B
  *   where A is a (m x k) matrix
  *   where B is a (k x n) matrix
  *   where C is a (m x n) matrix
  *
  * Use register and shared memory tiling and thread coarsening
  *
  * NOTE: A and C are column major, B is row major
  *
  ********************************************************************/

  // Macros for accessing flattened matrices
  #define A(row,col) A[(row) + (col)*m]
  #define B(row,col) B[(row)*n + (col)]
  #define C(row,col) C[(row) + (col)*m]

  #define MB(row,col) ((row)*TILE_SZ_B + (col))

  __shared__ float sdata[TILE_SZ_RATIO * TILE_SZ_B];
  float aslice[TILE_SZ_RATIO];
  float bslice[TILE_SZ_B];

  for (int i = 0; i < TILE_SZ_B; i++) bslice[i] = 0.0f;

  int row_base = blockIdx.y*TILE_SZ_A;
  int col_base = blockIdx.x*TILE_SZ_B;
  int row = row_base + threadIdx.y*blockDim.x + threadIdx.x;

  for (int step = 0; step < (k - 1)/TILE_SZ_RATIO + 1; step++) {
    int dist = step * TILE_SZ_RATIO;

    // Load B tile into shared memory
    for (int rowB = dist; rowB < dist + TILE_SZ_RATIO; rowB++) {
      for (int col = col_base; col < col_base + TILE_SZ_B; col++) {
        if (rowB < k && col < n) {
          sdata[MB(rowB%TILE_SZ_RATIO, col%TILE_SZ_B)] = B(rowB, col);
        } else  {
          sdata[MB(rowB%TILE_SZ_RATIO, col%TILE_SZ_B)] = 0.0f;
        }
      }
    }

    // Load A slice into registers
    for (int col = dist; col < dist + TILE_SZ_RATIO; col++) {
      if (row < m && col < k) {
        aslice[col%TILE_SZ_RATIO] = A(row, col);
      } else {
        aslice[col%TILE_SZ_RATIO] = 0.0f;
      }
    }

    __syncthreads();

    // Calculate the multiplication results
    for (int i = 0; i < TILE_SZ_RATIO; i++) {
      for (int j = 0; j < TILE_SZ_B; j++) {
        bslice[j] += aslice[i]*sdata[MB(i, j)];
      }
    }
  }

  for (int col = col_base; col < col_base + TILE_SZ_B; col++) {
    if (row < m && col < n) C(row, col) = bslice[col%TILE_SZ_B];
  }

  __syncthreads();

  // SSL Hint (9/6/21): try using just one register for the tile of A 
  // rather than several--in other words, load one value (per thread) 
  // from A and compute using that value rather than loading all values 
  // before doing the computation.  This approach seems to be slightly 
  // faster than the alternative.
}

void basicSgemm(char transa, char transb, int m, int n, int k, float alpha, const float *A, int lda, const float *B, int ldb, float beta, float *C, int ldc)
{
    if ((transa != 'N') && (transa != 'n')) {
	    printf("unsupported value of 'transa'\n");
    	return;
    }

    if ((transb != 'T') && (transb != 't')) {
	    printf("unsupported value of 'transb'\n");
	    return;
    }

    if ((alpha - 1.0f > 1e-10) || (alpha - 1.0f < -1e-10)) {
	    printf("unsupported value of alpha\n");
	    return;
    }

    if ((beta - 0.0f > 1e-10) || (beta - 0.0f < -1e-10)) {
	    printf("unsupported value of beta\n");
	    return;
    }

    // Initialize thread block and kernel grid dimensions ---------------------

    // Your code need only consider the m, n, k, A, B, and C parameters of
    // the function, which provide the matrix sizes (m, n, k) and data
    // (A, B, C).

    //INSERT CODE HERE


    // Invoke CUDA kernel -----------------------------------------------------

    //INSERT CODE HERE
    dim3 dimBlock(TILE_SZ_B, TILE_SZ_RATIO, 1);
    dim3 dimGrid((n - 1)/TILE_SZ_B + 1, (m - 1)/TILE_SZ_A + 1, 1);
    mysgemm<<<dimGrid, dimBlock>>>(m, n, k, A, B, C);

}

