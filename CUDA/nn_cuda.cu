#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>          // for host-side timing
#include <cuda_runtime.h>  // CUDA runtime API

// ------------------------------
// Hyperparameters (constants)
// ------------------------------
#define INPUT_DIM   4
#define HIDDEN_DIM  4
#define OUTPUT_DIM  1

#define MAX_HIDDEN  16     // safety upper bound for hidden_dim

// ------------------------------
// Activation functions (host + device)
// ------------------------------
__host__ __device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__host__ __device__ float sigmoid_derivative(float x) {
    // x is assumed to be sigmoid(x_raw)
    return x * (1.0f - x);
}

// ------------------------------
// CUDA Kernel: Forward Pass
// Each thread processes ONE sample
// ------------------------------
__global__ void forward_kernel(
    const float* X,      // [num_samples * INPUT_DIM]
    const float* W1,     // [INPUT_DIM * HIDDEN_DIM]
    const float* b1,     // [HIDDEN_DIM]
    const float* W2,     // [HIDDEN_DIM]
    float b2,
    float* A1_out,       // [num_samples * HIDDEN_DIM]
    float* A2_out,       // [num_samples]
    int num_samples,
    int input_dim,
    int hidden_dim
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= num_samples) return;

    // Local arrays for this sample
    float A1[MAX_HIDDEN];

    // Hidden layer: Z1 = X * W1 + b1, A1 = sigmoid(Z1)
    for (int j = 0; j < hidden_dim; j++) {
        float z = b1[j];
        for (int k = 0; k < input_dim; k++) {
            float x_val = X[n * input_dim + k];
            float w_val = W1[k * hidden_dim + j];
            z += x_val * w_val;
        }
        A1[j] = sigmoid(z);
    }

    // Output layer: Z2 = A1 * W2 + b2
    float z2 = b2;
    for (int j = 0; j < hidden_dim; j++) {
        z2 += A1[j] * W2[j];
    }
    float a2 = sigmoid(z2);

    // Store outputs for this sample
    for (int j = 0; j < hidden_dim; j++) {
        A1_out[n * hidden_dim + j] = A1[j];
    }
    A2_out[n] = a2;
}

// ------------------------------
// Main
// ------------------------------
int main() {

    // --------------------------
    // Hyperparameters
    // --------------------------
    int num_samples = 10000;
    int input_dim   = INPUT_DIM;
    int hidden_dim  = HIDDEN_DIM;
    int epochs      = 50;
    float lr        = 0.1f;

    // --------------------------
    // Host memory allocation
    // --------------------------
    float *X_h  = (float*)malloc(num_samples * input_dim * sizeof(float));
    float *y_h  = (float*)malloc(num_samples * sizeof(float));

    // Weights and biases (host)
    float *W1_h = (float*)malloc(input_dim * hidden_dim * sizeof(float));
    float *b1_h = (float*)malloc(hidden_dim * sizeof(float));
    float *W2_h = (float*)malloc(hidden_dim * sizeof(float));
    float  b2_h;

    // Activations from GPU
    float *A1_h = (float*)malloc(num_samples * hidden_dim * sizeof(float));
    float *A2_h = (float*)malloc(num_samples * sizeof(float));

    // --------------------------
    // Generate synthetic dataset (host)
    // --------------------------
    for (int n = 0; n < num_samples; n++) {
        float sum = 0.0f;
        for (int k = 0; k < input_dim; k++) {
            float val = (float)rand() / RAND_MAX;
            X_h[n * input_dim + k] = val;
            sum += val;
        }
        y_h[n] = (sum > (input_dim / 2.0f)) ? 1.0f : 0.0f;
    }

    // --------------------------
    // Initialize weights (host)
    // --------------------------
    for (int k = 0; k < input_dim; k++)
        for (int j = 0; j < hidden_dim; j++)
            W1_h[k * hidden_dim + j] = ((float)rand() / RAND_MAX) - 0.5f;

    for (int j = 0; j < hidden_dim; j++)
        b1_h[j] = ((float)rand() / RAND_MAX) - 0.5f;

    for (int j = 0; j < hidden_dim; j++)
        W2_h[j] = ((float)rand() / RAND_MAX) - 0.5f;

    b2_h = 0.1f;

    // --------------------------
    // Device memory allocation
    // --------------------------
    float *X_d, *W1_d, *b1_d, *W2_d, *A1_d, *A2_d;
    float *y_d; // not strictly needed on device here, but allocated for completeness

    cudaMalloc((void**)&X_d,  num_samples * input_dim * sizeof(float));
    cudaMalloc((void**)&y_d,  num_samples * sizeof(float));
    cudaMalloc((void**)&W1_d, input_dim * hidden_dim * sizeof(float));
    cudaMalloc((void**)&b1_d, hidden_dim * sizeof(float));
    cudaMalloc((void**)&W2_d, hidden_dim * sizeof(float));
    cudaMalloc((void**)&A1_d, num_samples * hidden_dim * sizeof(float));
    cudaMalloc((void**)&A2_d, num_samples * sizeof(float));

    // Copy dataset to device once (static across epochs)
    cudaMemcpy(X_d, X_h, num_samples * input_dim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(y_d, y_h, num_samples * sizeof(float), cudaMemcpyHostToDevice);

    // --------------------------
    // CUDA kernel config
    // (You will vary blockSize in experiments)
    // --------------------------
    int blockSize = 256;  // try 64, 128, 256, 512
    int gridSize  = (num_samples + blockSize - 1) / blockSize;

    printf("CUDA configuration: gridSize=%d, blockSize=%d\n", gridSize, blockSize);

    // --------------------------
    // TRAINING LOOP
    // --------------------------
    auto start = std::chrono::high_resolution_clock::now();

    for (int epoch = 0; epoch < epochs; epoch++) {

        // Copy current weights to device
        cudaMemcpy(W1_d, W1_h, input_dim * hidden_dim * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(b1_d, b1_h, hidden_dim * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(W2_d, W2_h, hidden_dim * sizeof(float), cudaMemcpyHostToDevice);
        // b2 is scalar, passed by value to kernel

        // ---------- Forward pass on GPU ----------
        forward_kernel<<<gridSize, blockSize>>>(
            X_d,
            W1_d,
            b1_d,
            W2_d,
            b2_h,
            A1_d,
            A2_d,
            num_samples,
            input_dim,
            hidden_dim
        );
        cudaDeviceSynchronize();

        // Bring activations back to host
        cudaMemcpy(A1_h, A1_d, num_samples * hidden_dim * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(A2_h, A2_d, num_samples * sizeof(float), cudaMemcpyDeviceToHost);

        // ---------- Backward pass + weight update on CPU ----------
        float total_loss = 0.0f;

        // Gradients (batch)
        float *dW1 = (float*)calloc(input_dim * hidden_dim, sizeof(float));
        float *dW2 = (float*)calloc(hidden_dim, sizeof(float));
        float *db1 = (float*)calloc(hidden_dim, sizeof(float));
        float db2  = 0.0f;

        for (int n = 0; n < num_samples; n++) {
            float A2 = A2_h[n];
            float target = y_h[n];
            float error = target - A2;

            total_loss += error * error;

            float dZ2 = error * sigmoid_derivative(A2);

            // Hidden contributions
            float dZ1[HIDDEN_DIM];

            for (int j = 0; j < hidden_dim; j++) {
                float a1 = A1_h[n * hidden_dim + j];

                dW2[j] += a1 * dZ2;

                float dA1 = dZ2 * W2_h[j];
                dZ1[j] = dA1 * sigmoid_derivative(a1);
                db1[j] += dZ1[j];
            }
            db2 += dZ2;

            // Input → hidden
            for (int k = 0; k < input_dim; k++) {
                float x_val = X_h[n * input_dim + k];
                for (int j = 0; j < hidden_dim; j++) {
                    dW1[k * hidden_dim + j] += x_val * dZ1[j];
                }
            }
        }

        // Gradient descent update (batch)
        for (int k = 0; k < input_dim; k++)
            for (int j = 0; j < hidden_dim; j++)
                W1_h[k * hidden_dim + j] += lr * dW1[k * hidden_dim + j];

        for (int j = 0; j < hidden_dim; j++)
            W2_h[j] += lr * dW2[j];

        for (int j = 0; j < hidden_dim; j++)
            b1_h[j] += lr * db1[j];

        b2_h += lr * db2;

        free(dW1);
        free(dW2);
        free(db1);

        printf("Epoch %d | Loss = %f\n", epoch, total_loss / num_samples);
    }

    auto end = std::chrono::high_resolution_clock::now();
    double seconds = std::chrono::duration<double>(end - start).count();

    printf("\nCUDA Training Time (grid=%d, block=%d): %f seconds\n",
           gridSize, blockSize, seconds);

    // Cleanup
    cudaFree(X_d);
    cudaFree(y_d);
    cudaFree(W1_d);
    cudaFree(b1_d);
    cudaFree(W2_d);
    cudaFree(A1_d);
    cudaFree(A2_d);

    free(X_h);
    free(y_h);
    free(W1_h);
    free(b1_h);
    free(W2_h);
    free(A1_h);
    free(A2_h);

    return 0;
}

