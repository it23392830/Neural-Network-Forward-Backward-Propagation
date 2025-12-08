#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

// =========================
// Activation functions
// =========================
float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

float sigmoid_derivative(float x) {
    return x * (1.0f - x);
}

// =========================
// MAIN
// =========================
int main() {

    // Hyperparameters
    int input_dim = 4;
    int hidden_dim = 4;
    int output_dim = 1;
    int num_samples = 10000;
    float lr = 0.1f;
    int epochs = 50;

    // Set number of threads (you will modify this when testing)
    int NUM_THREADS = omp_get_max_threads();
    printf("Running with %d OpenMP threads\n", NUM_THREADS);


    // =========================
    // Allocate dataset
    // =========================
    float **X = malloc(num_samples * sizeof(float*));
    float *y = malloc(num_samples * sizeof(float));

    for (int i = 0; i < num_samples; i++)
        X[i] = malloc(input_dim * sizeof(float));

    // Generate synthetic dataset
    for (int i = 0; i < num_samples; i++) {
        float sum = 0;
        for (int j = 0; j < input_dim; j++) {
            X[i][j] = (float)rand() / RAND_MAX;
            sum += X[i][j];
        }
        y[i] = (sum > (input_dim / 2.0f)) ? 1.0f : 0.0f;
    }

    // =========================
    // Initialize weights
    // =========================
    float **W1 = malloc(input_dim * sizeof(float*));
    float *b1 = malloc(hidden_dim * sizeof(float));
    float *W2 = malloc(hidden_dim * sizeof(float));
    float b2 = 0.1f;

    for (int i = 0; i < input_dim; i++)
        W1[i] = malloc(hidden_dim * sizeof(float));

    for (int i = 0; i < input_dim; i++)
        for (int j = 0; j < hidden_dim; j++)
            W1[i][j] = ((float)rand() / RAND_MAX) - 0.5f;

    for (int j = 0; j < hidden_dim; j++)
        b1[j] = ((float)rand() / RAND_MAX) - 0.5f;

    for (int j = 0; j < hidden_dim; j++)
        W2[j] = ((float)rand() / RAND_MAX) - 0.5f;

    // Temporary buffers
    float *Z1 = malloc(hidden_dim * sizeof(float));
    float *A1 = malloc(hidden_dim * sizeof(float));

    // Timing start
    double start = omp_get_wtime();

    // =========================
    // TRAINING LOOP
    // =========================
    for (int epoch = 0; epoch < epochs; epoch++) {

        float total_loss = 0.0f;

        // Parallelize outer loop (samples)
        #pragma omp parallel for reduction(+:total_loss) private(Z1, A1)
        //OpenMP divides the 10,000 samples across available threads
        //Reduction is used because total_loss is updated by every thread, 
        //and reduction prevents race conditions by giving each thread a private copy and adding them at the end.
        //Z1 and A1 are marked private because they store intermediate activations for each sample; if shared, different threads would overwrite
        //them and corrupt the forward/backward propagation.
        for (int n = 0; n < num_samples; n++) {

            float local_Z1[hidden_dim];
            float local_A1[hidden_dim];

            // ---------- Forward Pass ----------
            for (int j = 0; j < hidden_dim; j++) {

                local_Z1[j] = b1[j];

                for (int k = 0; k < input_dim; k++)
                    local_Z1[j] += X[n][k] * W1[k][j];

                local_A1[j] = sigmoid(local_Z1[j]);
            }

            float Z2 = b2;
            for (int j = 0; j < hidden_dim; j++)
                Z2 += local_A1[j] * W2[j];

            float A2 = sigmoid(Z2);

            float error = y[n] - A2;
            total_loss += error * error;

            // ---------- Backward ----------
            float dZ2 = error * sigmoid_derivative(A2);

            float dW2[hidden_dim], dA1[hidden_dim], dZ1[hidden_dim];

            for (int j = 0; j < hidden_dim; j++) {
                dW2[j] = local_A1[j] * dZ2;
                dA1[j] = dZ2 * W2[j];
                dZ1[j] = dA1[j] * sigmoid_derivative(local_A1[j]);
            }

            float dW1[input_dim][hidden_dim];
            for (int k = 0; k < input_dim; k++)
                for (int j = 0; j < hidden_dim; j++)
                    dW1[k][j] = X[n][k] * dZ1[j];

            // ---------- Weight Update (Critical Section) ----------
            #pragma omp critical
            {
                for (int j = 0; j < hidden_dim; j++)
                    W2[j] += lr * dW2[j];

                b2 += lr * dZ2;

                for (int k = 0; k < input_dim; k++)
                    for (int j = 0; j < hidden_dim; j++)
                        W1[k][j] += lr * dW1[k][j];

                for (int j = 0; j < hidden_dim; j++)
                    b1[j] += lr * dZ1[j];
            }
        }
        //Because W1, W2, b1, b2 are shared memory variables.
        //If many threads modify them simultaneously → race conditions → corrupted training.
        //when thread counts go higher then bottleneck will happen and more threads -> worst performance(more waiting)
        printf("Epoch %d  |  Loss = %f\n", epoch, total_loss / num_samples);
    }

    double end = omp_get_wtime();
    printf("\nOpenMP Training Time (%d threads): %f seconds\n",
           NUM_THREADS, end - start);

    return 0;
}
