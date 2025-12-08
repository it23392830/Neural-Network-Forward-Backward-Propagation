#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

// ------------------------------
// Utility functions
// ------------------------------

float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

float sigmoid_derivative(float x) {
    return x * (1 - x);
}

//Generates a random binary classification dataset
//Initializes a small neural network (4 → 4 → 1)

// ------------------------------
// MAIN PROGRAM
// ------------------------------
int main() {

    int input_dim = 4;       // Number of features
    int hidden_dim = 4;      // Hidden neurons
    int output_dim = 1;      // Binary output
    int num_samples = 10000; // Data size
    float lr = 0.1f;         // Learning rate
    int epochs = 50;         // Training loops

    // ------------------------------
    // Allocate memory
    // ------------------------------
    float **X = malloc(num_samples * sizeof(float*));
    float *y = malloc(num_samples * sizeof(float));

    for (int i = 0; i < num_samples; i++)
        X[i] = malloc(input_dim * sizeof(float));

    // Random synthetic dataset
    for (int i = 0; i < num_samples; i++) {
        float sum = 0;
        for (int j = 0; j < input_dim; j++) {
            X[i][j] = (float)rand() / RAND_MAX;
            sum += X[i][j];
        }
        y[i] = sum > (input_dim / 2.0) ? 1.0 : 0.0;
    }

    // ------------------------------
    // Allocate weights
    // ------------------------------
    float **W1 = malloc(input_dim * sizeof(float*));
    float *b1 = malloc(hidden_dim * sizeof(float));
    float *W2 = malloc(hidden_dim * sizeof(float));
    float b2 = 0.1f;

    for (int i = 0; i < input_dim; i++)
        W1[i] = malloc(hidden_dim * sizeof(float));

    // Initialize weights
    for (int i = 0; i < input_dim; i++)
        for (int j = 0; j < hidden_dim; j++)
            W1[i][j] = ((float)rand()/RAND_MAX) - 0.5f;

    for (int j = 0; j < hidden_dim; j++)
        b1[j] = ((float)rand()/RAND_MAX) - 0.5f;

    for (int j = 0; j < hidden_dim; j++)
        W2[j] = ((float)rand()/RAND_MAX) - 0.5f;

    // Temporary buffers
    float *Z1 = malloc(hidden_dim * sizeof(float));
    float *A1 = malloc(hidden_dim * sizeof(float));

    // Start timing
    double start = omp_get_wtime();

    // ------------------------------
    // TRAINING LOOP
    // ------------------------------
    for (int epoch = 0; epoch < epochs; epoch++) {

        float total_loss = 0.0f;

        for (int n = 0; n < num_samples; n++) {

            // ------------------ Forward ------------------
            for (int j = 0; j < hidden_dim; j++) {
                Z1[j] = b1[j];
                for (int k = 0; k < input_dim; k++)
                    Z1[j] += X[n][k] * W1[k][j];
                A1[j] = sigmoid(Z1[j]);
            }

            float Z2 = b2;
            for (int j = 0; j < hidden_dim; j++)
                Z2 += A1[j] * W2[j];

            float A2 = sigmoid(Z2);

            // Loss
            float error = y[n] - A2;
            total_loss += error * error;

            // ------------------ Backward ------------------
            float dZ2 = error * sigmoid_derivative(A2);

            float dW2[hidden_dim];
            float dA1[hidden_dim];
            float dZ1[hidden_dim];
            float dW1[input_dim][hidden_dim];

            for (int j = 0; j < hidden_dim; j++) {
                dW2[j] = A1[j] * dZ2;
                dA1[j] = dZ2 * W2[j];
                dZ1[j] = dA1[j] * sigmoid_derivative(A1[j]);
            }

            for (int k = 0; k < input_dim; k++)
                for (int j = 0; j < hidden_dim; j++)
                    dW1[k][j] = X[n][k] * dZ1[j];

            // ------------------ Update ------------------
            //Updates weights with gradient descent
            for (int j = 0; j < hidden_dim; j++)
                W2[j] += lr * dW2[j];

            b2 += lr * dZ2;

            for (int k = 0; k < input_dim; k++)
                for (int j = 0; j < hidden_dim; j++)
                    W1[k][j] += lr * dW1[k][j];

            for (int j = 0; j < hidden_dim; j++)
                b1[j] += lr * dZ1[j];
        }

        printf("Epoch %d   Loss = %f\n", epoch, total_loss / num_samples);
    }

    double end = omp_get_wtime();
    printf("\nSerial Training Time: %f seconds\n", end - start);

    return 0;
}
