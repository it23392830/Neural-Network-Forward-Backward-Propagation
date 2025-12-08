#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

// Sigmoid activation
float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

float sigmoid_derivative(float x) {
    return x * (1.0f - x);
}

int main(int argc, char* argv[]) {

    // =========================
    // MPI SETUP
    // =========================
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Neural network hyperparameters
    int input_dim = 4;
    int hidden_dim = 4;
    int output_dim = 1;
    int num_samples = 10000;   // total dataset
    int epochs = 50;
    float lr = 0.1f;

    double start_time, end_time;

    // Calculate local data size
    int local_N = num_samples / size;

    // =========================
    // Memory allocation
    // =========================
    float (*X_local)[4] = malloc(local_N * sizeof(*X_local));
    float *y_local = malloc(local_N * sizeof(float));

    float W1[4][4], W2[4], b1[4], b2;

    // Rank 0 generates dataset + initializes weights
    if (rank == 0) {
        float (*X)[4] = malloc(num_samples * sizeof(*X));
        float *y = malloc(num_samples * sizeof(float));

        // ====== Generate synthetic dataset ======
        for (int i = 0; i < num_samples; i++) {
            float sum = 0;
            for (int j = 0; j < input_dim; j++) {
                X[i][j] = (float)rand() / RAND_MAX;
                sum += X[i][j];
            }
            y[i] = (sum > (input_dim / 2.0f)) ? 1.0f : 0.0f;
        }

        // ====== Initialize weights ======
        for (int i = 0; i < input_dim; i++)
            for (int j = 0; j < hidden_dim; j++)
                W1[i][j] = ((float)rand()/RAND_MAX) - 0.5f;

        for (int j = 0; j < hidden_dim; j++)
            b1[j] = ((float)rand()/RAND_MAX) - 0.5f;

        for (int j = 0; j < hidden_dim; j++)
            W2[j] = ((float)rand()/RAND_MAX) - 0.5f;

        b2 = 0.1f;

        // Scatter the data to all ranks
        MPI_Scatter(X, local_N * 4, MPI_FLOAT, X_local, local_N * 4, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Scatter(y, local_N, MPI_FLOAT, y_local, local_N, MPI_FLOAT, 0, MPI_COMM_WORLD);
//MPI distributes slices of the full dataset:
//Rank 0 sends
//All ranks receive their portion (X_local, y_local)
        free(X);
        free(y);
    } else {
        // Other ranks receive scattered data
        MPI_Scatter(NULL, 0, MPI_FLOAT, X_local, local_N * 4, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Scatter(NULL, 0, MPI_FLOAT, y_local, local_N, MPI_FLOAT, 0, MPI_COMM_WORLD);
    }

    // Broadcast weights to all processes
    MPI_Bcast(W1, 16, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(W2, 4, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(b1, 4, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&b2, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);

    start_time = MPI_Wtime();

    // =========================
    // TRAINING LOOP
    // =========================
    for (int epoch = 0; epoch < epochs; epoch++) {

        // Local gradients
        float dW1_local[4][4] = {0};
        float dW2_local[4] = {0};
        float db1_local[4] = {0};
        float db2_local = 0;

        float local_loss = 0;

        for (int n = 0; n < local_N; n++) {

            float Z1[4], A1[4];

            // Forward pass
            for (int j = 0; j < hidden_dim; j++) {
                Z1[j] = b1[j];
                for (int k = 0; k < input_dim; k++)
                    Z1[j] += X_local[n][k] * W1[k][j];
                A1[j] = sigmoid(Z1[j]); //Each process:
//Computes forward propagation only for its own samples
//No communication needed here
            }

            float Z2 = b2;
            for (int j = 0; j < hidden_dim; j++)
                Z2 += A1[j] * W2[j];

            float A2 = sigmoid(Z2);

            float error = y_local[n] - A2;
            local_loss += error * error;

            // Backward pass
            float dZ2 = error * sigmoid_derivative(A2);

            for (int j = 0; j < hidden_dim; j++) {
                dW2_local[j] += A1[j] * dZ2;
                db1_local[j] += (dZ2 * W2[j]) * sigmoid_derivative(A1[j]);
            }
            db2_local += dZ2;

            for (int k = 0; k < input_dim; k++)
                for (int j = 0; j < hidden_dim; j++)
                    dW1_local[k][j] += X_local[n][k] * db1_local[j];
        }

        // Global gradients
        float dW1_global[4][4], dW2_global[4], db1_global[4], db2_global;

        MPI_Allreduce(dW1_local, dW1_global, 16, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(dW2_local, dW2_global, 4, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(db1_local, db1_global, 4, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&db2_local, &db2_global, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        //All processes share and sum their gradients
//Every process gets the globally averaged gradient
//Ensures all processes update weights identically

        //ALLREDUCE - Combines local gradients, Distributes the results to everyone, No need for rank 0 to redistribute

        // Update weights (all ranks perform update)
        for (int i = 0; i < input_dim; i++)
            for (int j = 0; j < hidden_dim; j++)
                W1[i][j] += lr * dW1_global[i][j];

        for (int j = 0; j < hidden_dim; j++)
            W2[j] += lr * dW2_global[j];

        for (int j = 0; j < hidden_dim; j++)
            b1[j] += lr * db1_global[j];

        b2 += lr * db2_global;

        // Reduce loss and print from rank 0
        float global_loss = 0;
        MPI_Reduce(&local_loss, &global_loss, 1, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);//Combines loss from all processes

        if (rank == 0)
            printf("Epoch %d | Loss = %f\n", epoch, global_loss / num_samples);
    }

    end_time = MPI_Wtime();

    if (rank == 0)
        printf("\nMPI Training Time (%d processes): %f seconds\n", size, end_time - start_time);

    MPI_Finalize();
    return 0;
}
