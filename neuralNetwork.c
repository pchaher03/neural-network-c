// Simple NN that can learn XOR

// 0 0 = 0
// 0 1 = 1
// 1 0 = 1
// 1 1 = 0

#include <stdlib.h>
#include <stdio.h>
#include <math.h>

double sigmoid(double x) {
    return
    1
    /
    (1 + exp(-x));
}

// IMPORTANT: derivative of sigmoid is Sigmoid(x) * (1 - Sigmoid(x))
// Takes the sigmoid OUTPUT
double dSigmoidFromOutput(double x) {
    return x * (1 - x);
}

double initWeights() {
    return (
        (double)rand() / (double)RAND_MAX
    );
}

void shuffle(int *array, size_t n) {
    if (n > 1) {
        size_t i;
        for (i = 0; i < n - 1; i++) {
            size_t j = i + rand() / (RAND_MAX / (n - i) + 1);
            int t = array[j];
            array[j] = array[i];
            array[i] = t;
        }
    } else {
        printf("Error in function `shuffle()`: n must be > 1\n");
    }
}

#define NUM_INPUTS 2
#define NUM_HIDDEN_NODES 2
#define NUM_OUTPUTS 1
#define NUM_TRAINING_SETS 4

int main() {
    const double learning_rate = 0.1f;

    double hidden_layer[NUM_HIDDEN_NODES];
    double output_layer[NUM_OUTPUTS];

    double hidden_layer_bias[NUM_HIDDEN_NODES];
    double output_layer_bias[NUM_OUTPUTS];

    double hidden_weights[NUM_INPUTS][NUM_HIDDEN_NODES];
    double output_weights[NUM_HIDDEN_NODES][NUM_OUTPUTS];

    double training_inputs[NUM_TRAINING_SETS][NUM_INPUTS] = {
        {0.0f, 0.0f},
        {1.0f, 0.0f},
        {0.0f, 1.0f},
        {1.0f, 1.0f}
    };

    double training_outputs[NUM_TRAINING_SETS][NUM_OUTPUTS] = {
        {0.0f}, {1.0f}, {1.0f}, {0.0f}
    };


    // Just filling the arrays with random weights (fixed number since not using time.h still)

    for (int i = 0; i < NUM_INPUTS; i++) {
        for (int j = 0; j < NUM_HIDDEN_NODES; j++) {
            hidden_weights[i][j] = initWeights();

        }
    }

    for (int i = 0; i < NUM_HIDDEN_NODES; i++) {
        for (int j = 0; j < NUM_OUTPUTS; j++) {
            output_weights[i][j] = initWeights();
        }
    }

    for (int i = 0; i < NUM_HIDDEN_NODES; i++) {
        hidden_layer_bias[i] = initWeights();
    }

    for (int i = 0; i < NUM_OUTPUTS; i++) {
        output_layer_bias[i] = initWeights();
    }

    int training_set_order[] = {0, 1, 2, 3};

    int number_of_epochs = 10000;

    // Train the neural network for a number of epochs

    for (int epoch = 0; epoch < number_of_epochs; epoch++) {
        shuffle(training_set_order, NUM_TRAINING_SETS);

        for (int x = 0; x < NUM_TRAINING_SETS; x++) {
            int i = training_set_order[x];

            // Forward pass

            // Compute hidden layer activation
            for (int j = 0; j < NUM_HIDDEN_NODES; j++) {
                double activation = hidden_layer_bias[j];

                for (int k = 0; k < NUM_INPUTS; k++) {
                    activation += training_inputs[i][k] * hidden_weights[k][j];
                }

                hidden_layer[j] = sigmoid(activation);

            }

            // Compute output layer activation
            for (int j = 0; j < NUM_OUTPUTS; j++) {
                double activation = output_layer_bias[j];

                for (int k = 0; k < NUM_HIDDEN_NODES; k++) {
                    activation += hidden_layer[k] * output_weights[k][j];
                }

                output_layer[j] = sigmoid(activation);
            }

            printf(
                "Epoch: %d Input: %g %g Expected: %g Predicted: %g\n",
                epoch, training_inputs[i][0], training_inputs[i][1],
                training_outputs[i][0], output_layer[0]
            );

            // Backprop

            // Compute change in output weights

            double delta_output[NUM_OUTPUTS];

            for (int j = 0; j < NUM_OUTPUTS; j++) {
                double error = training_outputs[i][j] - output_layer[j];
                delta_output[j] = error * dSigmoidFromOutput(output_layer[j]);
            }

            // Compute change in hidden weights
            double delta_hidden[NUM_HIDDEN_NODES];
            for (int j = 0; j < NUM_HIDDEN_NODES; j++) {
                double error = 0.0f;

                for (int k = 0; k < NUM_OUTPUTS; k++) {
                    error += delta_output[k] * output_weights[j][k];
                }

                delta_hidden[j] = error * dSigmoidFromOutput(hidden_layer[j]);
            }

            // Apply change in output weights
            for (int j = 0; j < NUM_OUTPUTS; j++) {
                output_layer_bias[j] += delta_output[j] * learning_rate;

                for (int k = 0; k < NUM_HIDDEN_NODES; k++) {
                    output_weights[k][j] += hidden_layer[k] * delta_output[j] * learning_rate;
                }
            }

            // Apply change in hidden weights
            for (int j = 0; j < NUM_HIDDEN_NODES; j++) {
                hidden_layer_bias[j] += delta_hidden[j] * learning_rate;

                for (int k = 0; k < NUM_INPUTS; k++) {
                    hidden_weights[k][j] += training_inputs[i][k] * delta_hidden[j] * learning_rate;
                }
            }


        }


    }

    printf("\nFinal Hidden Weights\n");
    for (int j = 0; j < NUM_HIDDEN_NODES; j++) {
        printf("[ ");
        for (int k = 0; k < NUM_INPUTS; k++) {
            printf("%f ", hidden_weights[k][j]);
        }
        printf("]\n");
    }

    printf("Final Hidden Biases\n[ ");
    for (int j = 0; j < NUM_HIDDEN_NODES; j++) {
        printf("%f ", hidden_layer_bias[j]);
    }
    printf("]\n");

    printf("Final Output Weights\n");
    for (int j = 0; j < NUM_OUTPUTS; j++) {
        printf("[ ");
        for (int k = 0; k < NUM_HIDDEN_NODES; k++) {
            printf("%f ", output_weights[k][j]);
        }
        printf("]\n");
    }

    printf("Final Output Biases\n[ ");
    for (int j = 0; j < NUM_OUTPUTS; j++) {
        printf("%f ", output_layer_bias[j]);
    }
    printf("]\n");


    return 0;
}
