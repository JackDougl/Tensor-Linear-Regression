#include "TensorAlgebra.c"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

double MSE(Tensor y, Tensor yHat) {
    if(y.shape[0] != yHat.shape[0]) {
        return -1;
    }
    double error = 0;
    for(int i = 0; i < y.shape[0]; i++) {
        error += (y.data[i]-yHat.data[i])*(y.data[i]-yHat.data[i]);
    }
    return error/(2*y.shape[0]);
}

double train(Tensor X, Tensor y, double alpha, int epochs) {
    Tensor w = createTensor((int[]){X.shape[1]}, 1);
    for(int i = 0; i < w.shape[0]; i++) {
        w.data[i] = (double)rand() / (double)RAND_MAX;
    }
    Tensor X_T = createTensor(X.shape, X.dimensions);
    transpose(X, &X_T);

    Tensor predictions = createTensor((int[]){y.shape[0]}, 1);
    Tensor error = createTensor((int[]){y.shape[0]}, 1);
    Tensor gradient = createTensor((int[]){w.shape[0]}, 1);
    Tensor delta = createTensor((int[]){w.shape[0]}, 1);

    for(int e = 0; e < epochs; e++) {
        tensorContraction(X, 1, w, 0, &predictions);
        if(e % 10 == 0) {
            printf("after %d epochs: \n", e);
            printTensor(predictions);
            double mse = MSE(y, predictions);
            printf("mean squared error: %f\n", mse);
        }
        tensorSub(y, predictions, &error);
        tensorContraction(X_T, 1, error, 0, &gradient);
        scalarMul(gradient, 1.0/X.shape[0], &gradient);
        scalarMul(gradient, alpha, &delta);
        tensorAdd(w, delta, &w);
    }

    double finalMSE = MSE(y, predictions);
    printf("after %d epochs: \n", epochs);
    printTensor(predictions);
    printf("mean squared error: %f\n", finalMSE);

    freeTensor(&X_T);
    freeTensor(&w);
    freeTensor(&predictions);
    freeTensor(&error);
    freeTensor(&gradient);
    freeTensor(&delta);

    return finalMSE;
}

int main() {
    double alpha = 0.01;
    int epochs = 100;
    srand(time(NULL));
    double xArr[4][4] = {{1.0, 2.0, 3.0, 1.0}, {4.0, 5.0, 6.0, 1.0}, {7.0, 8.0, 9.0, 1.0}, {10.0, 11.0, 12.0, 1.0}};
    Tensor X = createTensor((int[]){4, 4}, 2);
    Tensor y = createTensor((int[]){4}, 1);
    double yArr[4] = {4.2, 6.1, 2.5, 3.0};
    memcpy(y.data, yArr, sizeof(yArr));
    memcpy(X.data, xArr, sizeof(xArr));
    double mse = train(X, y, alpha, epochs);

    freeTensor(&X);
    freeTensor(&y);

    return 0;
}