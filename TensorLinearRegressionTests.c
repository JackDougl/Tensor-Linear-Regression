#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "TensorAlgebra.c"

int main() {
    Tensor t = createTensor((int[]){2, 2, 3}, 3);
    double arr[2][2][3] = { {{1, 2, 3}, {4, 5, 6}}, {{7, 8, 9,}, {10, 11, 12}} };
    memcpy(t.data, arr, sizeof(arr));
    scalarMul(t, 2.5, &t);
    printTensor(t);
    printf("%f\n", tensorMean(t));

    double arr1[3][3] = { {1, 2, 3}, {4, 5, 6}, {7, 8, 9} };
    double arr2[3][2] = { {10, 11}, {12, 13}, {14, 15} };
    Tensor m1 = createTensor((int[]){3, 3}, 2);
    Tensor m2 = createTensor((int[]){3, 2}, 2);
    memcpy(m1.data, arr1, sizeof(arr1));
    memcpy(m2.data, arr2, sizeof(arr2));
    Tensor result1 = createTensor((int[]){3, 2}, 2);
    tensorContraction(m1, 1, m2, 0, &result1);
    printTensor(result1);
    dotProduct(m1, m2, &result1);
    printTensor(result1);

    double arr3[3] = {10, 11, 12};
    Tensor v1 = createTensor((int[]){3}, 1);
    memcpy(v1.data, arr3, sizeof(arr3));
    Tensor result2 = createTensor((int[]){3}, 1);
    dotProduct(m1, v1, &result2);
    printTensor(result2);
    tensorContraction(m1, 1, v1, 0, &result2);
    printTensor(result2);

    freeTensor(&v1);
    freeTensor(&result2);
    freeTensor(&m1);
    freeTensor(&m2);
    freeTensor(&result1);
    freeTensor(&t);
    return 0;
}