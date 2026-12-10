#include <stdio.h>
#include <stdlib.h>

typedef enum { false, true } bool;

typedef struct {
    double *data;
    int *shape;
    int dimensions;
} Tensor;

Tensor createTensor(int *shape, int dimensions) {
    Tensor t;
    int size = sizeof(double);
    for(int i = 0; i < dimensions; i++) {
        size *= shape[i];
    }
    t.data = (double *)malloc(size);

    t.shape = malloc(dimensions * sizeof(int));
    for (int i = 0; i < dimensions; i++) {
        t.shape[i] = shape[i];
    }
    t.dimensions = dimensions;

    return t;
}

int getFlatSize(Tensor t) {
    int flatSize = 1;
    for(int i = 0; i < t.dimensions; i++) {
        flatSize *= t.shape[i];
    }
    return flatSize;
}

void freeTensor(Tensor *t) {
    free(t->data);
    free(t->shape);
    t->dimensions = 0;
}

void printTensorRecursive(Tensor t, int dim, int *indices, int offset) {
    if (dim == t.dimensions) {
        printf("%f", t.data[offset]);
        return;
    }

    printf("[");

    int stride = 1;
    for (int j = dim + 1; j < t.dimensions; j++) {
        stride *= t.shape[j];
    }
    
    for (int i = 0; i < t.shape[dim]; i++) {
        indices[dim] = i;

        printTensorRecursive(t, dim + 1, indices, offset + i * stride);

        if (i < t.shape[dim] - 1) {
            printf(", ");
        }
    }
    printf("]");
    
    if (dim == 0) printf("\n");
}

void printTensor(Tensor t) {
    int *indices = (int *)malloc(t.dimensions * sizeof(int));
    printTensorRecursive(t, 0, indices, 0);
    free(indices);
}

void tensorAdd(Tensor t1, Tensor t2, Tensor *result) {
    if (t1.dimensions != t2.dimensions) {
        return;
    }

    for(int i = 0; i < t1.dimensions; i++) {
        if(t1.shape[i] != t2.shape[i]) {
            return;
        }
    }

    int flatSize = getFlatSize(t1);
    for(int i = 0; i < flatSize; i++) {
        result->data[i] = t1.data[i] + t2.data[i];
    }
}

void tensorSub(Tensor t1, Tensor t2, Tensor *result) {
    if (t1.dimensions != t2.dimensions) {
        return;
    }
    
    for(int i = 0; i < t1.dimensions; i++) {
        if(t1.shape[i] != t2.shape[i]) {
            return;
        }
    }

    int flatSize = getFlatSize(t1);
    for(int i = 0; i < flatSize; i++) {
        result->data[i] = t1.data[i] - t2.data[i];
    }
}

void scalarMul(Tensor t, double s, Tensor *result) {
    int flatSize = getFlatSize(t);

    for(int i = 0; i < flatSize; i++) {
        result->data[i] = t.data[i]*s;
    }
}

double tensorSum(Tensor t) {
    int flatSize = getFlatSize(t);

    double sum = 0;
    for(int i = 0; i < flatSize; i++) {
        sum += t.data[i];
    }
    return sum;
}

double tensorMean(Tensor t) {
    int flatSize = getFlatSize(t);

    double sum = 0;
    for(int i = 0; i < flatSize; i++) {
        sum += t.data[i];
    }
    return sum/flatSize;
}

void transpose(Tensor t, Tensor *result) {
    if (t.dimensions != 2) {
        return;
    }

    if(t.shape[0] != result->shape[1] || t.shape[1] != result->shape[0]) {
        return;
    }

    for(int i = 0; i < t.shape[0]; i++) {
        for(int j = 0; j < t.shape[1]; j++) {
            *((result->data + j * result->shape[1]) + i) = *((t.data + i * t.shape[1]) + j);
        }
    }
}

void tensorContraction(Tensor a, int axisA, Tensor b, int axisB, Tensor *result) {
    if (a.shape[axisA] != b.shape[axisB]) {
        return;
    }

    int contractSize = a.shape[axisA];
    int sizeA = getFlatSize(a);
    int sizeB = getFlatSize(b);
    int sizeResult = getFlatSize(*result);

    int *stridesA = (int *)malloc(a.dimensions * sizeof(int));
    int *stridesB = (int *)malloc(b.dimensions * sizeof(int));
    int *stridesR = (int *)malloc(result->dimensions * sizeof(int));

    stridesA[a.dimensions - 1] = 1;
    for (int i = a.dimensions - 2; i >= 0; i--) { 
        stridesA[i] = stridesA[i + 1] * a.shape[i + 1];
    }
    stridesB[b.dimensions - 1] = 1;
    for (int i = b.dimensions - 2; i >= 0; i--) {
        stridesB[i] = stridesB[i + 1] * b.shape[i + 1];
    }
    stridesR[result->dimensions - 1] = 1;
    for (int i = result->dimensions - 2; i >= 0; i--) {
        stridesR[i] = stridesR[i + 1] * result->shape[i + 1];
    }
    for (int i = 0; i < sizeResult; i++) {
        result->data[i] = 0.0;
    }
    for (int r = 0; r < sizeResult; r++) {
        int temp = r;
        int *idxR = (int *)malloc(result->dimensions * sizeof(int));
        for (int i = 0; i < result->dimensions; i++) {
            idxR[i] = temp / stridesR[i];
            temp %= stridesR[i];
        }

        int *idxA = (int *)malloc(a.dimensions * sizeof(int));
        int *idxB = (int *)malloc(b.dimensions * sizeof(int));

        int rPtr = 0;
        for (int i = 0; i < a.dimensions; i++) {
            if (i != axisA) idxA[i] = idxR[rPtr++];
        }
        for (int i = 0; i < b.dimensions; i++) {
            if (i != axisB) idxB[i] = idxR[rPtr++];
        }

        double sum = 0.0;
        for (int k = 0; k < contractSize; k++) {
            idxA[axisA] = k;
            idxB[axisB] = k;

            int offsetA = 0;
            for (int i = 0; i < a.dimensions; i++) {
                offsetA += idxA[i] * stridesA[i];
            }

            int offsetB = 0;
            for (int i = 0; i < b.dimensions; i++) {
                offsetB += idxB[i] * stridesB[i];
            }
            
            sum += a.data[offsetA] * b.data[offsetB];
        }

        result->data[r] = sum;

        free(idxR);
        free(idxA);
        free(idxB);
    }

    free(stridesA);
    free(stridesB);
    free(stridesR);
}