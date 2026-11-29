#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main(int argc, char *argv[]) {
    if (argc != 3) {
        printf("Usage: %s <grid_size> <iterations>\n", argv[0]);
        return 1;
    }

    int N = atoi(argv[1]);
    int steps = atoi(argv[2]);
    if (N < 3 || steps < 1) {
        printf("Grid size must be >= 3 and iterations must be >= 1.\n");
        return 1;
    }

    size_t cells = (size_t)N * N;
    double *current = calloc(cells, sizeof(double));
    double *next = calloc(cells, sizeof(double));
    if (!current || !next) {
        fprintf(stderr, "Could not allocate grids.\n");
        free(current);
        free(next);
        return 1;
    }

    current[(N / 2) * N + (N / 2)] = 100.0;
    double start = omp_get_wtime();

    for (int step = 0; step < steps; step++) {
        for (int i = 1; i < N - 1; i++) {
            for (int j = 1; j < N - 1; j++) {
                size_t idx = (size_t)i * N + j;
                next[idx] = current[idx] + 0.2 * (
                    current[idx - N] + current[idx + N] +
                    current[idx - 1] + current[idx + 1] -
                    4.0 * current[idx]);
            }
        }
        double *temp = current;
        current = next;
        next = temp;
    }

    double elapsed = omp_get_wtime() - start;
    double checksum = 0.0;
    for (size_t i = 0; i < cells; i++) checksum += current[i];

    printf("Mode: sequential\n");
    printf("Grid: %d x %d | Iterations: %d\n", N, N, steps);
    printf("Time: %.6f seconds\n", elapsed);
    printf("Center temperature: %.12f\n", current[(N / 2) * N + (N / 2)]);
    printf("Temperature sum: %.12f\n", checksum);

    free(current);
    free(next);
    return 0;
}
