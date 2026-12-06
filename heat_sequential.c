#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
// this program simulates heat transfer in a 2D grid using a sequential approach
int main(int argc, char *argv[]) {
    // check for correct number of arguments
    if (argc != 3) {
        printf("Usage: %s <grid_size> <iterations>\n", argv[0]);
        return 1;
    }

    int N = atoi(argv[1]);
    int steps = atoi(argv[2]);
    // check for valid grid size and number of iterations
    if (N < 3 || steps < 1) {
        printf("Grid size must be >= 3 and iterations must be >= 1.\n");
        return 1;
    }

    size_t cells = (size_t)N * N;
    double *current = calloc(cells, sizeof(double));
    double *next = calloc(cells, sizeof(double));
    // check for successful memory allocation
    if (!current || !next) {
        fprintf(stderr, "Could not allocate grids.\n");
        free(current);
        free(next);
        return 1;
    }
    // set the initial heat source in the center of the grid
    current[(N / 2) * N + (N / 2)] = 100.0;
    double start = omp_get_wtime();
    // perform the heat transfer simulation for the number of iterations
    for (int step = 0; step < steps; step++) {
        for (int i = 1; i < N - 1; i++) {
            for (int j = 1; j < N - 1; j++) {
                size_t idx = (size_t)i * N + j;
                // update the temperature of the current cell based on the average of the surronding cells
                next[idx] = current[idx] + 0.2 * (
                    current[idx - N] + current[idx + N] +
                    current[idx - 1] + current[idx + 1] -
                    4.0 * current[idx]);
            }
        }
        // swap the current and next grids for the next iteration
        double *temp = current;
        current = next;
        next = temp;
    }

    // calculate the elapsed time and the checksum of the final grid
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
