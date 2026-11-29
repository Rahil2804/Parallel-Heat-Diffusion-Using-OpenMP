#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

// Each time step reads current and writes next. Boundaries remain at 0.
void simulate_separate(double **current, double **next, int N, int steps) {
    double *a = *current, *b = *next;

    for (int step = 0; step < steps; step++) {
        #pragma omp parallel for schedule(runtime)
        for (int i = 1; i < N - 1; i++) {
            for (int j = 1; j < N - 1; j++) {
                size_t idx = (size_t)i * N + j;
                b[idx] = a[idx] + 0.2 * (
                    a[idx - N] + a[idx + N] +
                    a[idx - 1] + a[idx + 1] - 4.0 * a[idx]);
            }
        }
        // The parallel for has ended, so all threads finished before the swap.
        double *temp = a; a = b; b = temp;
    }
    *current = a;
    *next = b;
}

void simulate_continuous(double **current, double **next, int N, int steps) {
    double *a = *current, *b = *next;

    #pragma omp parallel shared(a, b)
    {
        for (int step = 0; step < steps; step++) {
            #pragma omp for schedule(runtime)
            for (int i = 1; i < N - 1; i++) {
                for (int j = 1; j < N - 1; j++) {
                    size_t idx = (size_t)i * N + j;
                    b[idx] = a[idx] + 0.2 * (
                        a[idx - N] + a[idx + N] +
                        a[idx - 1] + a[idx + 1] - 4.0 * a[idx]);
                }
            }
            // The omp for's implicit barrier finishes all grid updates.
            #pragma omp single
            {
                double *temp = a; a = b; b = temp;
            }
            // The single's implicit barrier finishes the swap before the next step.
        }
    }
    *current = a;
    *next = b;
}

// Optional verification: compute the same simulation sequentially, then
// compare every final cell against the parallel result.
int verify(double *result, int N, int steps) {
    size_t cells = (size_t)N * N;
    double *a = calloc(cells, sizeof(double));
    double *b = calloc(cells, sizeof(double));
    if (!a || !b) {
        fprintf(stderr, "Verification allocation failed.\n");
        free(a); free(b);
        return 0;
    }
    a[(N / 2) * N + (N / 2)] = 100.0;
    for (int step = 0; step < steps; step++) {
        for (int i = 1; i < N - 1; i++) {
            for (int j = 1; j < N - 1; j++) {
                size_t idx = (size_t)i * N + j;
                b[idx] = a[idx] + 0.2 * (
                    a[idx - N] + a[idx + N] +
                    a[idx - 1] + a[idx + 1] - 4.0 * a[idx]);
            }
        }
        double *temp = a; a = b; b = temp;
    }
    double max_difference = 0.0;
    for (size_t i = 0; i < cells; i++) {
        double difference = fabs(a[i] - result[i]);
        if (difference > max_difference) max_difference = difference;
    }
    int passed = max_difference < 1e-9;
    printf("Verification: %s | Maximum cell difference: %.12g\n",
           passed ? "PASS" : "FAIL", max_difference);
    free(a); free(b);
    return passed;
}

int main(int argc, char *argv[]) {
    if (argc != 6 && argc != 7) {
        printf("Usage: %s <grid_size> <iterations> <separate|continuous> <static|dynamic|guided> <threads> [verify]\n", argv[0]);
        return 1;
    }

    int N = atoi(argv[1]);
    int steps = atoi(argv[2]);
    int threads = atoi(argv[5]);
    if (N < 3 || steps < 1 || threads < 1) {
        fprintf(stderr, "Grid size must be >= 3; iterations and threads must be >= 1.\n");
        return 1;
    }
    if (strcmp(argv[3], "separate") && strcmp(argv[3], "continuous")) {
        fprintf(stderr, "Region must be separate or continuous.\n");
        return 1;
    }
    if (argc == 7 && strcmp(argv[6], "verify")) {
        fprintf(stderr, "The optional final argument must be verify.\n");
        return 1;
    }

    omp_sched_t schedule;
    int chunk = 1;
    if (!strcmp(argv[4], "static")) {
        schedule = omp_sched_static;
        chunk = 0; // OpenMP runtime chooses the default static chunking.
    } else if (!strcmp(argv[4], "dynamic")) {
        schedule = omp_sched_dynamic;
    } else if (!strcmp(argv[4], "guided")) {
        schedule = omp_sched_guided;
    } else {
        fprintf(stderr, "Schedule must be static, dynamic, or guided.\n");
        return 1;
    }

    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    omp_set_schedule(schedule, chunk);

    size_t cells = (size_t)N * N;
    double *current = calloc(cells, sizeof(double));
    double *next = calloc(cells, sizeof(double));
    if (!current || !next) {
        fprintf(stderr, "Could not allocate grids.\n");
        free(current); free(next);
        return 1;
    }
    current[(N / 2) * N + (N / 2)] = 100.0;

    double start = omp_get_wtime();
    if (!strcmp(argv[3], "separate")) {
        simulate_separate(&current, &next, N, steps);
    } else {
        simulate_continuous(&current, &next, N, steps);
    }
    double elapsed = omp_get_wtime() - start;

    double checksum = 0.0;
    for (size_t i = 0; i < cells; i++) checksum += current[i];
    printf("Mode: %s | Schedule: %s | Threads: %d\n", argv[3], argv[4], threads);
    printf("Grid: %d x %d | Iterations: %d\n", N, N, steps);
    printf("Time: %.6f seconds\n", elapsed);
    printf("Center temperature: %.12f\n", current[(N / 2) * N + (N / 2)]);
    printf("Temperature sum: %.12f\n", checksum);

    int passed = argc != 7 || verify(current, N, steps);
    free(current);
    free(next);
    return passed ? 0 : 1;
}
