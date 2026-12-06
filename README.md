# Performance Analysis of Parallel Heat Diffusion Using OpenMP

CSCI 4060U – Massively Parallel Programming  
Group members: Yoosuf Mohamed Kamal and Rahil Haque

## Overview

This project implements a 2D heat diffusion simulation in C and compares sequential execution with six OpenMP configurations. The parallel implementations use static, dynamic, and guided scheduling with either a separate parallel region for each iteration or a single parallel region for the entire simulation.

## Project Files

- `heat_sequential.c` – Sequential simulation and performance baseline.
- `heat_parallel.c` – Both parallel-region approaches, three scheduling strategies, and optional correctness verification.

## Requirements

- GCC with OpenMP support.
- A terminal (MSYS2 UCRT64 on Windows, or a compatible terminal on Linux).

## Compilation

Open a terminal in the directory containing both C files and run:

```bash
gcc heat_sequential.c -o heat_sequential -fopenmp -O2
gcc heat_parallel.c -o heat_parallel -fopenmp -O2 -lm
```

## Running the Sequential Version

```bash
./heat_sequential <grid_size> <iterations>
```

Example (1000 × 1000 grid, 500 iterations):

```bash
./heat_sequential 1000 500
```

## Running the Parallel Version

```bash
./heat_parallel <grid_size> <iterations> <region> <schedule> <threads> [verify]
```

| Argument | Description |
|---|---|
| `grid_size` | Width and height of the square grid (minimum 3). |
| `iterations` | Number of simulation iterations (minimum 1). |
| `region` | `separate` or `continuous`. |
| `schedule` | `static`, `dynamic`, or `guided`. |
| `threads` | Number of requested OpenMP threads (minimum 1). |
| `verify` | Optional argument to compare every final grid cell against a sequential reference. |

### Separate Parallel Regions

```bash
./heat_parallel 1000 500 separate static 4
./heat_parallel 1000 500 separate dynamic 4
./heat_parallel 1000 500 separate guided 4
```

### Single Continuous Parallel Region

```bash
./heat_parallel 1000 500 continuous static 4
./heat_parallel 1000 500 continuous dynamic 4
./heat_parallel 1000 500 continuous guided 4
```

## Correctness Verification

Add `verify` to the end of any parallel command to compare every cell in the final temperature grid against the sequential reference calculation. The program reports `PASS` if the maximum absolute cell difference is less than `1e-9`, otherwise `FAIL`.

To verify all six parallel configurations:

```bash
./heat_parallel 1000 500 separate static 4 verify
./heat_parallel 1000 500 separate dynamic 4 verify
./heat_parallel 1000 500 separate guided 4 verify
./heat_parallel 1000 500 continuous static 4 verify
./heat_parallel 1000 500 continuous dynamic 4 verify
./heat_parallel 1000 500 continuous guided 4 verify
```

All six configurations passed for this test in our experiments:

```text
Verification: PASS | Maximum cell difference: 0
```

Verification is performed outside the timed simulation.

## Thread Scalability Testing

To reproduce the thread scalability experiment using separate parallel regions and static scheduling:

```bash
./heat_parallel 1000 500 separate static 1
./heat_parallel 1000 500 separate static 2
./heat_parallel 1000 500 separate static 4
./heat_parallel 1000 500 separate static 8
```

## Program Output

Both programs display the execution time in seconds, final center temperature, and temperature sum. The parallel program also displays the selected region, scheduling strategy, and requested thread count. When enabled, verification prints its result and the maximum cell difference.

Speedup can be calculated by dividing the sequential execution time by the parallel execution time. Execution times may vary depending on hardware and system activity. For consistent comparisons, use the same machine, grid size, iteration count, and compiler optimization settings.
