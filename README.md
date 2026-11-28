# Experiment 6: CUDA Memory Optimization

[![CUDA](https://img.shields.io/badge/CUDA-13.4-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![GPU](https://img.shields.io/badge/GPU-RTX%205060%20Ti-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Language](https://img.shields.io/badge/Language-C%2B%2B-00599C?logo=cplusplus&logoColor=white)](https://isocpp.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%2011-0078D4?logo=windows&logoColor=white)](https://www.microsoft.com/windows)

## Overview

This experiment explores CUDA memory optimization techniques and their impact on GPU performance.

The main objective is to understand how memory access patterns affect GPU execution and how **coalesced global memory access and shared memory** can improve performance.

The experiment implements and compares:

1. **Naive Matrix Transpose** – Uses uncoalesced global memory accesses.
2. **Optimized Matrix Transpose** – Uses shared memory tiling and coalesced global memory accesses.
3. **Naive Matrix Multiplication** – Performs matrix multiplication on the GPU.

All GPU results are verified against CPU reference implementations to ensure correctness.

## Objectives

- Understand CUDA global memory access patterns.
- Study the difference between coalesced and uncoalesced memory accesses.
- Implement shared memory tiling for matrix transpose.
- Understand shared memory bank conflicts and padding.
- Measure GPU execution time using CUDA events.
- Compare the performance of different CUDA implementations.

## Hardware and Software Requirements

| Component | Configuration |
|---|---|
| Operating System | Windows 11 |
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU Memory | 16 GB |
| CUDA Toolkit | 13.4 |
| CUDA Architecture | Compute Capability 12.0 (`sm_120`) |
| Compiler | NVIDIA NVCC |
| Host Compiler | Microsoft Visual C++ 2022 |

## Implementation Details

### 1. Naive Matrix Transpose

The naive transpose reads and writes matrix elements directly from global memory.

Although the input reads are coalesced, the output writes are uncoalesced. This results in inefficient memory transactions.

### 2. Optimized Matrix Transpose Using Shared Memory

The optimized implementation uses a shared memory tile to improve memory access efficiency.

**Optimization techniques:**

- Loads matrix elements from global memory in a coalesced manner.
- Stores elements temporarily in shared memory.
- Synchronizes threads using `__syncthreads()`.
- Reads the transposed tile and writes it back to global memory in a coalesced manner.
- Uses padding to reduce shared memory bank conflicts.

The shared memory tile is declared as:

```cpp
__shared__ float tile[32][33];
```

The extra column (`33` instead of `32`) helps avoid bank conflicts during transposed shared memory access.

### 3. Naive Matrix Multiplication

A basic CUDA matrix multiplication kernel is implemented to multiply two matrices.

Each GPU thread calculates one output matrix element by performing the required multiplication and accumulation operations.

## Architecture and Execution Flow

```mermaid
flowchart TD
    A["Initialize Input Matrices"] --> B["Copy Data to GPU"]
    B --> C["CUDA Kernel Execution"]
    C --> D["Naive Matrix Transpose"]
    C --> E["Optimized Matrix Transpose"]
    C --> F["Naive Matrix Multiplication"]
    D --> G["Copy Results to CPU"]
    E --> G
    F --> G
    G --> H["CPU Reference Calculation"]
    H --> I["Correctness Verification"]
    I --> J["Performance Comparison"]
```

## Experimental Configuration

| Operation | Matrix Size |
|---|---:|
| Matrix Transpose | 4096 × 4096 |
| Matrix Multiplication | 1024 × 1024 |
| Shared Memory Tile | 32 × 33 |

## Results and Performance Analysis

The experiment was executed three times to observe performance consistency.

### Matrix Transpose Performance

| Execution | Naive (ms) | Optimized (ms) | Speedup |
|---|---:|---:|---:|
| Run 1 | 0.793 | 0.411 | 1.93× |
| Run 2 | 0.792 | 0.414 | 1.91× |
| Run 3 | 0.812 | 0.413 | 1.97× |
| **Average** | **0.799** | **0.413** | **1.94×** |

### Average Performance Comparison

| Metric | Result |
|---|---:|
| Average Naive Transpose Time | 0.799 ms |
| Average Optimized Transpose Time | 0.413 ms |
| Average Speedup | 1.94× |
| Naive Matrix Multiplication Time | 1.411 ms |
| Optimized Transpose Bandwidth | Approximately 325.1 GB/s |

### Performance Observation

The optimized transpose achieved approximately **1.94× speedup** compared with the naive implementation.

This improvement is achieved by:

- Reducing inefficient uncoalesced global memory accesses.
- Using shared memory as an intermediate storage area.
- Improving memory access patterns through tiling.
- Reducing shared memory bank conflicts using padding.

All three executions passed correctness verification.

## Screenshots

### 1. CUDA Environment and GPU Configuration

![CUDA Environment](screenshots/01_cuda_environment.png)

### 2. Compilation Success

![Compilation Success](screenshots/02_compilation_success.png)

### 3. Execution – Run 1

![Execution Run 1](screenshots/03_execution_run1.png)

### 4. Execution – Run 2

![Execution Run 2](screenshots/04_execution_run2.png)

### 5. Execution – Run 3

![Execution Run 3](screenshots/05_execution_run3.png)

## How to Compile and Run

Open the Visual Studio 2022 x64 Native Tools Command Prompt or a terminal with the MSVC compiler environment configured.

Navigate to the project directory:

```cmd
cd /d C:\Users\Admin\Documents\Experiment6_CUDA_Memory_Optimization
```

Compile using NVCC:

```cmd
nvcc -O2 -gencode=arch=compute_120,code=sm_120 exp6.cu -o exp6.exe
```

Run the executable:

```cmd
exp6.exe
```

## Conclusion

This experiment demonstrates that GPU performance depends not only on parallel computation but also on efficient memory access.

The naive matrix transpose suffers from uncoalesced memory accesses, whereas the optimized implementation uses shared memory tiling, coalesced accesses, and padding to improve performance.

The optimized matrix transpose achieved an average speedup of approximately **1.94×**, while maintaining correct results across all three executions.

The experiment highlights the importance of memory optimization in developing high-performance CUDA applications.

---

**Author:** Vikitha22  
**Repository:** [PGC-EXP6-CUDA-Memory-Optimization](https://github.com/Vikitha22/PGC-EXP6-CUDA-Memory-Optimization)
