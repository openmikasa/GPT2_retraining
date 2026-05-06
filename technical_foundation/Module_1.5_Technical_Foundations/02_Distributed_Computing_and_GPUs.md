# Module 1.5.2: Distributed Computing & GPUs

**Duration:** 60 minutes | **Prerequisites:** Module 1.5.1

---

## Core Concepts

> These are the load-bearing ideas you MUST internalize before understanding DiLoCo, PCCL, and decentralized training:

- **Bandwidth is pipe width; latency is time-to-first-drop.** High bandwidth lets you move large volumes of data. Low latency lets you start moving data quickly. Distributed training needs both, but gets neither over the internet.
- **GPUs are memory-bandwidth machines.** Modern AI accelerators spend most of their time waiting for data to arrive from memory, not computing. HBM exists specifically to feed the tensor cores fast enough.
- **Data parallelism requires gradient synchronization.** Every GPU processes different data but must end up with identical weights. This forces an all-reduce operation after every training step.
- **All-reduce is the scalability killer.** The ring all-reduce algorithm requires 2(N-1) sequential communication steps for N GPUs. At 512 GPUs, that's 1,022 steps where any delay cascades to everyone.
- **Datacenter interconnects are 400x faster and 50,000x lower latency than the internet.** InfiniBand operates at 400 Gb/s with sub-microsecond latency. Consumer internet operates at ~1 Gb/s with 10-100 ms latency. This gap makes traditional distributed training impossible over the public internet.

---

## Section 1: Bandwidth vs. Latency

> **The Water Pipe Analogy:** Bandwidth is the diameter of your water pipe—how much water can flow per second when the pipe is full. Latency is how long you wait after turning on the faucet before water starts coming out.

### Definitions

**Bandwidth** measures **data throughput**: how many bytes per second can flow through a connection once the transfer is running. A 100 Gb/s InfiniBand link can move 12.5 GB every second at full utilization.

**Latency** measures **time-to-first-byte**: how many seconds (or microseconds) between sending a request and receiving the first response. InfiniBand latency is under 1 microsecond. Internet latency is 10-100 milliseconds.

### Why Both Matter for Distributed Training

| Scenario | Bandwidth Requirement | Latency Requirement |
|----------|----------------------|---------------------|
| Streaming large gradient tensors | High (140 GB for 70B model) | Moderate |
| Ring all-reduce coordination | Moderate | **Critical** (1,022 sequential steps) |
| Checkpoint uploads | High | Low |
| Heartbeat/health checks | Low | Moderate |

**High bandwidth + high latency** works well for bulk transfers. Imagine a cargo ship: massive capacity, but days to arrive. Good for uploading model checkpoints.

**Low latency + low bandwidth** works well for rapid coordination. Imagine a phone call: instant response, but you can't ship furniture through it. Good for distributed locking.

**Ring all-reduce needs both.** Each of the 1,022 sequential steps in a 512-GPU ring requires sending a chunk of data and waiting for acknowledgment before proceeding. High latency means each step takes longer. Low bandwidth means each chunk takes longer to transmit. The total time is roughly:

```
Total time = (N-1) × chunk_size / bandwidth + (N-1) × latency × 2
```

For internet connections, both terms explode.

---

## Section 2: GPU Architecture Fundamentals

Modern AI training runs on specialized hardware. Understanding GPU architecture explains why communication bottlenecks matter.

### Key Components

**Tensor Cores** are specialized matrix multiplication units. NVIDIA introduced them with the Volta architecture. They perform mixed-precision matrix multiply-accumulate operations in a single clock cycle. An H100 contains 528 tensor cores, each capable of 4×4 matrix operations.

**HBM (High Bandwidth Memory)** is vertically stacked DRAM directly bonded to the GPU die. Traditional GDDR memory sits on the circuit board, creating physical distance and bandwidth limitations. HBM eliminates this bottleneck by stacking memory chips and connecting them with thousands of microscopic wires called through-silicon vias (TSVs).

**Memory bandwidth** determines how fast the GPU can read/write its own memory. This is the single most important spec for transformer training because attention mechanisms are memory-bound, not compute-bound.

### NVIDIA GPU Specifications

| GPU Model | HBM Capacity | Memory Bandwidth | FP16 TFLOPS | Tensor Core Architecture |
|-----------|--------------|------------------|-------------|-------------------------|
| A100 SXM | 80 GB HBM2e | 2.0 TB/s | 312 | 3rd gen (Ampere) |
| H100 SXM | 80 GB HBM3 | 3.35 TB/s | 989 | 4th gen (Hopper) |
| H200 | 141 GB HBM3e | 4.8 TB/s | 989 | 4th gen (Hopper) |
| B200 | 192 GB HBM3e | 8.0 TB/s | 2,250 | 5th gen (Blackwell) |

### Compute-Bound vs. Memory-Bound

**Compute-bound** operations are limited by how fast the tensor cores can multiply matrices. Fully-connected layers with large batch sizes are typically compute-bound.

**Memory-bound** operations are limited by how fast data can be loaded from HBM. Attention mechanisms, layer normalization, and small batch sizes are typically memory-bound.

The **arithmetic intensity** (FLOPS per byte loaded) determines which regime you're in:

```
Arithmetic Intensity = FLOPS performed / Bytes transferred

H100 breakeven point: 989 TFLOPS / 3.35 TB/s = 295 FLOPS/byte

If your operation has < 295 FLOPS/byte → Memory-bound
If your operation has > 295 FLOPS/byte → Compute-bound
```

Transformer attention computes O(n²) attention scores but loads O(n) vectors, giving low arithmetic intensity and making it memory-bound. This is why FlashAttention (which optimizes memory access patterns) delivers such large speedups.

---

## Section 3: Data Parallelism

> **The Photocopier Analogy:** Imagine you have 4 photocopiers and 400 pages to copy. You give 100 pages to each copier. They all work simultaneously. When done, you collect and merge the results.

### The Basic Idea

Data parallelism is the simplest distributed training strategy:

1. **Replicate** the entire model on each of N GPUs
2. **Partition** the training data into N shards
3. **Compute** forward/backward pass independently on each GPU
4. **Synchronize** gradients across all GPUs
5. **Update** weights identically on every GPU

After step 5, all GPUs have identical model weights. This is essential—if weights diverge, the model becomes inconsistent.

### Scaling Properties

The **global batch size** scales linearly with GPU count:

```
global_batch_size = local_batch_size × N_gpus

Example:
- Local batch size: 32 samples
- GPUs: 256
- Global batch size: 8,192 samples per step
```

Large batch training requires careful learning rate scaling. The linear scaling rule suggests:

```
effective_lr = base_lr × (global_batch_size / reference_batch_size)
```

With warmup to avoid early instability.

### Data Parallelism Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         DATA PARALLELISM                                 │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │    GPU 0     │  │    GPU 1     │  │    GPU 2     │  │    GPU 3     │ │
│  │              │  │              │  │              │  │              │ │
│  │ Full Model   │  │ Full Model   │  │ Full Model   │  │ Full Model   │ │
│  │    Copy      │  │    Copy      │  │    Copy      │  │    Copy      │ │
│  │              │  │              │  │              │  │              │ │
│  │ Data Batch 0 │  │ Data Batch 1 │  │ Data Batch 2 │  │ Data Batch 3 │ │
│  │      ↓       │  │      ↓       │  │      ↓       │  │      ↓       │ │
│  │ Gradients 0  │  │ Gradients 1  │  │ Gradients 2  │  │ Gradients 3  │ │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘ │
│         │                 │                 │                 │          │
│         └────────┬────────┴────────┬────────┴────────┬────────┘         │
│                  │                 │                 │                   │
│                  ▼                 ▼                 ▼                   │
│         ┌────────────────────────────────────────────────────┐          │
│         │              ALL-REDUCE OPERATION                   │          │
│         │                                                     │          │
│         │   Average(Gradients 0, 1, 2, 3) → Same gradient     │          │
│         │   on all GPUs                                       │          │
│         └────────────────────────────────────────────────────┘          │
│                                    │                                     │
│                                    ▼                                     │
│                  All GPUs apply identical weight update                  │
│                  All GPUs have identical weights                         │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Section 4: The All-Reduce Operation

> **Core Concept:** All-reduce is the mathematical heart of distributed training. Understanding it deeply is essential for understanding why traditional training fails over the internet—and how DiLoCo solves it.

### What All-Reduce Does

All-reduce combines two operations:

1. **Reduce**: Combine values from all nodes into a single result (sum, average, etc.)
2. **Broadcast**: Distribute that result back to every node

After all-reduce, every GPU has the same averaged gradient tensor. This enables the next weight update to be identical everywhere.

### Communication Volume

For a model with P parameters and N GPUs using dtype_size bytes per parameter:

```
Data per all-reduce = 2 × P × dtype_size × (N-1)/N

≈ 2 × P × dtype_size  (for large N)
```

The factor of 2 comes from the two-phase algorithm (reduce + gather).

**Concrete Examples:**

| Model Size | Dtype | Gradient Size | Per-Step Communication |
|------------|-------|---------------|----------------------|
| 1B params | bf16 (2 bytes) | 2 GB | ~4 GB |
| 7B params | bf16 (2 bytes) | 14 GB | ~28 GB |
| 70B params | bf16 (2 bytes) | 140 GB | ~280 GB |
| 405B params | bf16 (2 bytes) | 810 GB | ~1.6 TB |

For a 70B model training at 10 steps per minute, you're moving **2.8 TB per minute** through the network—continuously, for weeks.

---

## Section 5: Ring All-Reduce Algorithm

Ring all-reduce is the standard algorithm for gradient synchronization. It's bandwidth-optimal but latency-sensitive.

### Phase 1: Scatter-Reduce

```
Initial state: Each GPU has its own gradient tensor, divided into N chunks

GPU 0: [A0, B0, C0, D0]   ← chunk A from GPU 0, chunk B from GPU 0, etc.
GPU 1: [A1, B1, C1, D1]
GPU 2: [A2, B2, C2, D2]
GPU 3: [A3, B3, C3, D3]

Step 1: Each GPU sends one chunk clockwise, receives one chunk, ADDS them
        GPU 0 sends A0 → GPU 1, receives D3 from GPU 3
        GPU 0 now has: [A0, B0, C0, D0+D3]

Step 2: Continue around the ring
        After N-1 steps, each GPU has the complete SUM of one chunk

GPU 0: [A0, B0, C0, SUM_D]
GPU 1: [SUM_A, B1, C1, D1]
GPU 2: [A2, SUM_B, C2, D2]
GPU 3: [A3, B3, SUM_C, D3]
```

### Phase 2: All-Gather

```
Step 1: Each GPU sends its complete chunk clockwise
        GPU 0 sends SUM_D → GPU 1, receives SUM_C from GPU 3

Step 2: Continue around the ring
        After N-1 steps, every GPU has ALL complete chunks

Final state (all GPUs identical):
[SUM_A, SUM_B, SUM_C, SUM_D]
```

### Ring All-Reduce Topology

```
Phase 1: Scatter-Reduce (N-1 = 3 steps for 4 GPUs)

    ┌───────┐         ┌───────┐
    │ GPU 0 │────────▶│ GPU 1 │
    └───────┘         └───────┘
        ▲                 │
        │                 ▼
    ┌───────┐         ┌───────┐
    │ GPU 3 │◀────────│ GPU 2 │
    └───────┘         └───────┘

    Each arrow = send 1/N of gradient data
    Each receive = add to local chunk
    Total: (N-1) messages sent per GPU

Phase 2: All-Gather (N-1 = 3 steps for 4 GPUs)

    Same ring topology
    Each GPU sends its completed chunk
    Each receive = store (no addition)
    Total: (N-1) messages sent per GPU

Total communication per GPU: 2 × (N-1)/N × gradient_size
```

### Why Ring All-Reduce Is Latency-Sensitive

The algorithm requires **2(N-1) sequential steps**. Each step must complete before the next begins. No parallelization is possible.

| GPU Count | Sequential Steps | At 50ms latency per step |
|-----------|-----------------|-------------------------|
| 8 | 14 | 0.7 seconds |
| 64 | 126 | 6.3 seconds |
| 256 | 510 | 25.5 seconds |
| 512 | 1,022 | 51.1 seconds |
| 1,024 | 2,046 | 102.3 seconds |

At 512 GPUs over the internet, you'd wait nearly a minute just for the coordination overhead—**per training step**. A model requiring 1 million steps would take 1.9 years just in all-reduce time.

---

## Section 6: Why Communication Overhead Dominates

### Training Step Breakdown

A single training step consists of:

| Phase | Typical % of Time | Description |
|-------|-------------------|-------------|
| Forward pass | 25-33% | Compute predictions |
| Backward pass | 35-45% | Compute gradients |
| All-reduce | **30-50%** | Synchronize gradients |
| Weight update | 1-5% | Apply optimizer step |

When communication consumes 30-50% of training time, half your GPU investment sits idle waiting for network operations.

### Concrete Calculation: 70B Model Over InfiniBand

```
Gradient size: 70B × 2 bytes = 140 GB
Ring all-reduce volume: ~280 GB total
InfiniBand NDR bandwidth: 400 Gb/s = 50 GB/s

Transfer time: 280 GB / 50 GB/s = 5.6 seconds

Compare to compute:
- Forward pass: ~2 seconds
- Backward pass: ~3 seconds
- Total compute: ~5 seconds

Communication overhead: 5.6s / (5s + 5.6s) = 53%
```

Even with InfiniBand, communication dominates for large models.

### Concrete Calculation: 70B Model Over Internet

```
Gradient size: 140 GB
Consumer internet bandwidth: 1 Gb/s = 125 MB/s

Transfer time: 140,000 MB / 125 MB/s = 1,120 seconds = 18.7 minutes

Per training step. For 1 million steps: 35 years.
```

The math simply doesn't work over consumer internet.

---

## Section 7: Datacenter Interconnects vs. Internet

### The Connectivity Gap

| Connection Type | Bandwidth | Latency | Relative Speed |
|-----------------|-----------|---------|----------------|
| **NVLink 4.0** (within node) | 900 GB/s | ~100 ns | 7,200x internet |
| **InfiniBand NDR** (datacenter) | 400 Gb/s (50 GB/s) | <1 μs | 400x internet |
| **InfiniBand HDR** (datacenter) | 200 Gb/s (25 GB/s) | <1 μs | 200x internet |
| **100 GbE** (enterprise) | 100 Gb/s (12.5 GB/s) | ~10 μs | 100x internet |
| **10 GbE** (office) | 10 Gb/s (1.25 GB/s) | 10-100 μs | 10x internet |
| **Consumer internet** | 1 Gb/s (125 MB/s) | 10-100 ms | 1x (baseline) |

**The gaps are staggering:**

- **Bandwidth gap:** 400 Gb/s vs 1 Gb/s = **400x**
- **Latency gap:** <1 μs vs 50 ms = **50,000x**

### Why Traditional Training Assumes InfiniBand

All distributed training frameworks (NCCL, Gloo, MPI) were designed for datacenter environments. They assume:

- Sub-millisecond latency for coordination
- Hundreds of gigabits per second per node
- Predictable, stable network conditions
- No packet loss or jitter

The internet violates every assumption:

- 50-100 ms latency (10,000x worse)
- 1-4 Gb/s typical bandwidth (100x worse)
- Unpredictable congestion and routing
- Packet loss during peak hours

---

## Section 8: FSDP (Fully Sharded Data Parallel)

### The Memory Problem

Large models don't fit in single GPU memory:

| Model | Parameters | bf16 Weights | Optimizer States | Total Memory |
|-------|------------|--------------|------------------|--------------|
| LLaMA 7B | 7B | 14 GB | 28 GB | 42 GB |
| LLaMA 70B | 70B | 140 GB | 280 GB | 420 GB |
| GPT-4 class | 400B+ | 800 GB+ | 1.6 TB+ | 2.4 TB+ |

An H100 has 80 GB. A 70B model's optimizer states alone require 280 GB—more than 3 H100s.

### FSDP Solution: Shard Everything

**Fully Sharded Data Parallel** divides model parameters, gradients, and optimizer states across GPUs. Each GPU stores only 1/N of everything.

```
Without FSDP (standard data parallel):

GPU 0: [Full Model Copy] + [Full Optimizer States] + Data Batch 0
GPU 1: [Full Model Copy] + [Full Optimizer States] + Data Batch 1
GPU 2: [Full Model Copy] + [Full Optimizer States] + Data Batch 2
GPU 3: [Full Model Copy] + [Full Optimizer States] + Data Batch 3

Memory per GPU: Full model + full optimizer = 420 GB for 70B model (impossible)


With FSDP:

GPU 0: [Params 0-17B] + [Optimizer 0-17B] + Data Batch 0
GPU 1: [Params 17-35B] + [Optimizer 17-35B] + Data Batch 1
GPU 2: [Params 35-52B] + [Optimizer 35-52B] + Data Batch 2
GPU 3: [Params 52-70B] + [Optimizer 52-70B] + Data Batch 3

Memory per GPU: 1/4 of model + 1/4 of optimizer = 105 GB for 70B model (fits!)
```

### The FSDP Trade-off

FSDP trades **memory** for **communication**:

During forward/backward pass, each layer's full parameters must be gathered from all GPUs, used for computation, then discarded. This means:

```
FSDP communication per step = 3 × model_size (gather weights, gather grads, scatter updates)
```

Versus standard data parallel:

```
Standard communication per step = 2 × gradient_size (all-reduce only)
```

FSDP works because within a node, NVLink provides 900 GB/s. Between nodes, InfiniBand provides 50 GB/s. The communication overhead is acceptable.

Over the internet? FSDP is completely impractical. The constant all-gathers would take minutes per layer.

---

## Section 9: Model Parallelism (Tensor + Pipeline)

Beyond data parallelism, large model training uses two additional parallelism strategies.

### Tensor Parallelism

**Tensor parallelism** splits individual operations across GPUs. A single matrix multiplication is divided:

```
Standard matrix multiply: Y = X × W

Tensor parallel across 4 GPUs:
GPU 0: Y_0 = X × W_0   (W split column-wise)
GPU 1: Y_1 = X × W_1
GPU 2: Y_2 = X × W_2
GPU 3: Y_3 = X × W_3

Then: Y = [Y_0, Y_1, Y_2, Y_3]  (concatenate results)
```

**Requirements:** Tensor parallelism requires extremely low latency because GPUs must communicate within a single layer's forward pass. Only practical within a node over NVLink (900 GB/s, ~100 ns latency).

### Pipeline Parallelism

**Pipeline parallelism** splits layers across GPUs:

```
GPU 0: Layers 1-20    (receives input, sends activations)
GPU 1: Layers 21-40   (receives activations, sends activations)
GPU 2: Layers 41-60   (receives activations, sends activations)
GPU 3: Layers 61-80   (receives activations, produces output)
```

**The bubble problem:** GPUs sit idle waiting for activations from previous stages. Sophisticated scheduling (1F1B, interleaved) reduces but cannot eliminate this overhead.

**Requirements:** Pipeline parallelism tolerates higher latency than tensor parallelism but still requires datacenter-grade networking for efficiency.

### Why Neither Works Over Internet

Both tensor and pipeline parallelism require communication during the forward pass—not just between training steps. Over the internet:

- Tensor parallel: Every matmul would wait 50+ ms for results. A 96-layer transformer would add 9.6 seconds of latency per sample.
- Pipeline parallel: Each stage handoff adds 50+ ms. With 4 stages, that's 200+ ms per sample just in pipeline latency.

Model parallelism is fundamentally incompatible with internet-scale distribution.

---

## Section 10: Hard Numbers Reference Table

| Hardware/System | Specification | Context |
|-----------------|---------------|---------|
| **H100 SXM** | 80 GB HBM3, 3.35 TB/s, 989 TFLOPS FP16 | Current flagship training GPU |
| **H200** | 141 GB HBM3e, 4.8 TB/s, 989 TFLOPS | Memory-optimized variant |
| **A100 SXM** | 80 GB HBM2e, 2.0 TB/s, 312 TFLOPS | Previous generation |
| **NVLink 4.0** | 900 GB/s bidirectional | 8-GPU node internal |
| **InfiniBand NDR** | 400 Gb/s (50 GB/s) | Within datacenter |
| **InfiniBand HDR** | 200 Gb/s (25 GB/s) | Within datacenter |
| **Consumer internet** | ~1 Gb/s (125 MB/s) | Global connectivity |
| **Ring all-reduce steps** | 2(N-1) | For N GPUs |
| **512 GPU all-reduce** | 1,022 sequential steps | Per synchronization |
| **All-reduce volume** | 2 × P × dtype_size | Per synchronization |
| **Communication overhead** | 30-50% of training time | Traditional distributed |
| **FSDP memory reduction** | N× for N GPUs | Linear scaling |
| **Internet vs InfiniBand bandwidth** | 400× gap | Key constraint |
| **Internet vs InfiniBand latency** | 50,000× gap | Key constraint |

---

## Section 11: How This Connects to Prime Intellect

Every concept in this module explains why decentralized AI training seemed impossible—and why Prime Intellect's innovations matter.

### The Problem Summary

1. **All-reduce requires 1,022 sequential steps** for 512 GPUs
2. **Each step is latency-bound** (50 ms internet vs <1 μs InfiniBand = 50,000× worse)
3. **Total gradient volume is massive** (280 GB per step for 70B model)
4. **Internet bandwidth is 400× lower** than datacenter interconnects
5. **Result:** Traditional distributed training over internet takes 35+ years per model

### Prime Intellect's Solutions

**DiLoCo** (Module 2) addresses the frequency problem:
- Instead of syncing every step, sync every 100-500 steps
- Communication reduction: **400-500×**
- 35 years becomes 1-2 months

**PCCL** (Module 4) addresses the bandwidth and protocol problem:
- Custom communication library built for internet-grade networks
- Handles packet loss, jitter, and variable latency
- Optimized all-reduce for heterogeneous connections

**Quantization** (Module 5) addresses the data volume problem:
- int8 pseudo-gradient compression: **4× reduction**
- Combined with DiLoCo: **2,000× total communication reduction**

Understanding all-reduce, bandwidth, latency, and GPU architecture is essential. These aren't abstract concepts—they're the specific technical barriers that Prime Intellect's algorithms overcome.

---

## Summary

| Concept | Key Insight |
|---------|-------------|
| Bandwidth vs Latency | Both matter. All-reduce is especially latency-sensitive. |
| GPU Architecture | Training is memory-bandwidth limited, not compute limited. |
| Data Parallelism | Simple but requires gradient sync every step. |
| All-Reduce | 2(N-1) sequential steps. Scales poorly with GPU count. |
| Ring Algorithm | Bandwidth-optimal but latency kills it over internet. |
| Communication Overhead | 30-50% of training time even with InfiniBand. |
| Datacenter vs Internet | 400× bandwidth gap, 50,000× latency gap. |
| FSDP | Trades memory for communication. Internet-incompatible. |
| Model Parallelism | Requires sub-millisecond latency. Internet-incompatible. |

**The fundamental insight:** Traditional distributed training was designed for datacenter interconnects. The algorithms are mathematically sound but physically impossible over the internet. DiLoCo doesn't improve the algorithms—it changes the problem by reducing synchronization frequency by orders of magnitude.

---

*Module 1.5.2 Complete | Next: Module 1 - The Centralized Training Bottleneck*
