---
title: "Memory Model"
description: "TiGrIS's three-region memory model: a compile-time execution schedule over caller-provided arenas allocated and compacted by the runtime."
sidebar:
  order: 330
slug: 0.17.0/architecture/memory-model
---

TiGrIS uses a three-region memory model designed for embedded devices with heterogeneous memory: small fast SRAM, large slow PSRAM, and read-only flash. The compiler fixes the operator schedule, stage and tile strategy, and activation-memory bounds. The runtime then assigns addresses from caller-provided fast and slow arenas with bounded placement, reset, and compaction. The core executor does not call a general-purpose heap allocator during inference; it can still report out-of-memory when either arena is too small.

Tensors that cross stage boundaries spill from the fast arena to the slow arena, normally PSRAM or another writable RAM region such as a second SRAM bank. Flash is read-only and cannot serve as spill storage.

## Memory regions

### SRAM (fast arena)

The primary working memory for inference. All activation tensors during op execution live here.

- A normal stage places each tensor at a fixed offset inside its scheduled working set, computed at stage entry from the tensor lifetimes in the plan.
- Tiled stages and chains bump-allocate: a pointer advances with alignment padding.
- Reset per stage or per tile iteration.
- Size picked by the compiler within one `-m` size (`-m 256K`), or set by the first of two (`-m 256K+8M`).
- An optional `fast_reserved` prefix at the start of the arena holds decompressed weight blocks and survives arena resets. With `-c lz4` the compiler reserves it out of the fast arena and plans activations in the rest.

### PSRAM (slow buffer)

Inter-stage tensor storage, needed by any multi-stage plan. Usually external PSRAM, present on targets like ESP32-S3 (2-16 MB depending on variant); any other writable RAM region works as well, including a part of the same SRAM.

- Persistent across stages. New tensors go into the largest free gap, which includes the space of tensors no later stage reads.
- Compacted only when no gap holds what the next stage stores: live tensors are then shifted down.
- Stage inputs are loaded from here into the fast arena. Stage outputs are spilled from the fast arena to here.
- Model inputs are placed here before inference, and model outputs remain here after inference completes, except in a plan that reads its inputs in place (see [Special tensors](#special-tensors)).
- Compaction keeps every tensor aligned to `TIGRIS_TENSOR_ALIGN`. A slow buffer whose base is not aligned leaves the bytes below its first aligned address unused.

### Flash (read-only, XIP)

The runtime reads uncompressed weights directly from the loaded plan buffer. Placing that buffer in memory-mapped flash keeps weights out of RAM. Compressed stage weight blocks are decompressed into the fast arena as each stage runs.

```bash
tigris compile model.onnx -m 256K -f 4M -o model.tgrs
```

The `-f` flag validates that the compiled plan (weights + metadata) fits within the flash budget.

### Executor working storage

Executor bookkeeping is not a tensor-memory region and is not included in the
compiled SRAM budget. New integrations provide one caller-owned
`tigris_executor_workspace_t` to `tigris_run_with_workspace()`. Its bounded
size is derived from the runtime's compile-time plan limits; query
`sizeof(tigris_executor_workspace_t)` or
`tigris_executor_workspace_size()` for the current build. Keep it in static,
global, or heap-backed storage unless its full size is intentionally included
in the task-stack budget. The compatibility `tigris_run()` entry point instead
uses one process-global, non-re-entrant workspace.

## Arena allocation

The fast arena is a contiguous block of SRAM. A normal stage gives tensors with disjoint lifetimes the same bytes, so nothing moves while it runs. Where no such placement is found, and in tiled stages and chains, the arena is bump-allocated:

```text
Arena layout:

Low addr                                 High addr
+-----------+----------+----------+--------------+
| reserved  | Tensor A | Tensor B | free space   |
| (weights) | (aligned)| (aligned)|              |
+-----------+----------+----------+--------------+
             ^                     ^
             arena_base            bump_ptr
```

- The bump pointer starts after `fast_reserved` and advances with each allocation.
- Each allocation is padded to `TIGRIS_TENSOR_ALIGN` bytes.
- On arena reset (between stages or tiles), the bump pointer rewinds to `arena_base`, but `fast_reserved` is preserved.

### OOM handling

For a normal stage without a placement, if an activation allocation exceeds the
remaining fast arena space:

1. **Compact**: Scan for tensors whose last consumer has run. Reclaim their space by shifting subsequent live tensors down. Retry the allocation.
2. **Overflow**: If compaction is insufficient, try the slow pool (PSRAM). A successful fallback incurs latency from slow memory access.

This is a bounded fallback, not a guarantee of success. Slow-arena exhaustion,
tiled or chain workspace exhaustion, compressed-weight workspace exhaustion,
and backend scratch failures are reported to the caller. The core runtime does
not fall back to an unbounded heap allocation.

## Tensor lifetime management

### Intra-stage (within a stage)

The executor derives each tensor's last consumer from the compiled operator
order. After that consumer executes, the tensor pointer is invalidated and its
arena range is free: a placed stage has already given it to later tensors, and
a bump-allocated one reclaims it during compaction.

### Inter-stage (between stages)

- **Stage outputs**: After a stage completes, tensors consumed by later stages are spilled (copied) to the slow buffer.
- **Stage inputs**: Before a stage executes, tensors produced by earlier stages are loaded from the slow buffer into the fast arena.
- The fast arena is reset between stages, so all intra-stage temporaries are reclaimed automatically.

### Special tensors

- **Model inputs**: Placed by `tigris_input_alloc()`, which `tigris_input_write()` calls, before invoking the executor. For a plan that reads its inputs in place (the condition is under [`tigris_input_alloc`](/0.17.0/runtime/api-reference/#tigris_input_alloc)) they go to the fast arena, above room left for the stage's decompressed weights, and the stage decompresses its weights into that room, reads the inputs where they are and consumes them. Otherwise they go to the slow buffer and the first stage loads them.
- **Model outputs**: Left in the slow buffer after the last stage. When the inputs were read in place, the outputs stay in the fast arena instead, valid until the next allocation there, so the caller reads them before writing the next inputs.
- **Constants/weights**: Reside in flash. Not allocated in either arena. Accessed by pointer.

## Alignment

Tensor addresses are aligned to `TIGRIS_TENSOR_ALIGN` bytes. The value is auto-detected at compile time based on the target architecture.

| Architecture | TIGRIS_TENSOR_ALIGN | Notes |
|---|---|---|
| Xtensa (ESP32-S3) | 16 bytes | ESP-NN reads and writes 16-byte vectors |
| AArch64 (Cortex-A, RPi) | 16 bytes | NEON 128-bit vector alignment |
| x86_64 | 32 bytes | AVX2 256-bit vector alignment |
| Arm Cortex-M with DSP (`__ARM_FEATURE_DSP`) | 16 bytes | CMSIS-NN DSP kernels and wide loads |
| Arm Cortex-M without DSP | 4 bytes | Portable fallback alignment |

Compiled plans size every allocation for an alignment of at most 32 bytes. Where auto-detection would pick more, as on Arm SVE (64), the build stops; define the value, for example `-DTIGRIS_TENSOR_ALIGN=32`. A header from `tigris codegen --format core` also stops the build when `TIGRIS_TENSOR_ALIGN` is above 32.

Override with `-DTIGRIS_TENSOR_ALIGN=N` at build time. Backend-specific scratch buffers (e.g., ESP-NN SIMD) may require stricter alignment and are handled separately by the backend adapter.

The `.tgrs` buffer has a related base-address contract. Optimized CMSIS-NN
kernels can read uncompressed XIP weights directly from offsets relative to the
plan base, so the plan buffer itself must be aligned to
`TIGRIS_TENSOR_ALIGN`, 16 bytes on DSP-enabled Cortex-M. Embedded arrays,
linker sections, custom flash mappings, and loaded buffers must all preserve
that base alignment.

## Measured fast-arena peak

`tigris_mem_t.fast_peak` is the high-water mark of `fast_used` since the last
`tigris_mem_init()`. It includes ordinary fast-arena allocations and direct
compressed-weight bumps made by the executor, so inspect it after
an executor call to observe the measured core-arena demand. Account for
compressed-weight overhead when comparing it with the compiler's activation
bound. Backend workspace reserved outside the usable arena must be counted
separately.

A plan of schema 11 or later states that bound as its scheduled peak: the fast
bytes its largest stage or chain holds at once, which the compiler checked
against the budget. `tigris_fast_arena_required()` returns the scheduled peak
plus the compressed-weight reservation. A run refuses with
`TIGRIS_EXEC_ERR_MEM`, before any stage runs, when less than that is free above
its floor: the arena's fill level on entry or, for inputs read in place, the
start of the room left below them. An earlier plan states no peak: the
requirement is its budget plus the reservation, and the run is not checked up
front.

## Memory budget sizing

The `-m` flag sets the RAM for the activations, and with `-c lz4` for the decompressed weights. With one size, the fast arena and the slow buffer share it, and the compiler picks the division that costs the least estimated time. With two sizes, the first is the fast arena and the second the slow buffer. Choosing the right budget involves a tradeoff:

| Budget | Stages | Spill traffic | Tiling overhead | Inference speed |
|---|---|---|---|---|
| Large | Fewer | Less | Less | Faster |
| Small | More | More | More | Slower, but frees SRAM |

A larger budget means fewer temporal partitions, less data movement between SRAM and PSRAM, and fewer tiled iterations. A smaller budget frees SRAM for other uses like DMA buffers, RTOS stacks, or backend scratch buffers.

### Backend scratch buffers

Accelerated kernel backends need setup before inference. Call exactly one
backend preparation function after `tigris_mem_init()` and before the first
executor call, and treat a nonzero result as fatal:

- `tigris_esp_nn_prepare(&plan, &mem)` scans the plan and obtains aligned
  ESP-NN workspace through the platform allocator during initialization.
- `tigris_cmsis_nn_prepare(&plan, &mem)` reserves one 16-byte-aligned CMSIS-NN
  scratch region from the top of the fast buffer and reduces `mem.fast_size`.

The reference float32 and int8 backends do not require a preparation call.
After successful preparation, neither accelerated dispatch path allocates
model-dependent workspace during inference.

```text
Fast-buffer layout after CMSIS-NN preparation:

Low addr                                   High addr
+-----------+------------------+------------------+
| reserved  | activation space | backend scratch  |
| (weights) | (bump allocator) | (SIMD scratch)   |
+-----------+------------------+------------------+
```

`tigris_cmsis_nn_scratch_required()` returns the exact aligned CMSIS-NN
reservation, including vendor scratch and scalar-to-per-channel quantization
expansion. `tigris_cmsis_nn_fast_arena_required()` combines it with the core
activation and compressed-weight requirement, including alignment between the
core arena and adapter reservation, so a tight static fast buffer can be sized
before `tigris_mem_init()`. The buffer base must already satisfy
`TIGRIS_TENSOR_ALIGN`. Both helpers return `UINT32_MAX` for invalid or
unrepresentable input.

The sweet spot depends on the model and backend. Example from a large int8 model on ESP32-S3:

| Configuration | Arena | Scratch | Inference latency |
|---|---|---|---|
| Minimal scratch | 232 KB | 23 KB | ~40 s |
| Balanced | 64 KB | 180 KB | ~11 s |

The balanced configuration is roughly 4x faster because ESP-NN's SIMD kernels use the scratch space effectively, and the additional tiling overhead from a smaller arena is more than offset by faster kernel execution.

### Sizing guideline

1. Run `tigris analyze model.onnx -m <budget>` with different budgets to see the stage count and tiling plan.
2. Reserve enough SRAM for the backend's scratch requirements.
3. Start with the smallest budget that keeps the stage count reasonable (under ~20 stages for most models), then increase if latency is too high.
