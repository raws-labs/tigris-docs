---
title: "tigris compile"
description: "Use tigris compile to turn an ONNX, TFLite or PyTorch model into a binary .tgrs execution plan for a memory budget, with optional flash check, weight compression and execute-in-place."
sidebar:
  order: 220
---

Compile an ONNX or TFLite model, or a PyTorch program saved as `.pt2`, into a
`.tgrs` execution plan for a memory budget.
`compile` prints the same report as [`tigris analyze`](/toolchain/analyze/), then
writes the plan only if the model fits every budget given.

## Usage

```bash
tigris compile MODEL -m FAST [-m SLOW] [-f FLASH] [-c lz4] [--xip] [-o PLAN]
```

## Options

| Flag | Type | Description |
|------|------|-------------|
| `MODEL` | path | ONNX or TFLite model, or PyTorch program (`.pt2`) |
| `-m`, `--mem` | size, repeatable, required | Fast memory, then slow memory: `-m 32K -m 1M` or `-m 32K+1M` |
| `-o`, `--output` | path | Plan to write; defaults to `MODEL.tgrs` |
| `-f`, `--flash` | size | Flash for the plan; no plan is written when it is larger |
| `-c`, `--compress` | `none`, `lz4` | Compress weights per stage (default `none`) |
| `--xip` | flag | Mark an execute-in-place deployment, with the plan placed in flash; see [Execute in place](#execute-in-place) |
| `--input-shape` | `NAME:1x3x224x224`, repeatable | Shape for an input the model leaves open; an open dimension is otherwise bound to 1 |
| `--keep-names` | flag | Keep every operator and tensor name in the plan for `inspect`; by default the plan names only the model, its inputs and its outputs |
| `--int8-io` | flag | Hand over model inputs and read back outputs in the plan's int8 encoding; the application quantizes and dequantizes. See [Model interface](#model-interface) |
| `--allow-input-overwrite` | flag | Reuse the model input's memory once it has been read. See [Memory of the model input](#memory-of-the-model-input) |
| `--stream-input` | flag | Take the model input row by row during the run instead of whole before it. See [Memory of the model input](#memory-of-the-model-input) |

Sizes and the two memory pools are explained in the
[CLI overview](/toolchain/overview/#memory-budgets).

## Output

```bash
tigris compile vww_96_int8.tflite -m 32K -m 1M -o vww.tgrs
```

```text
vww_96_int8.tflite   int8, 31 operators
  input    input_1_int8    1x96x96x3 int8 at scale 0.00392157, zero point -128
  output   Identity_int8   1x2 int8 at scale 0.00390625, zero point -128
fits 32.00 KiB fast memory, 8 stages, 7 tiled

memory
  TFLite Micro arena   72.00 KiB   its planner and reduction scratch; persistent allocations and other kernel scratch excluded
  unscheduled          54.00 KiB
  largest tensor       36.00 KiB   1x48x48x16
  this plan            28.22 KiB   3.78 KiB headroom
  slow memory          45.00 KiB   budget 1.00 MiB
  fast + slow          73.22 KiB   19.22 KiB above unscheduled: on one SRAM this plan saves no RAM

flash
  plan   239.32 KiB   weights 213.93 KiB, overhead 25.39 KiB

wrote vww.tgrs   239.32 KiB
```

The report is `analyze`'s without the rows that need extra work: no other budgets
are tried, the slow traffic is not measured, LZ4 compression is not tried and the
[`tigris export`](/toolchain/export/) search behind the `TFLite Micro export` row is
not run. Use `analyze` for those, and [`inspect`](/toolchain/inspect/) to read the plan back.

## PyTorch programs

A `.pt2` archive, as `torch.export.save` writes it, compiles through
`torch.onnx.export`, as [`analyze`](/toolchain/analyze/#pytorch-programs)
describes. The report carries the `ExecuTorch model memory` row for the same
program, measured when `executorch` is installed:

```bash
tigris compile mbv2.pt2 --int8-io -m 20K -o mbv2.tgrs
```

```text
mbv2.pt2   int8, 65 operators
  input    x                          1x3x96x96 int8 at scale 0.0317549, zero point 0
  output   dequantize_per_tensor_78   1x1000 int8 at scale 0.00531865, zero point 10
fits 20.00 KiB fast memory, 17 stages, 15 tiled

memory
  ExecuTorch model memory   135.00 KiB   planned buffer of its Cortex-M7 lowering: activations and CMSIS-NN scratch
  unscheduled               135.00 KiB
  largest tensor            108.00 KiB   1x48x48x48
  this plan                  18.38 KiB   1.62 KiB headroom
  slow memory                31.50 KiB
  fast + slow                49.88 KiB   RAM when one SRAM holds both arenas

flash
  plan   1.67 MiB   weights 1.61 MiB, overhead 63.38 KiB

wrote mbv2.tgrs   1.67 MiB
```

The ExecuTorch row is ExecuTorch's planned buffer, activations and CMSIS-NN
scratch in one buffer. `this plan` and `slow memory` are the TiGrIS plan's
activations in the fast and the slow pool; the CMSIS-NN backend adds its scratch
to the fast arena, as `tigris_cmsis_nn_fast_arena_required()` reports.
An ExecuTorch program (`.pte`) is already compiled for ExecuTorch;
[`tigris export`](/toolchain/export/#executorch-programs) rewrites it to run in
less RAM.

## When no plan is written

`compile` exits with status 1 and leaves no file behind when a budget is not met.
The verdict line says which one:

```text
does not fit 1.00 KiB fast memory: 7 stages exceed it
```

```text
fits 32.00 KiB fast memory, 8 stages, 7 tiled; slow memory 45.00 KiB needed, 16.00 KiB given
```

Each ends with `Error: no plan written`. More checks come after the schedule: the
flash budget, and with `-c lz4` the fast memory the decompressed weights take:

```text
Error: no plan written: the plan is 89.64 KiB, the flash budget is 64.00 KiB
Error: no plan written: decompressed weights need 88.31 KiB of fast memory, the budget is 64.00 KiB
```

Last, the host runtime's loader reads the plan as a target would, and `compile`
writes nothing when it refuses it:
`Error: no plan written: the runtime loader refuses the plan: REASON`. Without a
host runtime in the install, this check is skipped.

[When a Model Does Not Fit](/guides/model-does-not-fit/) covers what to change.

## What a plan holds

A `.tgrs` file holds the operator schedule, the stages and how each one tiles, the
tensor shapes and quantization, the memory the plan needs, and the weights. It
names the model and its inputs and outputs, which is all the runtime and generated
code read; `--keep-names` also keeps the operator and intermediate tensor names, at
about 14 KiB for the MLPerf Tiny VWW model, so that
[`inspect -v`](/toolchain/inspect/) can show them. It is data, not code: the runtime reads it in place and executes it in the fast and
slow buffers the application supplies, without a general-purpose allocator. Plans
from this release are schema 12 and need a runtime of this release or later. The
same plan runs on every kernel backend; [`codegen`](/toolchain/codegen/) picks one.
[Compilation Pipeline](/architecture/pipeline/) describes how the compiler gets
there.

## Model interface

A plan stores a quantized model's inputs and outputs as int8, at the scale and
zero point the summary prints. When the model declares float32 at a boundary,
`tigris_input_write()` quantizes the caller's data by the rule of the model's
source: a float32 division by the scale, rounded with ties to even as ONNX's
`QuantizeLinear` does, or half away from zero as TFLite's `QUANTIZE` does for a
`.tflite` model. The plan records the rule, so a float32 input quantizes
exactly as the source framework quantizes it.
`tigris_output_read()` dequantizes an output the model declares float32.

`--int8-io` declares those boundaries int8 instead. The application supplies
and reads back int8 data at the printed scale and zero point, and quantizes with
the rule its own pipeline uses. Boundaries the plan stores in another dtype,
such as int64 indices or float32 section results, keep the dtype the model
declares. When no input or output is stored as quantized int8, or every one is
already declared int8, the option changes nothing and `compile` stops with an
error.

## Memory of the model input

A model input placed in slow memory stays there unchanged, so its bytes are
taken for the whole run. Two options lower that; each can be used alone, and
`analyze` takes both.

`--allow-input-overwrite` lets a stage write its output over inputs nothing
reads again, the model input included. The application places every model input
again before each run. The option changes nothing for a model with subgraphs.

`--stream-input` leaves the model input out of slow memory. The run asks the
application for the next rows when it needs them, in ascending order and none
twice, so the source can be an image decoder, a file or a sensor that waits.
See [Stream the input](/runtime/integration/#stream-the-input) for the runtime
side; [`codegen`](/toolchain/codegen/) writes the callback to fill in. The
model needs one input and no subgraphs, and its first operators have to read
that input alone in bands of rows. `compile` stops with the reason otherwise.

Smallest fast plus slow memory found for int8 models, with CMSIS-NN scratch:

| Model | Neither | `--allow-input-overwrite` | Both |
|---|---|---|---|
| MobileNetV2 0.35, 224x224 | 217.6 KiB | 169.0 KiB | 87.1 KiB |
| MobileNetV1 0.25, 224x224 | 217.1 KiB | 156.8 KiB | 73.6 KiB |
| ResNet-8, 32x32 | 40.2 KiB | 34.6 KiB | 33.3 KiB |

The last column leaves out any buffer the source of the rows needs. Plans with
either option need runtime v0.16.1 or later; older runtimes refuse them.

## Execute in place

`--xip` marks an execute-in-place deployment. The runtime reads uncompressed
weights directly from the loaded plan buffer; the application must place that
buffer in memory-mapped flash to keep the weights out of RAM. The flag does not
map flash or select a weight-copying path. Flash reads are slower than SRAM reads; how much that costs depends
on the device's flash cache and the model's access pattern. `--xip` does not
change the schedule or the plan's size.

## Weight compression

`-c lz4` compresses each stage's weights into its own block. At run time the
executor decompresses one stage's block at a time into a reserved part of the
fast arena, so the largest block has to fit there next to the stage's
activations. The last line says how much of the fast memory that takes:

```bash
tigris compile ds_cnn.onnx -m 128K -c lz4 -f 4M -o ds_cnn.tgrs
```

```text
wrote ds_cnn.tgrs   88.46 KiB, LZ4, 66.50 KiB of the 128.00 KiB fast memory holds decompressed weights
```

Size the application's fast arena with `tigris_fast_arena_required(&plan)`,
which includes that reservation. Compression pays when weights compress well and
each stage's weights are small; on a model with large stages the reservation
outgrows the budget and no plan is written.

## Examples

On-chip SRAM next to external PSRAM, weights read in place from a 4 MiB flash:

```bash
tigris compile model.tflite -m 232K -m 6M -f 4M --xip -o model.tgrs
```

A single fast pool, for a model that fits in one stage:

```bash
tigris compile ds_cnn.onnx -m 256K -o ds_cnn.tgrs
```

A stock ONNX export with a free batch dimension, at batch 4:

```bash
tigris compile model.onnx -m 256K --input-shape input:4x3x224x224
```
