---
title: "When a Model Does Not Fit"
description: "What to do when AllocateTensors() fails on TensorFlow Lite Micro, or ExecuTorch has too little memory to load a method: rewrite the model with tigris export, run it on the TiGrIS runtime, or change the network."
sidebar:
  order: 150
slug: 0.17.0/guides/model-does-not-fit
---

```text
AllocateTensors() failed
```

Your model needs a larger tensor arena than it got. If the board has RAM left, make the
arena larger. If it does not, rewrite the model so that it needs less:

```bash
pip install tigris-ml
tigris export model.tflite
```

This writes `model_export.tflite`. It runs on the TensorFlow Lite Micro you already
use, in a smaller arena, and returns the same outputs. The largest layers are computed in
bands of rows, so fewer activations are in memory at once.

The same command rewrites an [ExecuTorch program](#executorch). If the result is still too
large, [run the model on the TiGrIS runtime](#run-it-on-the-tigris-runtime) or
[change the model](#change-the-model).

## TensorFlow Lite Micro

The example is [Wake Vision's person detector](https://github.com/harvard-edge/Wake_Vision/blob/main/model_zoo/wv_quality_mobilenetv2.tflite),
an int8 MobileNetV2 for 224x224 pictures, on a Raspberry Pi Pico 2 W with 520 KB of
SRAM. It is saved here as `person_detect.tflite`.

### Read the message

TensorFlow Lite Micro prints the reason one line earlier:

```text
Failed to resize buffer. Requested: 1215024, available 339912, missing: 875112
AllocateTensors() failed
```

`Requested` is what the activations need. The arena in this firmware has 393,216 bytes, and
53,304 of them already held TensorFlow Lite Micro's own records. So the model needs an
arena of at least 1,268,328 bytes, more than twice the board's SRAM
([recording](https://siliconrig.dev/record/rec_afd2679daa4c73d3450c1480)).

If the line reads `Didn't find op for builtin opcode`, memory is not the problem: the
firmware has not registered an operator the model uses.

### Rewrite the model

```bash
tigris export person_detect.tflite
```

```text
person_detect.tflite   72 operators
operators 5-12 computed in 10 row bands, +8.75% MACs; 4 PAD operators folded into convolutions; 171 operators after export

TFLite Micro arena, reference kernels on arm-none-eabi
  head            294.36 KiB   1.16 MiB before
  persistent      +25.52 KiB
  total change   -866.67 KiB

wrote person_detect_export.tflite   424.88 KiB
```

On the Pico 2 W the written model runs in 381 KB of arena
([recording](https://siliconrig.dev/record/rec_980f56b12d4324fae5906bd3)).

Export rewrites int8 models, and it saves memory around convolutions with a stride and
pooling layers. [Quantize a float32 model](/0.17.0/guides/quantizing-to-int8/) first. When nothing
can be saved, export says so and writes an unchanged copy.

### Update the firmware

The bands add operators the original may not use: `SLICE` and `CONCATENATION`, and in
some models `PAD` or `PADV2`. Firmware that registers its operators one by one has to
register these as well, in a resolver with room for them. Without them
`AllocateTensors()` still fails, now because of the missing operator:

```cpp
static tflite::MicroMutableOpResolver<10> resolver;  // was 8
resolver.AddSlice();
resolver.AddConcatenation();
```

Then set the arena size. Start with as much as the board can spare, print
`interpreter.arena_used_bytes()` after `AllocateTensors()`, and shrink the arena to that
figure.

To compare the outputs of both files on your computer, see
[Check the outputs](/0.17.0/toolchain/export/#check-the-outputs).

## ExecuTorch

`load_method` returns `MemoryAllocationFailed`, which runners print as error 33 or
0x21. ExecuTorch's Pico 2 example adds `Not enough memory to load method`.

Rewrite the program and get its new pool sizes as a C header:

```bash
tigris export mobilenet_v2.pte --header mobilenet_v2_pools.h
```

```text
ExecuTorch RAM on Cortex-M, from the program
  model memory       194.25 KiB    1.44 MiB before   7.57x less; activations and CMSIS-NN scratch
  method allocator    64.02 KiB   23.85 KiB before   ExecuTorch's records for the method
  temp allocator          448 B       448 B before   needed to load the method
  total              258.71 KiB    1.46 MiB before   5.78x less
```

This is torchvision's MobileNetV2 at 224x224, quantized to int8.
[As exported](https://siliconrig.dev/record/rec_2acf78322667f84165a1649d) it does not load on a
Pico 2 W. [Rewritten](https://siliconrig.dev/record/rec_e19d4aa4f95cf338d0880b5e) it runs on the
same ExecuTorch kernels.

The method allocator grows with the bands. The header has the least it needs to load the
program, and a runner can take more from it: the Pico 2 example uses 159,601 bytes.

Export takes programs lowered for Cortex-M with int8 inputs and outputs. See
[ExecuTorch programs](/0.17.0/toolchain/export/#executorch-programs) for the details.

## Run it on the TiGrIS runtime

`tigris export` keeps your runtime and changes the file. The TiGrIS runtime takes the
place of TensorFlow Lite Micro or ExecuTorch in the firmware, and it can split more of
the model:

```bash
tigris compile person_detect.tflite -m 256K --allow-input-overwrite -o person_detect.tgrs
```

```text
fits 256.00 KiB, 13 stages, 12 tiled

memory
  ...
  unscheduled          735.00 KiB
  this plan            249.16 KiB   6.84 KiB headroom, without the runtime's own data
  fast arena           101.28 KiB
  slow arena           147.88 KiB
```

`unscheduled` is what the activations need without any splitting. On the board, the
runtime's records and the kernels' scratch memory come on top of `this plan`. The
[Cortex-M tutorial](/0.17.0/tutorials/cortex-m-deployment/) and the
[ESP-IDF tutorial](/0.17.0/tutorials/esp-idf-deployment/) build the firmware.

### Pick the budget

**With one SRAM**, `-m` is the part of it the model may use. The compiler divides it into
the fast arena, where the kernels compute, and the slow arena, where tensors wait for a
later stage. Give it what the firmware can spare: with more RAM, less is recomputed and
copied. The person detector with `--allow-input-overwrite`:

| `-m` | This plan | Fast arena | Slow arena | Stages |
|---|---|---|---|---|
| 192K | 189.12 KiB | 41.25 KiB | 147.88 KiB | 21 |
| 256K | 249.16 KiB | 101.28 KiB | 147.88 KiB | 13 |

The smallest plan needs 168.88 KiB.

**With external RAM**, give both sizes, for example `-m 256K+8M`. The first is the internal
SRAM for the fast arena, the second the external RAM for the slow arena. A larger fast
arena means fewer stages and less traffic to the external RAM.

`--allow-input-overwrite` reuses the input's memory once it has been read. Without it, the
smallest plan needs 209.78 KiB. `--stream-input` takes the input row by row; see
[Memory of the model input](/0.17.0/toolchain/compile/#memory-of-the-model-input).

### When no plan is written

`compile` names what is too small:

```text
does not fit 100.00 KiB: the smallest plan found needs 168.88 KiB
  if the board also has a slower memory, give both sizes, e.g. -m 100K+8M
```

The smallest plan the compiler finds needs 168.88 KiB of RAM for the activations. With
two sizes, the message says which of the two is too small:

```text
does not fit 32.00 KiB fast memory: 3 stages exceed it
  stage 51   37.50 KiB   smallest 2D tile
```

The fast arena is smaller than the smallest piece of a layer, here in a float32 MobileNetV2.

```text
fits 32.00 KiB fast memory, 39 stages, 30 tiled; slow memory 147.88 KiB needed, 100.00 KiB given
```

The slow arena is too small.

```text
  flash budget   256.00 KiB   exceeds it by 39.79 KiB
```

The plan is larger than `-f`. Most of a plan is weights, so splitting the work does not
help. Quantize the model or take one with fewer weights.

## Change the model

These help on every runtime. The figures are for MobileNetV2 from the ONNX model zoo:
the activations without splitting, and the smallest RAM TiGrIS finds a plan for.

| Variant | Unscheduled | Smallest budget |
|---|---|---|
| float32, 224x224 | 5.74 MiB | 1.17 MiB |
| float32, 128x128 | 1.88 MiB | 467.50 KiB |
| int8, 224x224 | 1.44 MiB | 299.03 KiB |
| int8, 128x128 | 480.00 KiB | 116.88 KiB |

- **[Quantize to int8](/0.17.0/guides/quantizing-to-int8/).** Activations and weights shrink to
  about a quarter.
- **Lower the input resolution.** Activations shrink with the picture, weights do not.
  `--input-shape input:1x3x128x128` shows the effect on an ONNX model before you retrain.
- **Use fewer channels.** This lowers everything, and the model has to be trained again.
- **Take another network.** One designed for small devices, such as MCUNet, may fit as it
  is. `tigris export` can still make it smaller.

`-c lz4` sounds as if it helps and does not: it makes the plan smaller but unpacks the
weights in the fast arena.
