---
title: "CLI Overview"
description: "The tigris command line: seven commands, each answering one question about a model, with flags that add depth instead of more commands."
sidebar:
  order: 200
  label: "Overview"
slug: 0.17.0/toolchain/overview
---

`tigris` has seven commands. Each one answers one question about a model or a plan,
and flags take the same command further instead of adding commands.

| Question | Command |
|---|---|
| What is in this file, and will it convert? | [`tigris inspect`](/0.17.0/toolchain/inspect/) |
| Does it fit my memory? If not, what stops it? | [`tigris analyze`](/0.17.0/toolchain/analyze/) |
| What does the plan do at run time, load by load? | [`tigris analyze --trace`](/0.17.0/toolchain/analyze/#execution-trace) |
| Write the plan. | [`tigris compile`](/0.17.0/toolchain/compile/) |
| What does the plan or the model compute on my machine? | [`tigris run`](/0.17.0/toolchain/run/) |
| Give me the C code for my target. | [`tigris codegen`](/0.17.0/toolchain/codegen/) |
| Is there a precompiled model I can start from? | [`tigris zoo`](/0.17.0/toolchain/zoo/) |
| Can TFLite Micro or ExecuTorch run my model in less memory? | [`tigris export`](/0.17.0/toolchain/export/) |

## A session

From a TFLite or ONNX file to C source, with a check on the host in between:

```bash
tigris inspect model.tflite                        # interface, operators, does it convert
tigris analyze model.tflite -m 64K                 # verdict, memory, smallest budget
tigris analyze model.tflite -m 64K --trace         # every load and spill, measured
tigris compile model.tflite -m 64K -o model.tgrs
tigris run model.tgrs --input input.bin --output prediction.bin
tigris codegen model.tgrs --backend cmsis-nn -o model.c
```

`analyze` and `compile` take the same model and the same budgets, and `compile`
prints the same report before it writes. Everything up to `codegen` runs on your
machine; no board is needed until you deploy. The
[Quickstart](/0.17.0/getting-started/quickstart/) walks through this sequence with a real
model and its output.

## One command, more depth

The default output of every command is a short report. Flags add to it:

| Flag | Commands | Adds |
|---|---|---|
| `-v` | `analyze`, `inspect`, `zoo list` | The detail table: stages, steps and tensors, or every event of a trace |
| `--json` | `analyze`, `inspect`, `run`, `zoo list` | The same facts as a JSON document for scripts, with exact byte counts |
| `--trace` | `analyze` | Runs the plan once on the host runtime and reports what it did instead of what was planned |
| `--input` | `analyze --trace`, `run` | Real input data instead of zeros |

For example, `analyze` goes from a verdict to a full account of one inference:

```bash
tigris analyze model.tflite -m 64K            # fits or not, and why
tigris analyze model.tflite -m 64K -v         # plus one row per stage
tigris analyze model.tflite -m 64K --trace    # per-stage traffic and peaks, measured
tigris analyze model.tflite -m 64K --trace -v # every allocation, load, spill and kernel call
tigris analyze model.tflite -m 64K --json     # all of it for a script
```

## Memory budgets

`analyze` and `compile` take the memory of the target, not tuning knobs:

| Flag | Meaning |
|---|---|
| `-m SIZE` | The RAM for the model's activations. The compiler partitions and tiles the model until it fits, and picks how the RAM is divided into the fast arena, where the kernels compute, and the slow arena, where tensors wait for a later stage. |
| `-m FAST+SLOW` | Two memories, for a board that has a slower one such as PSRAM: `-m 256K+8M` bounds the fast arena to 256 KiB and the slow arena to 8 MiB. `-m 256K -m 8M` means the same. |
| `-f SIZE` | Flash for the plan. `analyze` reports whether the plan fits; `compile` writes nothing when it does not. |

Sizes are bytes, with optional `K` or `M` suffixes (binary, case-insensitive):
`262144`, `256K`, `256KB`, `4M` and `2.5M` all work.

`--input-shape NAME:1x3x224x224` fixes the shape of an input the model leaves
open, such as a free batch dimension. Without it, an open dimension is bound to 1
and a warning says so.

The runtime's own data, the kernels' scratch memory, the stack and the application come on
top of `-m`. [Runtime Integration](/0.17.0/runtime/integration/) sizes them.

In `tigris zoo`, `-m` and `-f` filter the catalog for plans that stay within those
numbers.

## Files

The format is read from the file contents, so the extension does not matter.

| Command | ONNX | TFLite | PyTorch `.pt2` | ExecuTorch `.pte` | `.tgrs` plan |
|---|---|---|---|---|---|
| `inspect` | yes | yes | yes | yes | yes |
| `analyze` | yes | yes | yes | yes | |
| `compile` | yes | yes | yes | | |
| `run` | | yes | | yes | yes |
| `codegen` | | | | | yes |
| `export` | | yes | | yes | |

A `.pt2` archive is read through `torch.onnx.export` and needs `torch` and
`onnxscript`; see [Compiling a PyTorch Model](/0.17.0/guides/pytorch-models/).

## Output

- The report goes to standard output. Warnings start with `warning:` and errors
  with `Error:`, both on standard error.
- `compile` exits with status 1 and writes no file when the plan does not fit a
  budget it was given. With `-m`, `analyze` exits with 1 exactly when `compile`
  with the same options would write no plan, and 0 otherwise; without `-m`, it exits
  with 1 when `compile` would write no plan at any budget. A file that
  cannot be read exits with 1, a wrong flag or a missing file with 2. `export`
  exits with 1 when it refuses a model, and the error names the reason; it exits
  with 3 when `--require-gain` finds no saving or a limit it was given is not
  met, and then writes an unchanged copy.
- Colors appear only on a terminal. Set `NO_COLOR` to turn them off there too.
- JSON documents carry a version: `report` and `version` in `analyze --json`,
  `inspection_version` in `inspect --json`. Check it before reading further.

`tigris --version` prints the compiler version and the host runtime it loads.

## Removed commands

`tigris plan` and `tigris simulate` are removed and end with
`Error: No such command`. Use these instead:

| Instead of | Use |
|---|---|
| `tigris plan` | `tigris compile`, then `tigris inspect PLAN --json` |
| `tigris simulate` | `tigris analyze --trace` |

`--trace` measures on the runtime what `simulate` used to estimate.
