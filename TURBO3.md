# TURBO3 — a TurboQuant-class 3-bit KV cache format for Strata

`--kv turbo3` adds a third compressed KV cache format to the Strata engine,
next to INT8 and the rotated Q4_0 format.

## What it is

K and V are rotated by the same orthonormal 256-point Walsh–Hadamard matrix
the Q4_0 format uses (`fwht256`), then every block of 128 rotated values is
stored as one 50-byte `block_t3_0`: an fp16 corrected norm, 32 bytes of 2-bit
index parts and 16 bytes of index sign bits. Each value is quantized to the
nearest of 8 Lloyd–Max centroids (the TurboQuant scalar quantizer, optimal
for a unit-Gaussian coordinate). There is no mean-centering sidecar:
rotation-only is the design, and it is gated by a bitwise parity test
(`kv_t3_parity`), needle retrieval checks and a quality spot check.

Effective size at this model's KV geometry (2 KV heads × 256 dims, 12
full-attention layers):

| format | bytes / token | bytes / cell-layer |
|---|---|---|
| int8 | 12,680 | 1,056 |
| q4_0 | ~6,900 | 576 |
| **turbo3** | **4,800** | **400** |

That is 2.64× smaller than int8. At 400 B/cell-layer the full 131,072-cell
context is ~600 MiB of KV, so **every cell can stay resident in VRAM** and
the pinned-RAM KV streaming path retires entirely.

## Measured results

Conditions: Tesla P100 (sm_60, 16 GB), Qwen3.8-Flash-Next IQ3_S, DFlash2
drafter (spec 6, conf 0.7), base = upstream Strata v0.2.22 (engine 0.1.69),
production profile (context 131,072).

Full VRAM residency (`--kv turbo3 --kv-resident 131072`):

- Idle VRAM **15,511 MiB** — unchanged from the int8 streaming configuration
- Decode **29.5 tok/s at 31K depth, 29.1 tok/s at 121.5K depth** — flat.
  The int8 + streaming configuration already falls to 25.7 tok/s at ~30K
  depth; turbo3 does not fall at all, because nothing streams.

At the production 32,768 resident cells:

- Prefill **349 tok/s @15.8K, 344 tok/s @31.5K** (int8: 359 / 353 — parity
  within noise)
- Decode ~31 tok/s short, ~30 tok/s at 16K depth (int8: ~31 / ~30)
- Quality (gold-answer logprob spot check, higher is better):
  turbo3 **−0.125**, q4_0 −0.170, int8 −0.196 — turbo3 scored best of the
  three on this check
- Needle retrieval: **HIT at 32K and at 128K**
- `kv_t3_parity` and `kv_q4_parity`: all tests passed, bitwise

## Usage

The engine binary accepts the format directly:

```
strata-engine ... --kv turbo3 --kv-resident 131072
```

Note: the stock terminal's `strata launch` CLI validation does not list
`turbo3` yet. To run it today, launch the built engine through a serve
run-config whose `exe` points at the built binary (the controller "app"
start mode), which is how the measurements above were served.

## Building

Verified recipe (this is how the measured binary was built):

- Docker image `nvidia/cuda:12.9.0-devel-ubuntu24.04`, source tree
  bind-mounted
- Upstream `tools/packaging/build_cuda_linux.sh` with `VARIANT=cuda12`,
  `ARCHS=60`, `STRATA_EXPERIMENTAL_SM60` on; cmake / ninja from a pip venv
  per upstream's requirements
- One packaging deviation: the tag's build script does not set an `$ORIGIN`
  rpath (the feed pipeline does), so the built executables were patched
  with `patchelf --set-rpath $ORIGIN...` to mirror the shipped artifact

## Verification status

- Verified on **sm_60 (Tesla P100) only**. Other architectures are
  untested; the kernels are written portably (warp-per-block) but no other
  GPU has run them.
- Quality evidence is a gold-logprob spot check plus needle retrieval at
  32K/128K and Japanese sanity prompts — not a full benchmark suite.

## Known limits

- Prefill is ~3% below int8 at the production resident-cell count (within
  measurement noise; the prompt path on sm_60 is the shared batch-attention
  loop for every format).
- Rotation-only: no mean-centering (KMEAN) sidecar. If a future model shows
  quality loss, that is the next lever.
- The MTP/DFlash drafter's own KV stays int8, as it does under k8v4/q4_0.
- Conversation snapshots and elastic KV growth treat turbo3 pools like the
  q4_0 pools; see `conversation_snapshot.cpp`.

## Credits

- Base engine: Strata by Niko1221 and the Strata contributors (MIT).
- The turbo3 codec — block layout (`block_turbo3_0`) and Lloyd–Max
  centroids — derives from the llama.cpp fork's turbo quantization types
  (`ggml-turbo-quant.c`, `block_turbo3_0` in `ggml-common.h`), itself a
  port of TheTom/llama-cpp-turboquant. llama.cpp is MIT-licensed. The
  derivation is also credited in the header of
  `engine/include/strata/kernels/kv_t3.hpp`.

## Support

If this is useful to you: https://ko-fi.com/mingtong
