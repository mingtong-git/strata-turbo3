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

Effective size at the Flash-Next model's KV geometry (2 KV heads × 256 dims,
12 full-attention layers):

| format | bytes / token | bytes / cell-layer |
|---|---|---|
| int8 | 12,680 | 1,056 |
| q4_0 | ~6,900 | 576 |
| **turbo3** | **4,800** | **400** |

That is 2.64× smaller than int8. At 400 B/cell-layer the full 131,072-cell
context is ~600 MiB of KV, so **every cell can stay resident in VRAM** and
the pinned-RAM KV streaming path retires entirely.

On the Qwen4-35B-A3B geometry (below), turbo3 costs ~5,420 bytes/token
against int8's 14,336 — again the difference between a streamed cache and a
fully resident one, at much longer contexts.

## Measured results — Qwen3.8-Flash-Next

Conditions: Tesla P100 (sm_60, 16 GB), Qwen3.8-Flash-Next IQ3_S, DFlash2
drafter (spec 6, conf 0.7), production profile (context 131,072). Base
engine 0.1.73 (see "Base and history"); the same numbers were first measured
on engine 0.1.69 and re-verified unchanged on the 0.1.73 rebase
(2026-12-04).

Full VRAM residency (`--kv turbo3 --kv-resident 131072`):

- Idle VRAM **15,511 MiB** — unchanged from the int8 streaming configuration
- Decode **29.5 tok/s at 31K depth, 29.1 tok/s at 121.5K depth** — flat.
  The int8 + streaming configuration already falls to 25.7 tok/s at ~30K
  depth; turbo3 does not fall at all, because nothing streams.
  (0.1.73 re-verification, serve route: 29.4 tok/s at 121,510 tokens.)

At the production 32,768 resident cells:

- Prefill **349 tok/s @15.8K, 344 tok/s @31.5K** (int8: 359 / 353 — parity
  within noise; 0.1.73 re-verification: 348 / 345)
- Decode ~31 tok/s short, ~30 tok/s at 16K depth (int8: ~31 / ~30)
- Quality (gold-answer logprob spot check, higher is better):
  turbo3 **−0.125**, q4_0 −0.170, int8 −0.196 — turbo3 scored best of the
  three on this check
- Needle retrieval: **HIT at 32K and at 128K** (0.1.73 re-verification:
  HIT at 32,182 and at 126,665 tokens)
- `kv_t3_parity` and `kv_q4_parity`: all tests passed, bitwise

## Qwen4-35B-A3B support

The 0.1.73 base carries upstream PR #7774 (by **saatvik-viniak**), which adds
the Qwen4-35B-A3B (`qwen4` / `q4_lite` geometry) model family: byte-exact
GGUF splitting (`tools/qwen4_split_gguf.py`), the `qwen4` tokenizer, PLE
served from the GGUF shard via `--ple-gguf`, and the q4_lite expert path.
turbo3 composes with it unchanged — the codec is geometry-independent.

Measured on the same Tesla P100, Unsloth UD-Q4_K_XL weights, native pack
built from the PR's splitter, `--kv turbo3 --ple-io direct`, one-shot runs:

- **1,048,576-token context starts and runs**: needle retrieval **exact at
  1M** (and at 128K and 32K). Peak VRAM 15,579 MiB at 1M.
- Decode **39.2 tok/s at 128K, 21.1 tok/s at 1M** (spec 2); prefill
  **609 tok/s at 128K**.
- At 128K the whole turbo3 KV is ~740 MiB and fully VRAM-resident; int8 at
  the same depth needs 1.9 GB and its decode already sags (36.9 tok/s),
  and fp16 cannot start at 1M at all on 16 GB (OOM) while turbo3 runs it.
- Japanese generation: clean. Across the full A/B/C gate suite (turbo3 /
  int8 / fp16, ~14,800 Japanese characters), exactly one Simplified-Chinese
  character appeared once, in a single turbo3 32K sample — at noise level,
  with no systematic mixing in any configuration.
- `--ple-io direct` reads the 11.25 GB PLE table from the page cache instead
  of locking it in RAM, at no measured speed cost — the recommended setting
  on memory-tight hosts.
- Caveat: the model's trained context is 262,144 tokens. The 512K/1M runs
  use no rope scaling and are validated to needle-retrieval grade only;
  treat beyond-262K quality as unproven.

Re-verified on the 0.1.73 rebase (2026-12-04): 128K needle exact, prefill
611 tok/s, Japanese sample clean (0 simplified characters), `--ple-io
direct`, plus a fresh 1M start + needle check.

## Loop add-on (Qwen4-35B-A3B)

The tree also carries upstream's **Loop add-on** for Qwen4-35B-A3B — the
feature Strata v0.2.26 shipped — integrated from the upstream commits
themselves (the looped-core mechanics of PR #7673, the <think>-gated
LoopCD-Hidden work by **Dave3991**, the cyclic multi-GPU layer-split work,
and the `strata_dual_coda_loop_v1` file support). It is **off by default**:
nothing changes unless `--loop-adapter` is passed.

- The Loop is a **trained** recurrent adapter, not an untrained re-run:
  `Qwen4-35B-A3B-Loop.safetensors` (147 MB, distributed with the upstream
  model at `strata-engine/Qwen4-35B-A3B-Strata` on Hugging Face) re-runs
  core layers 12..27 for a second pass with per-pass LoRA/mixer weights
  and coda LoRAs on layers 28..39.
- Enable (one-shot): `--loop-adapter Qwen4-35B-A3B-Loop.safetensors
  --loop-passes 2` (2..3 for this file). When serving, `loop_passes`,
  `loop_cd_omega` and `loop_cd_thinking` are per-request keys; with the
  dual-coda file the engine defaults LoopCD-Hidden to omega 1.0 gated to
  `<think>...</think>` spans. See `docs/LOOPED_ADAPTER.md`.
- Composes with turbo3 unchanged (the adapter touches the recurrent core,
  not the KV codec): the loop-off gates below re-passed bit-for-bit with
  the adapter code in the tree (KV parity suites, 128K needle exact,
  prefill 612 tok/s).

Measured on the Tesla P100 (UD-Q4_K_XL, `--kv turbo3 --ple-io direct`,
greedy, adapter loaded vs not, identical settings, `--spec 2` both arms):

- Quality probe — 8 reasoning prompts (6 English with definite answers,
  2 Japanese), 1,536-token cap: **8/8 correct with the loop off, 8/8 with
  the loop on**. Reasoning traces were near-identical between arms. This
  probe shows no harm on its (easy) set; it does not prove a gain.
- Cost: decode **54.9 -> 35.3 tok/s mean (-36%)**, in line with upstream's
  "~40% fewer words per second" note for the feature. VRAM peak unchanged
  (~15.8 GiB both arms).
- Japanese output stayed clean in both arms.

Note the contrast with the untrained community loop patches for this
model, whose own reported GPQA dropped sharply (81 -> 65): the official
adapter is trained for the base model, and on this probe set no such
regression appears.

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

Verified recipe (this is how the measured binaries were built):

- Docker image `nvidia/cuda:12.9.0-devel-ubuntu24.04`, source tree
  bind-mounted
- Upstream `tools/packaging/build_cuda_linux.sh` with `VARIANT=cuda12`,
  `ARCHS=60`, `STRATA_EXPERIMENTAL_SM60` on; cmake / ninja from a pip venv
  per upstream's requirements. Build once per geometry: the default build
  serves the Flash-Next geometry; `SHAPE=q4_lite` produces the Qwen4 build.
- One packaging deviation: the build script does not set an `$ORIGIN` rpath
  (the feed pipeline does). On the 0.1.69 tag the built executables were
  patched with `patchelf --set-rpath $ORIGIN...` to mirror the shipped
  artifact; the 0.1.73 packaging additionally refuses non-`$ORIGIN` rpaths,
  so the rebase build passes
  `STRATA_CMAKE_EXTRA="-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH=$ORIGIN"`
  instead — same result, no post-patch.

## Base and history

- v0.2.22 (engine 0.1.69): initial turbo3 publication.
- Engine **0.1.73** rebase (2026-12-04): the tree is upstream main at the
  PR #7774 base (`781d7d55`), plus PR #7774 as merged into that lineage
  (20 commits, including the tap-plumbing and profile tooling it depends
  on), plus the turbo3 diff re-applied on top. The turbo3 diff applied
  with **zero conflicts** — upstream drift in the touched files between
  0.1.69 and 0.1.73 was small and in disjoint regions.
- Loop add-on integration (2026-12-05): the 7 upstream Loop commits were
  cherry-picked onto the 0.1.73 + turbo3 tree. Two conflicts, both in
  `engine/src/core/verify.cpp` in the DFlash2 tap region (not the turbo3
  KV code): the upstream tap condition lacked the `!tap_block_` guard our
  PR #7774 lineage carries; resolved by keeping both, matching upstream
  v0.2.26's own final form of those lines verbatim.

## Verification status

- Verified on **sm_60 (Tesla P100) only**. Other architectures are
  untested; the kernels are written portably (warp-per-block) but no other
  GPU has run them.
- Quality evidence is a gold-logprob spot check plus needle retrieval at
  32K/128K (Flash-Next) and 32K/128K/1M (Qwen4), and Japanese sanity
  prompts — not a full benchmark suite.
- Loop integration re-verified 2026-12-05: KV parity suites bitwise-pass,
  Flash-Next serve-route spot gates re-run on the loop tree (idle VRAM
  ~15.5 GiB at the 131,072 resident profile, needles HIT at 26K and 127K
  prompt tokens), Qwen4 loop-off needle exact and the loop-on probe above.

## Known limits

- Prefill is ~3% below int8 at the production resident-cell count (within
  measurement noise; the prompt path on sm_60 is the shared batch-attention
  loop for every format).
- Rotation-only: no mean-centering (KMEAN) sidecar. If a future model shows
  quality loss, that is the next lever.
- The MTP/DFlash drafter's own KV stays int8, as it does under k8v4/q4_0.
- Conversation snapshots and elastic KV growth treat turbo3 pools like the
  q4_0 pools; see `conversation_snapshot.cpp`.
- Qwen4 serve-side support (chat template) is upstream PR #7782 territory
  and is **not** in this tree; the Qwen4 numbers above are one-shot
  (`--tokens-file`) runs.

## Credits

- Base engine: Strata by Niko1221 and the Strata contributors (MIT).
- Qwen4-35B-A3B support: upstream PR #7774 by **saatvik-viniak** (and the
  sibling tap/profile work merged with it).
- Loop add-on: the looped-core mechanics and dual-coda file support from
  upstream Strata (Niko1221), the <think>-gated LoopCD-Hidden and
  per-request loop controls by **Dave3991** (David Bauer), and the cyclic
  multi-GPU layer-split work (**alesha-pro** / Alexey Fateev). The Loop
  adapter file itself is upstream's, from the Strata model repo above.
- The turbo3 codec — block layout (`block_turbo3_0`) and Lloyd–Max
  centroids — derives from the llama.cpp fork's turbo quantization types
  (`ggml-turbo-quant.c`, `block_turbo3_0` in `ggml-common.h`), itself a
  port of TheTom/llama-cpp-turboquant. llama.cpp is MIT-licensed. The
  derivation is also credited in the header of
  `engine/include/strata/kernels/kv_t3.hpp`.

## Support

If this is useful to you: https://ko-fi.com/mingtong
