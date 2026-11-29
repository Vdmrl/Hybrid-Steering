# Falcon Stage 1 — CPU preflight

**Status: Stage 1 packaged and CPU-tested.** Based on `46729b37e698ac4f5c42c6b3c55ed94d2c76a3ba`. No Falcon-7B weight loading, GPU generation, or paid evaluation was done locally. The execution host resolves the model, verifies the runtime, and derives the tensors if they are not already available.

## Launch on Linux (2×H100)

From the repository root:

```bash
git switch rebuttal/sec44-falcon-sweep
cd experiments/rebuttal-sec44-falcon-sweep
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0'
python -m pip install -r requirements_falcon.txt
python -B preflight_falcon.py --source-only
bash jobs/run_falcon_drop1.sh --dry-run
FALCON_DONORS=/cluster/path/to/frozen-donors GPUS=0,1 WORKERS_PER_GPU=2 \
  bash jobs/run_falcon_drop1.sh --resume
```

Use **2 workers per H100 80 GB** initially; try **4** only after measuring headroom on the 1,024-token workload. Each worker loads a separate BF16 model, and Falcon's fallback SSM uses FP32 intermediates. The launcher runs the jobs sequentially, each sharded across both cards (no TP). Set `OUT` to a shared absolute results path if needed. The launcher expects either `N.jsonl` through `P.jsonl` in `FALCON_DONORS`, or the original release's `concepts/` tree rooted at that directory. Transfer the verified exact files specified below; no fallback to a similar dataset.

`MODEL` defaults to `tiiuae/Falcon-H1-7B-Instruct` at the pinned public revision listed below. Override it with an absolute local snapshot path or a HF repo ID. `MODEL_REVISION` overrides the pin; for another HF ID it is required. Named HF snapshot folders record their resolved commit, while unversioned local copies record actual shard hashes, not an invented commit. Both record the config/tokenizer metadata hashes. The public pin is provenance for **this** run, not proof the historical run used it.

`transformers==5.14.1` is confirmed by the exact archived fallback source hash `36f2451a78fa1c5691ba896a4401263817646a72c5a1a8bf056aa9e8c1ad2479`; the patched hash matches `16dd8b008004f586635f4a6fda3955e0ae772c473617562f55d21494c4398f05` on Python 3.11. Runtime pins: `torch==2.8.0`, `accelerate==1.14.0`, `safetensors==0.8.0`, `huggingface-hub==1.27.0`. The package deliberately disables the optional Mamba CUDA fast path; no `mamba-ssm` or `causal-conv1d` extensions are needed. Preflight checks all 44 mixer and norm hooks on a meta model before loading weights for extraction.

Return `generations.jsonl`, `blind.jsonl`, and `manifest.json` from each job. The blind file has opaque IDs and no intervention metadata and can be read by both frozen judges; keep the shared baseline from Job 1 only. Keep `workers/` with the job to resume; changing worker count is allowed. Resume rejects a changed model/job/code/direction fingerprint and skips only completed task IDs. Clear a stale `.running` directory only after verifying that the old coordinator and its workers have exited. There is no judge invocation in this package.

## Model and runtime

- `tiiuae/Falcon-H1-7B-Instruct`, `FalconH1ForCausalLM`, hidden size 3072, BF16. [Published model config](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct/blob/41e72f27effbab80cd45b6e884688452253a3686/config.json): 44 decoder blocks, all hybrid, **Mamba-2/SSM and attention in the same block** (indices 0–43); there is no separate set of attention-only layers. `ssm_only` duplicates `all_layers` for residual CAA. HyS touches only the SSM state, not attention KV or convolution buffers. Do not reuse Qwen GDN tensors.
- Historical path: `/home/afendulevki/models/Falcon-H1-7B-Instruct`. The archived runner selects SDPA, `mamba_chunk_size=32`, single GPU, no offload, seed 20260911. `prepare_model.py` records snapshot revision, config and shard hashes in `model-ready.json`, but that receipt is absent from the final delivery. `41e72f27effbab80cd45b6e884688452253a3686` was the public HF revision observed in this audit; **not** a verified identification of the old weights.
- Historical recurrent source: worktree `falcon7b-five-rank1-clamp-20261004`, tracked commit `9fb59b3`, plus archived worktree-only `experiments/falcon7b-five-rank1-clamp-20261004/runtime_compat.py` (the final manifest records its hash). `run.py` does teacher-forced readout, rank-1 projection, bulk prefill, fixed newline bridge, first correction strength 1 and per-token soft corrections with β. `composition.py`/`layerwise_composition.py` implement per-layer RSS and Gram inverse with diagonal-scale ridge 1e-6. For single-write use the first write and omit all later corrections; a window must similarly stop writes at the defined token boundary, without claiming it resets the recurrent state.
- `runtime_compat.py` restores the norm output sequence axis and rewrites a known fallback Mamba contraction into `einsum`; the patch asserts the installed source matches. This is not a drop-in Qwen runtime. Reproduce it with the exact Transformers build or demonstrate equivalent native behavior. `worker.py` shards archived conditions across processes pinned to one GPU each. The newer Qwen launcher shards per task and merges atomically, but has not been connected to Falcon.
- Historical CAA source: worktree `falcon7b-caa-comparison-20261005`, `run.py` captures the mean over **supplied assistant tokens only** at every decoder layer and has multi-layer residual hooks. `falcon7b-caa-five-balanced-dev16-20261006` adds per-feature readout/route comparisons. These are sources to port, not proof that heterogeneous dose normalization, windows, dynamic RSS, stable task-ID resume and frozen blind export already work as a standalone Falcon package.

## Direction and donor provenance

The original 80×32 Falcon used **response-based final assistant-token states for all five concepts**, including N and P. Later `falcon7b-recurrent-prefix-contrast-repair8-20261006` implemented instruction-prefix extraction (`capture_instruction`), and `falcon7b-recurrent-prefix-lowdose8-20261006` tested lower doses after N prefix α=3, β=.25 repeatedly hit the cap. These later directions cannot be inferred from the final Falcon generations. No Falcon bank was found locally with verified tensors and manifests; plan to re-extract unless the cluster can supply matching ones.

All five **exact** donor files are available locally and match the original design SHA-256 and the Qwen article handoff. Paths share `local/gdn-handoff-20261009/article-upload/concepts/<directory>/qwen3.5-9b/gdn/rank1-clamp-rss-20261009/extraction_pairs.jsonl`.

| Tag | Directory | Pairs | Expected SHA-256 |
|---|---|---:|---|
| N | `numbered` | 256 | `ad51b461b4cdb80a7d43eaa0f31001d8c464003a7993dc9b5505e5b30b1f0c49` |
| F | `en-fr` | 128 | `d554238008026b94338e5a1b95f1a4ee660a4a391051b52610c6daa0a27f8738` |
| T | `technical` | 256 | `85b9386bdf824b9659b7a97bd53d06cfa3b547057db69f769422c16fcb535faa` |
| R | `atheistic_framing-theistic_framing` | 750 | `3b047bd69299642ce3f1728b65f7c2da559878c937c9bee1225124454c2d0fc7` |
| P | `binary_framing-probabilistic_framing` | 256 | `88b685b2913b4e4b83f2d67972ad6e80fb733e918fd8d3d5b3f24cb04faba7ee` |

New HyS protocol: N/P instruction contrast at the final cached assistant-prefix token with the exact poles in `local/gdn-handoff-20261009/source/np-donor-manifest.json`; F/T/R final supplied assistant response state. New CAA: difference of means across supplied response tokens at all 44 block outputs, excluding prefix and end marker. The complete bank should be keyed by snapshot, runtime, donor SHA, readout and layer shape; stale artifacts cannot satisfy resume.

## What failed before

The early gates hit OOM (including early chunk-32 attempts); the later two 1,280-row shards finished after the compatibility fixes. The final rank-1 recurrent clamp used all 44 blocks, `(α,β)` N=(6,.50), F=(8,.25), T=(9,.50), R=(6,.50), P=(8,.25), with a 1,024-token cap. Its user bank asks for short, familiar words and one ordinary paragraph; its system prompt adds an 80–120-word target. It is not the same protocol as current heldout32, even where IDs coincide.

The later problem was **quality**, not a crashed final job: baseline Q=5.00; T singleton Q=1.28 with 31/32 trait pass and **32/32 EOS**. Visible T cases use jargon contrary to the prompt, add unnecessary detail, or invent context (e.g. a headphone loan in an umbrella request). This supports checking lower α and β on neutral prompts; the archive cannot causally separate dose, clamp and prompt mismatch. NFTRP at λ=1 gave 0/32 Joint and Q=1.16; at λ=.75 it still gave 0/32 Joint and Q=1.22 despite 32/32 EOS. The old CAA confirm8 was a separate exploratory run with 19/64 cap stops, including 8/8 NFT and 8/8 all-five, not a matched final factorial.

## Dev, frozen sweeps and budget

`selection8`: 8/8 ask for plain/familiar words and a matter-of-fact tone. This works against T and can make R off-topic. `falcon_dev8.json` is a proposed alternative without language, list, vocabulary, or tone instructions; use an identical non-steering system prompt for both methods and baseline. Unlike the old holdout, it does not force a one-paragraph answer. Exact normalized text and ID non-overlap checked against simple50, current heldout32, selection8 and historical Falcon heldout32.

- HyS: all44 clamp uses 4 log doses × β {0.06, 0.18}; all44 single-write 8 doses, β=0 (no later writes); mid22, early_mid22 and late_mid22 use 4 doses × β {0.08, 0.22} each. N windows 28 and 48 each use 5 doses × β {0.07, 0.15}, all44. Alpha bounds N 0.15–2.5, F 0.25–5, T 0.25–5, R 0.20–4, P 0.15–3. Upper bounds are below the old response-based α values; prefix and response scales are not assumed equivalent. **1,760 interventions + 8 baseline = 1,768**. First write remains full-strength; β only controls subsequent corrections.
- CAA: all44, mid22, early_mid22, late_mid22 × natural/unit × six log doses × five traits; eight more doses each for N window 28 and P window 32 (both mid22 unit). **2,048 interventions**. Natural raw multipliers (N/F/T/R/P): 0.01–1.4 / 0.005–0.60 / 0.008–1.10 / 0.008–1.10 / 0.015–2.20. Unit total gains: 0.5–36 / 0.35–16 / 0.5–24 / 0.5–24 / 0.6–36. These are screening ranges, not measured Falcon optima. Unit divides by the square root of the number of that concept's layers. RSS recomputes on each window boundary per layer. Custom jobs can supply explicit `conditions` with heterogeneous concept specs and λ for later combination testing.
- Layer indices (inclusive): all44=0–43, mid22=11–32, early_mid22=5–26, late_mid22=17–38. All dose grids include both endpoints. Total **3,816 generations at cap 1,024**; both methods use the same eight questions. For both methods t=0 is the newline-bridge prediction of the first answer token; a window of 28 is disabled starting at t=28. It stops new writes, not already accumulated state.
- Budget projection only: **$1.25** if the old Falcon full five-trait+quality price per answer holds (`$0.345995902/1056 × 3816`). This is not a live quote or a hard ceiling; longer outputs and retries can raise cost. Before scoring, recalculate on actual lengths/provider prices; keep a hard $3.50 guard. No requests made here.

## Verification limits

CPU verification includes real Falcon prefill/bridge/cached decode on randomly initialized tiny BF16 weights, full-size meta-model hook attachment without weight download, the two frozen judge parsers, and sharding/resume with a simulated worker failure. It does not measure full-model GPU throughput, numerical parity with the old model revision, quality or VRAM headroom. For a first cluster run keep workers at 2 and inspect the first finished shards before raising concurrency.

## Stage 1.5: 650 generations; no API calls in the launcher

From the experiment directory:

```bash
MODEL=/path/to/falcon/snapshot FALCON_VECTORS=/path/to/falcon-drop1/vectors \
  GPUS=0 WORKERS_PER_GPU=3 bash jobs/run_falcon_drop1b.sh --resume
```

Use the Stage 1 model revision `41e72f27effbab80cd45b6e884688452253a3686`
(set `MODEL_REVISION` when using the Hub model ID). Pass the actual `vectors/`
directory containing `falcon_hys/` and `falcon_caa/` with their sidecar JSON
manifests. The launcher verifies all ten files against their SHA-256,
Stage 1 extraction identity, model, and donor provenance before starting jobs.
Without `FALCON_VECTORS`, set `FALCON_DONORS` to extract in the new output
directory. Do not regenerate Stage 1 vectors with different model metadata.
`OUT` optionally overrides the Stage 1.5 output root.

| Job | Generations | Purpose |
|---|---:|---|
| baselines | 98 | Frozen simple50/heldout32/independent16 with original IDs and text |
| numbered_and_leak | 232 | Shared prose baseline, 11 N points per method, three P points per method |
| probabilistic_refine | 176 | 9 HyS dose/β points and 13 CAA natural points |
| theistic_refine | 144 | 6 HyS dose/β points and 12 CAA natural/unit points |

All jobs use BF16, greedy decoding and a 1,024-token cap. Three workers share one
H100 by default; the 1–1.5 h goal requires roughly 60–90 aggregate generated
tokens/s at 500 tokens/answer, before model loads. This is a planning assumption,
not a measured H100 runtime. Run `bash jobs/run_falcon_drop1b.sh --dry-run`
without model or vectors to see the exact task counts. Keep prompt IDs and the
same system instruction/model when comparing baselines and interventions.
On a later, separately authorized judge run, all six rubrics on the 106 shared
baselines, target+Q on the other 544 outputs, and N on the 48 prose P outputs
means 1,772 calls, roughly $0.30–0.42 with a retry allowance based on Stage 1.
All six rubrics everywhere would be 3,900 calls, roughly $0.70–0.90 with a
reserve. No paid requests are made by this package.

### Why this follow-up

- All eight original development prompts invite advice, actionable options,
  or a systematic comparison. No explicit numbering request was given, but
  Falcon emitted real numbered lists in all eight. The new prose bank removes
  enumeration cues without banning lists; measure its baseline before
  interpreting N or P→N. Use paired question IDs even if the new baseline is
  not strictly zero. Do not treat enlarged held-out baseline measurements as
  a tuning split for the composition.
- HyS P at `all44 α=1.10521 β=.18`: dev-03 repeats a closing paragraph almost
  verbatim, and dev-06 alternates recycled “Conflicts of Interest” and
  “Uncertainty” sections with varied text. Neither is just a clean long answer.
  Keep 1,024 tokens; try β=.09/.12/.15 on the center and two adjacent doses.
- CAA R's clean natural point (late_mid22 α=.153487) gives 62.5%, Q=5 and
  8/8 EOS. The next natural point α=.410896 gives 100% but Q=1 and 0/8 EOS.
  Unit on early_mid22 already gives 87.5%, Q=3.875 and 8/8 EOS at the top
  gain 24, so refine on both sides. For CAA P, late_mid22 α=.811253 gives
  58.3%, Q=4.5 and 8/8 EOS, below the top α=2.2, which loses the effect and
  collapses quality. The untuned interval is between those doses, not beyond
  the maximum.

### Heterogeneous HyS for Stage 2

An explicit `conditions` entry in a `falcon_hys` job can use
`variant: "clamp"` with F at `beta: 0` (single-write, all44), R at positive
beta (mid22) and N at positive beta with `window: 28` (all44), each with its
own `layers`, `value`, and `norm_mode: "natural"`. At the bridge all overlap
directions participate in RSS and the regularized Gram solve. From t=1 onward,
beta-zero directions leave the active basis; at t=28 a 28-token N window has
expired. Each phase uses its own layer incidence, RSS and Gram fit against the
original pre-bridge cache. Use `variant: "no_rss"` for unit rescaling γ=1,
`"no_gram"` for independent diagonal corrections, or `"no_clamp"` for a
single write for the whole condition. Stage 2 job construction/launch is not
part of Stage 1.5.

## Stage 2 final: 3,580 generations on one H100

From this experiment directory, using the Stage 1 Falcon snapshot and vectors:

```bash
MODEL=/path/to/falcon/snapshot FALCON_VECTORS=/path/to/falcon-drop1/vectors GPUS=0 WORKERS_PER_GPU=3 bash jobs/run_falcon_stage2_final.sh --resume
```

The launcher pins model revision `41e72f27effbab80cd45b6e884688452253a3686`
by default, verifies all ten existing vector files, and does not re-extract
when `FALCON_VECTORS` is set. Without it, provide `FALCON_DONORS` to build
vectors in `OUT`; the default output root is
`../../runs/rebuttal-sec44-falcon-sweep/stage2-final`. Run with `--dry-run`
to print all five plans without model checks or GPU access.

| Priority | Job (job2_falcon_ prefix) | Split | n | Cap |
|---|---|---|---:|---:|
| 1 | indep16_and_beta_k1 | independent16 | 512 | 1024 |
| 2 | headtohead | heldout32 + simple50 | 720 | 2048 |
| 3 | ablations_k5 | heldout32 + simple50 | 492 | 2048 |
| 4 | heldout32_hys_lattice | heldout32 | 928 | 2048 |
| 5 | heldout32_caa_lattice | heldout32 | 928 | 2048 |

The frozen settings in `jobs/stage2_frozen_configs.json` are the ten top-ranked
selections from `falcon-drop1b-eval/stage1b_scores.json`, checked against the
report. Baselines already exist in Stage 1.5; these five jobs do not rerun
them. The 29 lattice subsets plus NFTR and NFTRP from head-to-head cover
all 31 nonempty subsets once per method on heldout32 at λ=1.

Main HyS French has β=0 after the bridge write; unified and hard use
positive β on French and include it in every later applicable layer solve.
Every matched arm uses the same first write and regularized Gram-coordinate
target. The hard continuation inverts the small coordinate response of
that Gram basis so that β=1 reaches its target up to cache precision, rather
than leaving the ridge shrinkage as a residual error. The two reduced k=1
doses use the explicitly specified rounded values, not a second rounding
at launch. Scaled hard k=5 at λ=.25 is a separate dose control; matched
hard k=5 stays at λ=.75. Use head-to-head NFTRP λ=.75 for the main reference.
No judge calls are made by this package. Return `generations.jsonl`,
`blind.jsonl` and `manifest.json` for each job; keep shards for resume.
