# Hybrid Steering

## Latest experiment: language sweep first

**Priority 1:** run the [Arabic/French language experiment](experiments/pipeline/LANGUAGE.md) on Qwen3.5-9B and Falcon-H1-7B. Use **independent single-GPU workers, no TP**, with automatic measured batching on the available H100-class GPUs.

```bash
bash experiments/pipeline/run_latest.sh
```

The command prepares inputs, screens the exact 134 strengths on 50 neutral prompts, freezes four selected scales per method, then runs full IFEval. Judge expression is scored through the existing Judge; the command explicitly enables API requests using existing credentials. Results: **Pareto PNG/SVG and CSV for every measurement** under `runs/language-priority/`. Read [the complete procedure and Claude prompt](experiments/pipeline/LANGUAGE.md). Run this before the older Numbered/Theistic TP workflow.


One package for steering hybrid language models through their Gated DeltaNet
recurrent state, then scoring the result.

A direction is the mean of `target - source`. Positive `scale` moves the state
toward the target. Natural languages are detected locally. Other concepts use
the steering judge and the guides in `concepts/features.yaml`.

## Alpaca style training pairs and judges

[Benchmark data and scoring guide](judge/alpaca-styles-20261126/README.md) for Numbered, Technical, Theistic and Probabilistic steering. Each concept has 150 paired DeepSeek answers to the same 150 Stanford Alpaca tasks. The release includes the original user prompts, separate generation instructions, the five DeepSeek judge prompts on the 0–2 scale, and the deterministic Numbered scorer.

## Setup

```bash
uv sync --extra dev
```

CUDA kernels (`causal-conv1d`, `flash-linear-attention`) are optional:

```bash
uv sync --extra dev --extra fast-kernels
```

## Use

```python
from hybrid_steering import Runner, collect_direction, gdn_layers, load_runtime

model, tokenizer = load_runtime("tiny")  # or "Qwen/Qwen3.5-9B"
layers = gdn_layers(model)
runner = Runner(model, tokenizer, layers)
collected = collect_direction(
    runner,
    [("Target text.", "Source text.")],
)
runner = Runner(model, tokenizer, layers, collected.delta, normalize=True)
tokens = runner.generate(["Describe the weather."], scale=1.0, prompt_position=-1)
```

`prompt_position` counts real prompt tokens: `0` is the initial state, `-1` is
the last prompt token, `None` leaves the prompt alone. `generation_period`
re-applies the direction during decoding.

## Direction

```bash
uv run hybrid-direction --concept en-ru --output runs/directions/en-ru
```

`--jsonl` reads local pairs instead of the Hub. `positive_text` is the target
and `negative_text` is the source. Experiments load `runs/directions/en-ru/direction`.

## Experiments

Each steering experiment has `run.py` (generate and score) and `report.py`
(summarize the rows). See `experiments/README.md`.
The configured IFEval, HumanEval, and Judge sweep pipeline is described in
[`experiments/pipeline/README.md`](experiments/pipeline/README.md).

## Judge

Steering runs score non-language concepts with `score_steering`. The judge sees
the prompt and the answer. It does not see the steering method. Set
`OPENAI_BASE_URL` and `OPENAI_API_KEY`. OpenRouter uses
`https://openrouter.ai/api/v1`. A self-hosted vLLM server uses its `/v1` URL.
`config/judge.yaml` is the model id that endpoint expects.

## Mixed-scale blind evaluation

The Steering Judge package lives in [judge/](judge/README.md). The current default uses the concrete versioned rubrics, including the updated multilingual Technical boundary. Historical resources and reported scores remain reproducible through explicit resource selection. Scoring retains top-10 logprobs and continuous normalized strength; human calibration is ongoing.

## November Qwen benchmark

The [November Pareto benchmark](experiments/pareto-benchmark/README.md) reproduces the staged layer and strength search for four styles and four languages, followed by the frozen six-suite test.
