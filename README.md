# LLM quantization and answer stability

On an M1 MacBook Air, switching Qwen2.5-1.5B-Instruct from Q8_0 to Q4_K_M **cut file size by 41.0% and increased decoding speed by 44.0%**. The smaller model solved 40 fewer problems on GSM8K. That modest net loss hides **320 changes in correctness** across all 1,319 test questions.

| GGUF | File | Peak memory | Prompt tok/s | Decode tok/s | Latency | Exact match |
|---|---:|---:|---:|---:|---:|---:|
| Q8_0 | 1.76 GiB | 1.91 GiB | 426.6 | 26.2 | 3.96 s | 53.22% (702) |
| Q4_K_M | 1.04 GiB | 1.19 GiB | 398.5 | 37.7 | 2.82 s | 50.19% (662) |

Medians over 12 warmed, single-request trials per model with 96 output tokens each. Memory is the maximum server footprint. Startup is separate and took 2.03 s for Q8_0 and 1.26 s for Q4_K_M (medians).

![Accuracy, decoding speed, file size and memory by quantization](results/tradeoffs.png)

## Faster decoding, longer answers

For short replies under a tight memory budget, Q4_K_M had the advantage. For the full 16-slot math workload, Q8_0 finished sooner and scored higher. Q4_K_M generated **31.4% more tokens** and took **31.5 minutes** versus **25.5 minutes** for Q8_0.

![Response length distributions and time for the full GSM8K workload](results/workload.png)

## What changed on the same questions?

Switching to Q4_K_M lost 180 correct answers and gained 140. The models returned the same number on 594 questions, including 72 shared wrong answers. Agreement was **45.0% of all questions** or **63.9% of the 929 pairs with two parsed answers**.

![Paired correctness transitions and answer agreement](results/stability.png)

On **90 of the 180 losses**, Q4_K_M produced no scored number. The 256-token cap cut off 152 Q8_0 and 206 Q4_K_M responses. Another 58 and 99 respectively failed extraction. There were no timeouts. All failures counted as incorrect, so format and length affected accuracy.

## Run it

Use Apple Silicon macOS and [uv](https://docs.astral.sh/uv/). Rebuild the published figures and run the tests without model downloads.

```sh
uv sync --frozen
uv run --frozen python -m benchmark plot
uv run --frozen python -m unittest discover -s tests
```

For a full run, allow about 8 GiB plus swap headroom. The benchmark took about an hour. Preparation verifies pinned inputs and quantizes both models. The report audits raw measurements and writes to a separate folder.

```sh
uv run --frozen python -m benchmark prepare
uv run --frozen python -m benchmark pilot
uv run --frozen python -m benchmark run
uv run --frozen python -m benchmark report --out .local/report
```

Repeat a command to resume from per-question checkpoints. Incompatible runs and concurrent writers are rejected. See the [protocol and background execution instructions](METHODOLOGY.md).

## Scope and reproducibility

Apple M1 MacBook Air, 8 GiB unified memory, 7 GPU cores, macOS 27.3.1, Python 3.13.18 and llama.cpp b13885 with Metal. Both models used the same FP16 weights, ChatML prompt, 1,024-token context and verified greedy decoding. Test order was seeded and model order alternated across four blocks.

[Timing by round](results/inference.png) shows that both models slowed during sustained use. The Mac reported no thermal warnings. All fixed-work trials ran on battery, and the last Q8_0 evaluation block ended on AC power. Background load, power state, batching and the answer parser limit how broadly these measurements apply.

[Configuration](config.json) · [Per-question predictions](results/answers.csv) · [Timing trials](results/timing.csv) · [Run metadata](results/metadata.json) · [Session measurements](results/sessions.json) · [Summary](results/summary.json)

OpenAI Codex assisted with implementation, local execution, validation and documentation.
