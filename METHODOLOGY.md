# Measurement protocol

## Inputs

- The [Qwen2.5-1.5B-Instruct GGUF release](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) supplies the FP16 source under Apache 2.0. Both files come from separate invocations of [llama-quantize](https://github.com/ggml-org/llama.cpp/blob/b13885/tools/quantize/README.md) with four threads and default tensor policies. Q4_K_M uses mixed tensor precisions, so file size does not halve.
- [OpenAI's GSM8K](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) is MIT licensed. IDs are zero-based JSONL line numbers within each split. Only model predictions, counts, flags and measurements are published.
- [Preparation](benchmark/prepare.py) pins SHA-256 digests for the arm64 [llama.cpp build](https://github.com/ggml-org/llama.cpp/releases/tag/b13885), data files, FP16 input and quantized outputs. The original weights, local binaries and raw generations stay under the ignored `.local/` directory.

## Evaluation

Training examples 0–31 exercised the pilot. The pilot compared prompt verbosity and batching costs before fixing [the configuration](config.json). The test split had no role in prompt selection. Each prompt contains the system instruction and an unmodified question, with no worked examples or reference solution. The runner verifies its ChatML formatting against the embedded template via [the server API](https://github.com/ggml-org/llama.cpp/blob/b13885/tools/server/README.md).

The runner checks 29/29 layers on Metal, Flash Attention, 1,024 tokens per slot and the expected GGUF type. Requests use only the top-k sampler with k = 1, temperature 0, no repetition penalty and seed 2026. The [pinned sampler implementation](https://github.com/ggml-org/llama.cpp/blob/b13885/common/sampling.cpp) selects the greedy path with these settings. Every response must confirm the requested settings and zero cached prompt tokens. The runner disables prompt reuse and context shifting. It uses four threads and logical and physical batch sizes of 512.

A seeded permutation assigns all 1,319 test IDs to four disjoint blocks. Within each block the two models receive the same ordered ID list, with 16 concurrent slots for answer collection. The first model alternates by block. Continuous batching can change floating-point rounding even under greedy decoding. Each test question runs once per model.

### Scoring

The [scorer](benchmark/scoring.py) reads the reference after the final `####`. It prefers a marked or boxed prediction, then an explicit answer phrase, then the final line or right side of its last equals sign. It accepts a single unambiguous number, handles common currency and unit text, normalizes grouped digits and Unicode minus signs, and compares decimal and fractional values as exact rationals. A percent sign is a unit, so `50%` yields 50. There is no tolerance or unit conversion.

A 256-token limit, context truncation, socket timeout or unparseable response earns zero credit and has no comparable answer. The conservative rule can reject valid reasoning. Server failures or configuration drift stop execution for recovery. No missing row can pass report validation.

- Exact match divides each model's correct count by all test IDs.
- Overall agreement divides equal, nonmissing answers by all IDs. Conditional agreement uses only pairs with two parsed numbers. A shared wrong number counts as agreement.
- A loss means Q8_0 was correct and Q4_K_M was wrong. A gain is the reverse. Gains minus losses must equal the difference in correct counts. Both-wrong includes failures.

## Performance

Each of four rounds starts a fresh single-slot server per model, warms it with training ID 100 for 32 tokens, then measures training IDs 10, 11 and 12 in order. All timed completions generate exactly 96 tokens with EOS ignored. The 16-slot quality run separately uses normal EOS stopping and its own warm-up. These fixed-work timings exclude evaluation traffic.

| Quantity | Definition |
|---|---|
| Startup | Median wall time from process launch to the first healthy response. Includes server initialization and built-in warm-up. OS file caches may be warm. |
| Prompt rate | Median of 12 per-request rates, prompt tokens divided by prompt seconds. |
| Decode rate | Median of 12 per-request rates. This build counts the first output token in prefill, leaving 95 decode steps divided by decode seconds. |
| Latency | Median client time from sending a local completion request to receiving and decoding its full JSON response. Includes prefill and generation. |
| Output length | Mean server-reported generated tokens for test responses with token counts. Includes generations stopped at the limit. |
| Evaluation time | Sum of the four 16-slot test blocks per model, including dispatch and per-example writes. Excludes startup, warm-up and the separate timed trials. With incomplete session logs this total is omitted. |
| File size | GGUF bytes divided by 2³⁰. |
| Peak memory | Largest single-slot server lifetime physical footprint observed before shutdown, read via macOS `proc_pid_rusage` v4. Direct loading avoids omitting memory-mapped weights. Includes process overhead and excludes other apps. This is neither total system RAM nor a separate GPU allocation. |

The fanless laptop may throttle. Order alternation distributes run position across models, while per-session power and thermal snapshots and individual trials expose variation. These checks cannot guarantee identical clocks or background load. Results describe this device, build and workload.

## Recovery and inspection

Run from the repository root. Use `uv run --frozen python -m benchmark run --background` to detach. Inspect `.local/logs/run.log`, `.local/run.lock` (last runner PID) and `.local/server.json` (active server). The runner inhibits idle sleep while active. Closing the lid can still suspend work.

Reissue the same run command after interruption. A process lock rejects overlapping writers. Immutable per-ID files are linked into place only after flushing to disk. A matching manifest is required, covering the environment, engine, models, data, settings and question order. Completed requests, including scored failures, are skipped. To deliberately start a different experiment, use `--name NAME` with both `run` and `report`. The output folder can be set with `--out PATH`.

The [audit](benchmark/verify.py) rereads local generations, reapplies the shared extraction rule, then independently compares predictions to references and reconstructs the transition matrix. It checks full ID coverage, timing observations, memory, model bytes and rates recomputed from counts and milliseconds. Run `uv run --frozen python -m benchmark verify --out .local/report` after generating a local report.
