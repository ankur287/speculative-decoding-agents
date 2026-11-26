# Speculative decoding for AI agents: what works, what fails, and why

Does speculative decoding make **agent** workloads (tool calls, JSON, long contexts) faster, and why or why not?
This repo sends fixed prompt sets to a local `llama-server` (and, optionally, MLX on Apple Silicon), with and
without speculation. It runs on any machine llama.cpp runs on (macOS, Linux, Windows; CPU, Metal, CUDA, ROCm).
It records acceptance and wall-clock timing for every request, checks that greedy outputs match exactly,
and produces the article's tables and figures.

The verdict rests on **end-to-end latency**, not on acceptance rate.

## Hardware and versions

- Any machine with enough memory for target + draft weights + KV cache. Speedups depend on the hardware,
  so every record carries a `machine` label (derived from host info, or set with `--machine` /
  `SPEC_MACHINE`), and `analysis.stats` never pools machines: with several, it writes one results tree
  per machine under `results/by_machine/`.
- Python 3.10 or 3.11 in a fresh virtual environment. See `requirements.lock`.
- Each batch writes these to `results/raw/<batch>.meta.json`: the llama.cpp build number and commit (from
  `llama-server --version`), the speculation flags resolved from `--help`, the full command line, model
  repo/file/revision, host info (CPU, memory, GPU via `sysctl` / `/proc` / `nvidia-smi`), and a thermal
  snapshot at batch start and end (`pmset -g therm`, `/sys/class/thermal`, or `nvidia-smi`).
  Report versions from those files. Do not copy them by hand.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
pip install bfcl-eval            # W3 data + W5 environments
pip install mlx-lm               # optional, Apple Silicon only: Phase 5
pip freeze > requirements.lock   # pin what you actually ran
brew install llama.cpp           # or build from source; set llamacpp.binary in configs/pairs.yaml
llama-server --help | grep -iE "draft|spec"   # check the speculation flags your build has
```

Edit `configs/pairs.yaml` to pick current model releases and pin revisions. Run
`python -m src.tokenizer_check target.gguf draft.gguf` to confirm each pair shares a tokenizer.

## Reproduce

| Phase | Command | Answers |
|---|---|---|
| 0 smoke test | `python -m src.smoke_test --run --check-tokenizer` | pipeline works |
| 1 workloads | `python -m data.build_w1_w4` then `python -m data.build_w5 --pair A` | — |
| 2 main sweep | `python -m src.run_sweep --sweep phase2 --thermal-note "plugged in, lid open"` | RQ1-RQ3 |
| 2b sampled | `python -m src.run_sweep --sweep phase2_sampled` | acceptance at T=0.7 |
| 3 n-gram | `python -m src.run_sweep --sweep phase3` | RQ4 |
| 4 bigger / other family | `python -m src.run_sweep --sweep phase4` | RQ5 |
| 5 MLX (optional, Apple Silicon) | `python -m src.run_sweep --sweep phase5` | RQ6, token classes |
| 6 prompt cache (follow-up) | `python -m src.run_sweep --sweep phase6_cache && python -m analysis.cache_followup` | does a KV prompt cache rescue W5? |
| all | `nohup ./run_all.sh &` | phases 2-5 + analysis, unattended |
| 6 analysis | `python -m src.verify_match --strict && python -m analysis.stats && python -m analysis.plots` | all |

`run_sweep` is resumable: re-run the same command and finished batches are skipped. Use `--dry-run` to see
the plan. Batches run in a seeded shuffled order. A fresh server is started for every batch, and one warm-up
request is discarded first. The process holds a sleep inhibitor while it runs (`caffeinate` on macOS,
`systemd-inhibit` on Linux; disable with `--no-keep-awake`). Configurations the
installed build cannot run (for example an n-gram mode not listed in `--help`) are skipped and logged to
`results/raw/_skipped.jsonl`. Flag names are never guessed.

## Layout

```
configs/pairs.yaml      target, draft, revisions, quant files, backend settings
configs/sweeps.yaml     configs (BASE, DRAFT-k, NGRAM-x, ...), repeats, sweeps per phase
data/build_w1_w4.py     W1-W4 JSONL with fixed seed
data/build_w5.py        replays BFCL multi-turn with the target, samples contexts
src/server.py           start/stop llama-server, health check, --help flag detection, version capture
src/client.py           one streamed request: timings, draft stats, output tokens
src/backends.py         llama.cpp backend (render -> tokenize -> timed /completion)
src/mlx_backend.py      MLX backend (stream_generate with draft model)
src/run_sweep.py        pairs x workloads x configs x repeats, resumable, shuffled
src/verify_match.py     greedy outputs vs BASE, token by token
src/smoke_test.py       Phase 0 checks
analysis/stats.py       speedup CIs, break-even fit, length buckets, drift, SUMMARY.md
analysis/agent_metrics.py time split, episode time, token classes
analysis/plots.py       figures 1-8 (PNG + SVG)
analysis/cache_followup.py  phase6_cache vs phase2 on W5: cache hit rate, speedup, fig9, SUMMARY section
results/raw_cache/      phase6_cache records (cache_prompt: true); kept out of results/raw on purpose
article/                TDS article, its figures, numbers_sources.md, extra_numbers.py
results/raw/            one JSONL (+ meta.json) per batch
figures/
tests/                  pytest suite with a fake llama-server (no models needed)
```

## Workloads

| ID | Workload | Source | Size | Max new tokens |
|---|---|---|---|---|
| W1 | Open chat | MT-Bench first turns | 80 | 512 |
| W2 | Code | HumanEval prompts | 164 | 512 |
| W3 | Single tool call | BFCL simple + multiple, tool schemas via chat template | 200 | 256 |
| W4 | Structured JSON extraction | script-generated text + JSON schema | 150 | 256 |
| W5 | Long agent context | replayed BFCL multi-turn states | 200 steps | 256 |

Every prompt is rendered by the model's own chat template (`/apply-template`, with tools) and tokenized
before the timer starts. The timed request is a streamed `/completion` with token IDs,
`cache_prompt: false`, and `top_k: 1` at temperature 0. The exception is the `phase6_cache` follow-up: sweep options
`cache_prompt: true`, `ordered: true` (episode order instead of shuffled), `tag` (batch-id suffix) and `out_dir`
(`results/raw_cache`). Its records carry `cache_prompt`, `ordered` and `server_cache_n`; `analysis.stats` skips them. Rendered samples for checking by eye are written to
`results/rendered/`.

## Metrics (one JSON line per request)

| Field | Meaning |
|---|---|
| `acceptance_rate` | `draft_n_accepted / draft_n` from llama-server `timings` |
| `mean_accepted_len` | accepted draft tokens per verification step (MLX only; llama-server does not expose steps) |
| `gen_tokens_per_s` | `predicted_n / predicted_ms` (excludes prompt processing) |
| `latency_s` | wall clock from sending the request to the final chunk. **The verdict metric** |
| `ttft_s` | time to the first streamed token |
| `output_tokens`, `output_sha256` | for the exact-match check |
| `prompt_tokens`, `n_output_tokens`, `peak_rss_bytes` | sizes and server RSS peak during the request |

Derived (in `analysis/stats.py`):

- **Speedup.** Mean BASE latency divided by mean config latency over the same prompts. Each prompt's latency
  is the median over its repeats. 95% CI from a paired bootstrap over prompts.
- **Break-even acceptance.** Fit request speedup against acceptance over all speculative requests
  (linear by default, `--fit-method loglinear` also available). Report where the fit crosses 1.0, with a
  bootstrap CI.
- Speedup by output-length bucket (from BASE's output length), and drift across repeats (flagged above 5%).
- **Time split** (`analysis/agent_metrics.py`). Prefill (`prompt_ms`) vs decode (`predicted_ms`) per workload.
  Speculation only speeds up decode, so the table reports decode speedup, end-to-end speedup, and the
  end-to-end speedup Amdahl's law predicts from BASE's time split.
- **Episode time.** W5 keeps whole BFCL multi-turn episodes; episode speedup = total BASE time / total config
  time over all steps of a task, CI over episodes.
- **Token classes** (MLX only, it marks each token as drafted or not). Share of JSON structure, function-name
  and argument-value tokens that the draft supplied.

MLX does not report proposed draft tokens, so MLX acceptance is left empty rather than estimated.

## Notes for the article

- **Server vs CLI gap.** `llama-server` has been reported to draft fewer tokens and run 10-15% slower than
  the speculative CLI (llama.cpp #12968). We use the server because that is how agents run.
- **Metal overhead.** Speculation can be slower than BASE at any acceptance (llama.cpp #23752). That is a
  valid result.
- **Any greedy mismatch vs BASE is a bug to investigate.** `verify_match --strict` exits non-zero on one.
- RSS on unified-memory machines (Apple Silicon) only approximates footprint, because GPU buffers share it.

## Tests

```bash
pytest -q                 # everything; integration tests start tests/fake_llama_server.py
pytest -q -m "not integration"
```

The fake server implements the llama-server endpoints used here: chunked SSE streaming, `timings` with
draft stats, and `--help`/`--version` in both old and new flag styles. So the whole pipeline (sweep, verify,
stats, plots) is tested without models or a GPU.
