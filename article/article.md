# Speculative Decoding Makes Tool Calls Faster. Agents Are a Different Story.

Speculative decoding made structured outputs up to 1.7 times faster and long agent loops slower, until I turned on the prompt cache.

<p align="center"><img src="figures/header.png" alt="A small amber robot on a crate suggests the tokens of a JSON tool call in a speech bubble to a big navy robot, which checks them: four ticks and one cross" width="560"></p>
*Speculative decoding: a small draft model suggests the next tokens, and the big model checks them in one pass, keeping four and rejecting one. Image by author.*

<!-- Suggested tags: Speculative Decoding, LLM Inference, AI Agents, llama.cpp, Local LLM -->
<!-- Every number in this article is mapped to its source file in article/numbers_sources.md -->

Speculative decoding benchmarks usually report generation speed in tokens per second. An agent step spends its time differently: it first reads its whole context (prefill) and then writes a short answer (decode), and speculative decoding only speeds up the second part. I measured both parts on five workloads. The outputs agents produce most often (tool calls, JSON and code) got 1.4 to 1.7 times faster end to end, chat got 1.19 times faster, and replayed multi-turn agent steps with 4,000-token contexts got 6% slower. Amdahl's law, applied to each workload's prefill share, predicts all of these numbers to within 0.011.

If you run a local model behind an agent framework, this tells you when to turn on a draft model, which in llama-server is a change to the command line. The answer depends on how your requests split their time between reading and writing, and the acceptance rate the server prints says little about that split. The evidence below comes from 29,854 timed requests on two model families and two inference engines, plus 832 more in a follow-up with the prompt cache that real agents use. That follow-up turned the 6% loss on agent steps into a 10% gain. The code to run the same check on your own hardware is at the end.

<p align="center"><img src="figures/opening.png" alt="A tiny robot on a desk holds up glowing cards to a big robot that is reading beside a towering stack of papers" width="560"></p>
*The draft model offers to finish the sentence. The target is still reading. AI-generated image by the author.*

## How a draft model saves time

A large target model produces one token per forward pass. On a laptop or a single GPU, each pass is limited by how fast the weights can be read from memory, so the arithmetic units sit partly idle. Speculative decoding [1, 2] uses a small draft model to guess the next k tokens, then runs the target once over all k guesses. The target keeps the longest prefix it agrees with and adds one token of its own. With greedy decoding the result is, in principle, exactly what the target would have written alone, which is why the method is called lossless. The speedup depends on how many guesses the target accepts (the acceptance rate) and on how much a verification pass costs compared with a normal one.

<p align="center"><img src="figures/draft_verify.png" alt="A small figure lays amber tiles; a larger figure walks on the first three, lifts out the fourth and puts down a teal tile of its own" width="460"></p>
*A small draft model lays down guesses; the target checks them in one pass, keeps the ones it agrees with and replaces the first wrong one with its own token. AI-generated image by the author.*

One greedy step looks like this (simplified; the real loop lives inside llama.cpp):

```python
def speculative_step(target, draft, context, k=4):
    # 1. the draft guesses k tokens, one cheap forward pass each
    guesses = []
    for _ in range(k):
        guesses.append(draft.next_token(context + guesses))

    # 2. one target pass scores all k positions at once and returns
    #    the token the target itself would pick at each of k + 1 positions
    picks = target.next_tokens(context, guesses)

    # 3. keep guesses up to the first disagreement, then add the target's own token
    n = 0
    while n < k and guesses[n] == picks[n]:
        n += 1
    return guesses[:n] + [picks[n]]   # always at least one new token
```

When the draft is right, one target pass yields up to k + 1 tokens. When it is wrong on the first guess, the step yields one token and the draft's work was wasted.

## How I measured it

I used llama-server from llama.cpp [5] (build 11960), since most local agents call a model over HTTP with one request per step. The main pair (A) is Qwen3-8B at 4-bit (Q4_K_M) as the target and Qwen3-0.6B (Q8_0) as the draft [4], with thinking turned off. I repeated the core sweep with Llama-3.1-8B-Instruct and Llama-3.2-1B-Instruct (pair C) to check that the results hold outside the Qwen family, and I ran pair A through MLX, Apple's array framework, which has its own draft-model support.

| ID | Workload | Source | Prompts | Max new tokens |
|---|---|---|---|---|
| W1 | Open chat | MT-Bench first turns [6] | 80 | 512 |
| W2 | Code | HumanEval prompts [7] | 164 | 512 |
| W3 | Single tool call | BFCL simple and multiple [8] | 200 | 256 |
| W4 | JSON extraction | generated text plus a JSON schema | 150 | 256 |
| W5 | Long agent context | 208 steps from 22 replayed BFCL multi-turn episodes | 208 | 256 |

For W5 I ran BFCL multi-turn tasks with the target model, executed its tool calls in the BFCL environments, and saved the context at every step. Each W5 request is one saved state: system prompt, tool schemas, the conversation so far and the tool results. The mean W5 prompt is 4,085 tokens, and the mean answer is 48 tokens.

Every prompt is rendered with the model's own chat template and tokenized before the timer starts, so the clock only covers what an agent waits for. The timed part is one streamed request:

```python
# before the clock: render with the model's own template (tool schemas included), then tokenize
prompt = post("/apply-template", {"messages": messages, "tools": tools,
                                  "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
tokens = post("/tokenize", {"content": prompt})["tokens"]

t0 = time.perf_counter()
stream = requests.post(f"{url}/completion", stream=True, json={
    "prompt": tokens, "n_predict": max_new_tokens,
    "temperature": 0, "top_k": 1,      # greedy
    "cache_prompt": False,             # every request pays its full prefill
    "stream": True, "return_tokens": True,
})
# ...read the SSE chunks; the last one carries timings:
# prompt_ms, predicted_ms, draft_n, draft_n_accepted
latency_s = time.perf_counter() - t0
```

BASE is the target alone; DRAFT-k adds the draft model with up to k drafted tokens per step. Each configuration ran every prompt three times (twice for the Llama and MLX runs) on a fresh server in a shuffled order. The verdict metric is wall-clock latency per request, from sending it to receiving the last token. Speedup is mean BASE latency divided by mean speculative latency on the same prompts, with a 95% bootstrap confidence interval over prompts. Each prompt's latency is the median of its repeats, and the bootstrap resamples prompts in pairs, so a prompt always meets its own baseline:

```python
def bootstrap_ratio_ci(base, spec, n_boot=2000, seed=0):
    base, spec = np.asarray(base), np.asarray(spec)       # one value per prompt, same order
    point = base.mean() / spec.mean()
    idx = np.random.default_rng(seed).integers(0, len(base), size=(n_boot, len(base)))
    ratios = base[idx].mean(axis=1) / spec[idx].mean(axis=1)
    return point, *np.percentile(ratios, [2.5, 97.5])
```

The machine was an Apple M5 Pro laptop with 48 GB of unified memory. Absolute speeds and the size of each gain will be different on your hardware, which is why the last section shows how to measure them.

## Experiment 1: which agent outputs get faster?

![End-to-end speedup by workload](figures/fig2_verdict.png)

*Figure 1. End-to-end speedup of DRAFT-4 over BASE for pair A (Qwen3-8B with Qwen3-0.6B). The dashed line marks no change. Image by author.*

With k = 4, code generation ran 1.72 times faster than the target alone, JSON extraction 1.65 times and single tool calls 1.41 times. Chat gained 1.19 times. The long agent contexts of W5 ran at 0.94 times the speed of BASE (95% CI 0.93 to 0.95), so each step took about 6% longer.

For the first four workloads, acceptance rates follow the same order. The draft's guesses were accepted for 95% of JSON tokens, 92% of tool-call tokens and 88% of code tokens, against 49% for chat. Structured output is predictable: braces and quotes, key names copied from a schema, argument names copied from a tool definition. Punctuation does not explain all of it, though. MLX marks each output token as drafted or not, and in tool calls the draft supplied 79% of the structure tokens and 78% of the argument-value tokens.

W5 breaks the pattern. Its acceptance rate was 66%, well above chat's, and it was still the only workload that got slower.

## Why the agent steps got slower

Speculation shortens decode. It leaves prefill alone, and the draft model adds a small prefill of its own because it has to read the prompt too. The end-to-end gain is therefore capped by the share of time spent decoding. This is Amdahl's law [3]:

```
predicted speedup = (P + D) / (P' + D / s)

P   BASE prefill time (reading the prompt)
D   BASE decode time (writing the answer)
P'  prefill time with speculation (target and draft both read the prompt)
s   decode speedup from speculation
```

Read it as follows: take a normal request, keep its prefill time (slightly larger, because of the draft), divide only its decode time by the speculative speedup, and compare the new total with the old one. All four inputs come straight from the `timings` object llama-server returns (`prompt_ms` and `predicted_ms`), so the check takes a few lines. Here it is with the measured means for a tool call (W3) and an agent step (W5):

```python
def amdahl(P, D, P_spec, s):
    """End-to-end speedup when only decode gets s times faster."""
    return (P + D) / (P_spec + D / s)

# seconds per request, pair A, DRAFT-4 (results/tables/time_split.csv)
amdahl(P=0.31, D=0.72, P_spec=0.32, s=1.75)   # W3 tool call  -> 1.41  (measured 1.41)
amdahl(P=3.33, D=0.97, P_spec=3.71, s=1.16)   # W5 agent step -> 0.94  (measured 0.94)
```

In W5 the draft's own prefill adds 0.39 seconds per step, while the faster decode saves only 0.13 seconds. That difference is the whole slowdown.

![Where the time goes](figures/fig6_time_split.png)

*Figure 2. Left: share of BASE request time spent in prefill and decode. Right: decode-only speedup (light), measured end-to-end speedup (dark) and the Amdahl prediction (black tick) for DRAFT-4. Image by author.*

A chat request spends 2% of its time in prefill, so its 1.19 times decode speedup arrives almost intact at 1.19 times end to end. A tool call spends 30% of BASE time in prefill, and its 1.75 times decode speedup shrinks to 1.41 times. A W5 agent step spends 77% of its time reading a 4,000-token context before writing a short reply. Its decode got 1.16 times faster, the draft's extra prefill cost more than that saved, and the step ended at 0.94 times. Over all 29 speculative configurations of pair A at temperature 0 on llama.cpp, including the n-gram modes below, the Amdahl prediction was at most 0.011 away from the measured speedup.

One objection is that W5 might simply be a harder decoding task. That is partly true: its decode speedup (1.16 times) is well below W3's (1.75 times), even though both produce tool calls. W5 replies mix tool calls with prose for the user, which the draft predicts less well. But even with W3's decode speedup, a 77% prefill share (plus the draft's extra prefill) would have left W5 at about 1.01 times end to end. Long contexts hurt twice: decode gains less, and that smaller gain applies to a smaller part of the request.

Whole episodes show the same result. Summed over the steps of each of the 22 BFCL tasks, DRAFT-4 took 0.94 times as long as BASE (95% CI 0.93 to 0.95), and 2 of the 22 tasks finished faster. On average, speculation added 2.6 seconds to a 41-second task.

## Experiment 2: what if the agent reuses its cache?

Every request in the main sweeps set `cache_prompt: false`, so each W5 step re-read its full context. Real agents rarely run that way. A real agent sends step 5 right after step 4, and llama-server can keep the key-value (KV) cache of the previous request and process only the tokens after the longest shared prefix. If that removes most of the prefill, Amdahl's law says decode will dominate again, and speculation should start to pay.

<p align="center"><img src="figures/cache_reread.png" alt="Left: a figure re-reads a tall stack of papers before writing a small card. Right: the stack is tied off and only the top sheet is read" width="460"></p>
*Without a prompt cache, every agent step re-reads its whole history before writing a short answer. With the cache, only the newest tool result is read. AI-generated image by the author.*

To test this, I replayed the same 208 W5 steps in agent order, episode by episode and step by step, with `cache_prompt: true` on one server per run, for BASE and DRAFT-4, twice each. llama-server reports how many prompt tokens it actually processed (`prompt_n`) and how many it reused (`cache_n`), so I could measure the cache hit rate directly instead of assuming it:

```python
# same request as before, but keep the KV cache between agent steps
body["cache_prompt"] = True

# after an episode: share of prompt tokens the server did not have to compute
processed = sum(r["timings"]["prompt_n"] for r in step_responses)
total     = sum(len(tokens) for tokens in step_prompts)
hit_rate  = 1 - processed / total
```

The cache served 92.8% of all prompt tokens. After the first step of an episode, a step processed 89 tokens on average out of 4,136 (97.8% reused). First steps reused 44%, which is whatever system prompt and tool schema they happened to share with the end of the previous episode.

In all 186 step-to-step transitions of a run, reuse stopped exactly 4 tokens before the end of the previous prompt. With thinking turned off, Qwen3's chat template ends the generation prompt with an empty `<think></think>` block, but drops that block when it renders the same assistant turn as history. You can find this kind of break by comparing token IDs directly:

```python
def shared_prefix(prev_tokens, next_tokens):
    n = 0
    for a, b in zip(prev_tokens, next_tokens):
        if a != b:
            break
        n += 1
    return n

# previous prompt + the answer it produced, against the next step's prompt
n = shared_prefix(prev_prompt + prev_answer, next_prompt)
print(len(prev_prompt) - n)   # 4 on every Qwen3 step: the dropped empty think block
```

The prefix match breaks there, so the model re-reads its own previous answer on every step. With 48-token answers the cost is small, but a template that rendered history as an exact prefix would save it.

I also checked whether the draft model reuses its context or re-reads everything. In llama-server's timings the speculative prefill includes the draft's own prefill. That made speculative prefill 1.12 times BASE's without the cache and 1.11 times with it. If the draft had re-read its full 4,000-token context while the target used the cache, the ratio would have jumped above two, since the draft's full prefill (about 0.39 seconds per step uncached) is larger than BASE's whole cached prefill (0.30 seconds). So the draft's context is reused as well.

![Prompt cache follow-up](figures/fig9_prompt_cache.png)

*Figure 3. Left: mean time per W5 step, split into prefill and decode, with and without the prompt cache. Right: DRAFT-4 speedup over BASE per step and per episode, with 95% CIs. Image by author.*

The results:

| W5, pair A | Without cache | With cache |
|---|---|---|
| BASE mean step time | 4.32 s | 1.29 s |
| BASE prefill share | 77% | 23% |
| DRAFT-4 decode speedup | 1.16x | 1.19x |
| DRAFT-4 speedup per step | 0.94x (0.93 to 0.95) | 1.10x (1.06 to 1.14) |
| DRAFT-4 speedup per episode | 0.94x (0.93 to 0.95) | 1.10x (1.05 to 1.14) |
| Episodes faster with DRAFT-4 | 2 of 22 | 18 of 22 |
| Amdahl prediction | 0.94x | 1.11x |

The prediction held. With the prompt cache, prefill dropped from 77% to 23% of a step, and speculation went from a 6% loss to a 10% gain, saving 1.1 seconds on a 12-second task. Amdahl's law predicted 1.11 times from the new time split, and the measured value was 1.10 times.

The cache itself did far more than speculation. With the cache alone, BASE steps ran 3.36 times faster than uncached BASE. Cache and speculation together ran 3.70 times faster. So if your agent server re-reads its context on every step, fix that first. Speculation then adds about 10%, which is still well short of the 1.41 times that single tool calls get, because 23% of the time is still prefill and W5's decode speedup is lower than W3's.

## Experiment 3: can the agent copy from its own context instead?

llama.cpp also offers speculation without a draft model: it looks up n-grams in the text it has already seen and proposes their continuation. That should suit agents that echo tool outputs back, and it needs no second model. It is one flag:

```bash
# no draft model: propose continuations of n-grams already in the context
llama-server -m Qwen3-8B-Q4_K_M.gguf -ngl 99 -c 32768 -np 1 --jinja --spec-type ngram-mod

# draft model and n-gram lookup together
llama-server -m Qwen3-8B-Q4_K_M.gguf -ngl 99 -c 32768 -np 1 --jinja \
  -md Qwen3-0.6B-Q8_0.gguf --spec-draft-n-max 4 --spec-type draft-simple,ngram-mod
```

On this data it changed almost nothing. The best mode, `ngram-mod`, gave 1.00 times on tool calls, 1.00 times on JSON extraction and 1.03 times on W5 (uncached). Combining it with the draft model matched the draft model alone on tool calls and JSON (1.41 and 1.65 times). These outputs are short and mostly new text, so there is little to copy.

## How high does acceptance need to be?

![Speedup against acceptance](figures/fig3_break_even.png)

*Figure 4. Per-request speedup against acceptance rate for all pair A speculative requests, with the fitted line and its crossing of 1.0. Image by author.*

If the acceptance rate your server prints is all you can see, how high does it need to be? A linear fit of per-request speedup against acceptance, over all pair A speculative requests, crosses 1.0 at an acceptance rate of 0.43 (95% CI 0.42 to 0.44):

```python
# one point per speculative request: (draft_n_accepted / draft_n, BASE latency / its latency)
slope, intercept = np.polyfit(acceptance, speedup, 1)
break_even = (1.0 - intercept) / slope        # acceptance where the line crosses speedup = 1
```

For the Llama pair, whose 1B draft is relatively more expensive, it crosses at 0.60. The fit is loose (R² of 0.42 for pair A) because a request's prefill share moves its speedup as much as acceptance does. Use it as a floor for decode-heavy requests: with a draft under a tenth of the target's size (0.6B for 8B here), acceptance below about 0.45 is unlikely to pay, and with a draft an eighth of the size (1B for 8B), acceptance below about 0.6.

## How many tokens should the draft guess?

![Speedup against draft length](figures/fig4_k_sweep.png)

*Figure 5. End-to-end speedup against the maximum number of drafted tokens k, per workload, pair A. Image by author.*

Longer drafts help only while the draft keeps guessing right. On JSON extraction, k = 8 (1.68 times) edged out k = 4 (1.65 times), and on tool calls they tied (1.42 and 1.41 times). On chat, k = 8 already lost (0.85 times), and k = 16 more than halved speed (0.45 times), because every rejected guess still costs verification work. By geometric mean across workloads, k = 4 and k = 8 were the best two settings; for mixed traffic, k = 4 is the safer default.

## Does temperature change the picture?

Most speedup numbers are reported at temperature 0. Many agents run there, but not all. At temperature 0.7, the DRAFT-4 speedups hardly moved: 1.42 times on tool calls, 1.66 on JSON, 1.72 on code and 1.15 on chat. Tool calls are confident predictions. At temperature 0.7, BASE produced exactly the greedy output for 196 of the 200 tool-call prompts, but for only 5 of the 80 chat prompts.

## When lossless still changes the output

In theory, greedy speculative decoding returns the same tokens as the target alone. In practice, 1,349 of the 20,390 outputs I compared differed from BASE somewhere. Most were in chat: about half of pair A's W1 outputs differed at every k, against 9% of its W2 outputs and 8% of its W5 outputs, and none of its tool calls or JSON outputs on llama.cpp.

I probed 300 of the chat cases. At the first token where the two outputs diverge, I re-ran the target over the shared prefix in one batch and read its probabilities:

```python
i = next(j for j, (a, b) in enumerate(zip(base_tokens, spec_tokens)) if a != b)
r = requests.post(f"{url}/completion", json={
    "prompt": prompt_tokens + base_tokens[:i],   # everything both runs agree on
    "n_predict": 1, "temperature": 0, "top_k": 1,
    "n_probs": 3, "cache_prompt": False,
}).json()
top = {t["id"]: t["logprob"] for t in r["completion_probabilities"][0]["top_logprobs"]}
gap = abs(top[base_tokens[i]] - top[spec_tokens[i]])   # near-tie if below 0.2
```
 In 286 cases the two candidate tokens were a near-tie (log-probability gap below 0.2, median 0.03), and the batched pass picked the token from the speculative output. Verification evaluates several tokens in one batch while a normal decode step evaluates one, so the two paths use different kernels and summation orders. When two tokens are almost equally likely, that tiny numerical difference decides between them, and after one flip the texts continue differently.

The other 14 cases come from only two divergence points, repeated across configurations and repeats. One is nearly a tie (a gap of 0.27 between " two" and " first"). The other is not. In a Markdown table separator, the batched pass prefers a seven-dash token with a probability of about 0.83, while the one-token BASE path wrote the eight-dash token. The batched pass agrees with the speculative output there as well, so the draft did not slip in a token the target rejects. But a gap that large is more than I would expect from summation order, and I have not found the cause. If you need reproducible outputs, for tests or for caching by output hash, compare speculative runs with speculative runs.

## Does it hold for Llama and MLX?

The Llama pair showed the same split with smaller gains: 1.42 times on code, 1.40 on JSON, 1.20 on chat, 1.17 on tool calls and 0.90 on W5. For Llama, tool calls gained slightly less than chat: its acceptance on tool calls (83%) was lower than Qwen's (92%) and its chat acceptance (67%) higher. Its draft is larger relative to the target (1B against 8B), so each guess costs more, which also explains its higher break-even acceptance.

MLX gave pair A larger gains on W1 to W4: 1.96 times on code, 1.87 on JSON, 1.56 on tool calls and 1.38 on chat. MLX uses its own 4-bit weights for both models, so this compares two sets of model files as well as two engines. The engine raised every speedup by 0.16 to 0.24 times and kept the order of the workloads. I did not run W5 on MLX.

MLX is also where the structure-versus-values split in Experiment 1 comes from, because `mlx_lm` flags every generated token that came from the draft:

```python
from mlx_lm import load, stream_generate

model, tokenizer = load("mlx-community/Qwen3-8B-4bit")
draft, _ = load("mlx-community/Qwen3-0.6B-4bit")

from_draft = []
for resp in stream_generate(model, tokenizer, prompt, max_tokens=256,
                            draft_model=draft, num_draft_tokens=4):
    from_draft.append((resp.text, resp.from_draft))
# label each token as JSON structure, key name or argument value, then average from_draft per label
```

## Limitations

- One machine. Apple Silicon has unified memory and its own balance of bandwidth and compute. On a discrete GPU the prefill share and the cost of a verification pass will differ, and so will the crossing points.
- llama-server, not the command-line tool. Users have reported that the server drafts fewer tokens and runs 10 to 15% slower than llama.cpp's speculative example [9], and a 2026 report found that multi-token-prediction speculation lost throughput at every configuration on Apple's Metal backend [10], a different method from the draft model used here but a reminder that the backend matters. I measured the server because agents call servers.

## Run the check on your own agent

A draft model in llama-server takes a few extra flags. Flag names have changed across builds, so check `llama-server --help | grep -i draft` first.

```bash
# target alone
llama-server -m Qwen3-8B-Q4_K_M.gguf -ngl 99 -c 32768 -np 1 --jinja

# with a draft model, up to 4 drafted tokens per step
llama-server -m Qwen3-8B-Q4_K_M.gguf -ngl 99 -c 32768 -np 1 --jinja \
  -md Qwen3-0.6B-Q8_0.gguf -ngld 99 \
  --spec-draft-n-max 4 --spec-type draft-simple   # older builds: --draft-max 4
```

The draft has to share the target's tokenizer, which in practice means the same model family. `-np 1` keeps a single slot, so requests run one at a time, the way a single agent uses the server and the way the prompt cache can be reused from one step to the next.

Each `/completion` response includes a `timings` object. These fields are enough to decide whether speculation helps your workload:

```python
import time
import requests

def timed_completion(prompt, url="http://127.0.0.1:8080", cache=True):
    t0 = time.perf_counter()
    r = requests.post(f"{url}/completion", json={
        "prompt": prompt, "n_predict": 256, "temperature": 0, "top_k": 1,
        "cache_prompt": cache,  # reuse the KV cache of the previous request
    }).json()
    t = r["timings"]
    return {
        "latency_s": time.perf_counter() - t0,  # what your agent waits for
        "prefill_ms": t["prompt_ms"],           # reading the prompt
        "decode_ms": t["predicted_ms"],         # writing the answer
        "tokens_processed": t["prompt_n"],      # prompt tokens actually computed
        "tokens_reused": t.get("cache_n"),      # prompt tokens served from the cache
        "acceptance": (t["draft_n_accepted"] / t["draft_n"]) if t.get("draft_n") else None,
    }
```

Send the prompts your agent actually sends, in the order it sends them, once to each server, and compare mean latency. Then compute the prefill share, P / (P + D), from the BASE run. Above about one half, speculation will not pay unless the decode speedup is large. Below a tenth, you will keep most of the decode speedup end to end. Check `tokens_reused` too: if it is near zero on step 2 of an agent loop, the prompt cache is not working, and that costs more than any draft model can save.

## Conclusion: what I'd change on an agent server

Speculative decoding helps agents when they write structured text. Tool calls, JSON and code ran 1.4 to 1.7 times faster with a 0.6B draft for an 8B target, and the gain held for a second model family, a second engine and temperature 0.7. It hurt when agents re-read long contexts: at 4,000 tokens per step, prefill took 77% of the time, and the extra draft model made each step 6% slower. With the prompt cache on, prefill fell to 23% of a step, and the same draft model made agent episodes 10% faster, on top of the 3.4 times the cache gave by itself. To decide for your own setup, measure the prefill share of your requests and run it through Amdahl's law; the acceptance rate alone does not show it.

The code, prompt sets, raw results and figures are here: https://github.com/ankur287/speculative-decoding-agents

## References

[1] Y. Leviathan, M. Kalman and Y. Matias, Fast Inference from Transformers via Speculative Decoding (2023), ICML 2023

[2] C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre and J. Jumper, Accelerating Large Language Model Decoding with Speculative Sampling (2023), arXiv:2302.01318

[3] G. M. Amdahl, Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities (1967), AFIPS Spring Joint Computer Conference

[4] Qwen Team, Qwen3 Technical Report (2025), arXiv:2505.09388

[5] G. Gerganov and contributors, llama.cpp (2023), GitHub repository ggml-org/llama.cpp

[6] L. Zheng, W.-L. Chiang, Y. Sheng et al., Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (2023), NeurIPS 2023 Datasets and Benchmarks Track

[7] M. Chen, J. Tworek, H. Jun et al., Evaluating Large Language Models Trained on Code (2021), arXiv:2107.03374

[8] S. G. Patil, H. Mao, F. Yan et al., The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models (2025), ICML 2025 [verify: author list and venue]

[9] llama.cpp issue #12968, Misc. bug: llama-server speculative decoding not as performant as llama-speculative-simple (2025), GitHub ggml-org/llama.cpp, https://github.com/ggml-org/llama.cpp/issues/12968

[10] llama.cpp issue #23752, MTP speculative decoding degrades throughput on Metal (Apple Silicon): net loss at every configuration (2026), GitHub ggml-org/llama.cpp, https://github.com/ggml-org/llama.cpp/issues/23752
