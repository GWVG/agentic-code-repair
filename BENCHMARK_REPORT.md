# BENCHMARK_REPORT

## 1) Setup

This report is based on the three SWE-bench tasks in `benchmark/results/`:

- `django__django-12304`
- `pydata__xarray-4629`
- `sympy__sympy-13480`

These tasks were a good spread for a quick model comparison:

- **Django**: a small but precise framework patch, useful for checking whether a model can make a clean surgical edit.
- **xarray**: a mid-sized library regression with a more open-ended search/edit loop.
- **SymPy**: symbolic math code, which tends to expose reasoning and patch-selection weaknesses.

Models compared in the benchmark slice:

- `gemini-3.1-flash-lite-preview` via Google
- `inclusionai/ling-2.6-1t:free` via OpenRouter
- `llama-3.3-70b-versatile` via Groq
- `meta-llama/llama-4-scout-17b-16e-instruct` via Groq
- `qwen/qwen3-32b` via Groq

## 2) Results table

| Task | Model | Pass/Fail | Iterations | Input tokens | Output tokens | Wall-clock time |
|---|---|---:|---:|---:|---:|---:|
| django__django-12304 | gemini-3.1-flash-lite-preview | Fail | 1 | 1,151 | 67 | 33.81s |
| django__django-12304 | inclusionai/ling-2.6-1t:free | Fail | 22 | 307,269 | 1,851 | 60.10s |
| django__django-12304 | llama-3.3-70b-versatile | Pass | 23 | 38,898 | 1,204 | 57.25s |
| django__django-12304 | meta-llama/llama-4-scout-17b-16e-instruct | Pass | 26 | 46,145 | 1,160 | 39.74s |
| django__django-12304 | qwen/qwen3-32b | Pass | 6 | 7,897 | 459 | 23.13s |
| pydata__xarray-4629 | gemini-3.1-flash-lite-preview | Fail | 15 | 74,561 | 2,978 | 252.14s |
| pydata__xarray-4629 | inclusionai/ling-2.6-1t:free | Pass | 4 | 10,709 | 333 | 52.93s |
| pydata__xarray-4629 | llama-3.3-70b-versatile | Fail | 30 | 74,606 | 1,297 | 18.16s |
| pydata__xarray-4629 | meta-llama/llama-4-scout-17b-16e-instruct | Pass | 22 | 53,842 | 1,586 | 22.38s |
| pydata__xarray-4629 | qwen/qwen3-32b | Fail | 30 | 73,632 | 1,394 | 61.41s |
| sympy__sympy-13480 | gemini-3.1-flash-lite-preview | Fail | 12 | 40,468 | 1,198 | 252.06s |
| sympy__sympy-13480 | inclusionai/ling-2.6-1t:free | Pass | 3 | 4,378 | 217 | 18.57s |
| sympy__sympy-13480 | llama-3.3-70b-versatile | Pass | 6 | 7,787 | 263 | 15.75s |
| sympy__sympy-13480 | meta-llama/llama-4-scout-17b-16e-instruct | Fail | 30 | 55,119 | 1,050 | 56.74s |
| sympy__sympy-13480 | qwen/qwen3-32b | Pass | 1 | 1,065 | 91 | 14.62s |

Overall in this benchmark slice: **8 / 15 runs passed**.

## 3) Provider reliability

The benchmark slice was dominated by three providers.

| Provider | Models seen in benchmark | Avg response time / request | Total retries | 413/429 in `llm_output` |
|---|---|---:|---:|---:|
| Google | `gemini-3.1-flash-lite-preview` | 15,854.9 ms | 12 | 0 |
| OpenRouter | `inclusionai/ling-2.6-1t:free` | 3,427.6 ms | 0 | 0 |
| Groq | `llama-3.3-70b-versatile`, `meta-llama/llama-4-scout-17b-16e-instruct`, `qwen/qwen3-32b` | 641.4 ms | 7 | 1 |

Notes:

- Groq was by far the fastest provider on average.
- Google had the highest per-request latency by a large margin.
- The only benchmark artifact with a visible 413/429 signal was a Groq `llama-4-scout` run.

## 4) Intermediary metrics

### Exploration efficiency

The metric here is the first step where a file from the final patch was read.

- Earliest observed value in the benchmark set: **step 1**
- Common successful pattern: the agent found the target file quickly and read it in step 1 before editing.
- Slower successful example: `pydata__xarray-4629` with `llama-4-scout-17b-16e-instruct` first read the patch file at **step 4**.

This suggests the better runs were not wandering around the codebase for long before touching the eventual fix.

### Submission discipline

The benchmark artifacts are not perfectly uniform here: some runs expose `final_answer(...)` clearly, while the explicit first passing test signal is not always available in the saved `solution.json` schema.

Best-effort reading:

- when the first passing test and final answer were both visible, the gap was usually small
- some runs finalized immediately after verification
- a few runs kept iterating after they already had a workable patch, which shows up as extra turns between the first stable patch and submission

So the qualitative takeaway is: **good runs converged quickly once the patch was found; bad runs kept chatting with themselves**.

## 5) Ablation study

### Change tested

Compare `qwen/qwen3-32b` **without** think-block stripping vs **with** think-block stripping.

### Before

Earliest Groq baseline from `evaluations/swebench/2026-04-29_12-18-46/pydata__xarray-4629/solution.json`:

- success: **True**
- iterations: **2**
- input tokens: **4,396**
- output tokens: **503**
- wall-clock time: **22.42s**
- total retries: **0**
- avg request time: **831.4 ms/request**
- no-code steps: **1**

### After

Benchmark artifact `benchmark/results/pydata__xarray-4629/qwen3-32b_solution.json`:

- success: **False**
- iterations: **30**
- input tokens: **73,632**
- output tokens: **1,394**
- wall-clock time: **61.41s**
- total retries: **7**
- avg request time: **334.1 ms/request**
- no-code steps: **0**

### Interpretation

Think-block stripping reduced request latency and kept the output cleaner, but in this benchmark slice it did **not** improve convergence on xarray. The earlier non-stripped Groq run solved the task quickly, while the stripped qwen3 benchmark run still spun for the full 30 iterations. That points to orchestration and search discipline being more important than the prompt scrub alone.

## 6) Conclusions

- **Best model for SWE-bench in this slice:** `qwen/qwen3-32b`
	- It tied the best pass rate among the benchmark models, had the lowest latency among the top-performing Groq runs, and was the most efficient when it did solve a task.
- **Best model for MBPP:** not data-backed from `benchmark/results/`
	- This benchmark folder only contains SWE-bench tasks, so there is no MBPP artifact here to rank honestly.
- **Model to discard first:** `gemini-3.1-flash-lite-preview`
	- It was the slowest provider by a wide margin and failed all three benchmark tasks in this slice.
- **Secondary caution flag:** `meta-llama/llama-4-scout-17b-16e-instruct`
	- It was competitive on pass rate, but slower than qwen3 and showed at least one visible 413/429 incident.

### Final pipeline recommendation

Use `qwen/qwen3-32b` as the default SWE-bench model, keep Groq as the preferred provider, and treat Gemini as a fallback only if the model mix needs broader coverage. For MBPP, run a separate MBPP-only sweep before making a hard call.
