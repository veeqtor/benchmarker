# benchmarker

Benchmarking and tuning for local GGUF models on one GPU machine. This context decides, per model, what **context window** and **setting** a model can serve at, and records whether that decision is safe.

## Language

### Judging a context

**Gate**:
A rule a context must pass to be admissible. There are two — the speed gate and the recall gate — and both must pass for a context to count as usable.
_Avoid_: check, filter, test (when meaning a gate)

**Speed gate**:
The rule that a context is fast enough: generation speed within `speed_tolerance_pct` of the best speed of its cache type, and at least `min_tg_tps` with a filled context.
_Avoid_: perf gate, throughput check

**Recall gate**:
The rule that a context still finds the values hidden in a **Recall test** at every fill level of `accuracy_pct`. A context that fails it is unusable even when it is fast.
_Avoid_: accuracy gate

**Reliable**:
A cache type has at least one context that passed both gates. `reliable` is a property of a **cache type**, never of a single context.
_Avoid_: trustworthy, solid, working

**Verified**:
The **Recommended setting** passed its recall test. A recommendation can be `target_met` and still not verified when recall was never measured or the test errored.
_Avoid_: confirmed, proven, tested

**Maximum context**:
The largest context tested for a cache type, whether or not it passed any gate. The fallback when nothing is usable.
_Avoid_: top context, max tested

**Optimum context**:
For one cache type, the largest context that passed both gates. Per cache type, so one model has one optimum per cache type it tried.
_Avoid_: best context, sweet spot

**Recommended setting**:
The one context and setting benchmarker proposes: the **Optimum context** of the chosen cache type. There is exactly one per model.
_Avoid_: winner, final setting, the answer

**Target context**:
The context window the operator wants to reach, a goal rather than a gate. Reaching it is reported as `met` / `NOT met` with the rule that stopped it.
_Avoid_: desired context, goal context

**Reason**:
The plain-language explanation of why a context was rejected — which rule, and by how much. Every rejection carries one.
_Avoid_: error, failure message

### Measuring

**Depth**:
How many tokens are resident in the context during a speed measurement, as an absolute token count. Named in measurements as `tg128@8192`, where 8192 is the depth.
_Avoid_: fill (for depth), level

**Fill level**:
How full the context is, as a percentage of capacity. Used by the recall test (`accuracy_pct`) and by the deep speed measurement (`bench_deep_fill_pct`).
_Avoid_: depth (for a percentage), occupancy

**Speed gate depth**:
The extra deep measurement taken for contexts at or above the **Target context**, because that is the speed a long session actually gets.
_Avoid_: long-context speed

### Running the tests

**Fit**:
Whether a context and setting load into memory with the safety margin intact and answer one request. A fit question, not a quality judgement.
_Avoid_: fill (for memory), feasibility test

**Recall test**:
A long prompt with values hidden in it, filling the context to one fill level, asking for several of those values back. Historically called "accuracy" in flags, config and `accuracy.csv`; the word *accuracy* is not used for this in prose.
_Avoid_: accuracy test, needle test, haystack test

**Needle**:
One value hidden in the **Recall test** prompt, addressed by key — a project name in the `keyed` style, a line number in the `line` style.

**Image test**:
Asking a vision model for a number and a frame colour in a generated image. Called "vision" in the `vision` command, `vision_runs` and `vision.csv`; the phase and report say *image*.
_Avoid_: vision test, image accuracy test

**Sweep**:
One full pass over a model: fit, speed, tune, image test, and the recall test when asked for.
_Avoid_: run (for the pass), benchmark

### Serving

**Setting**:
The llama.cpp launch knobs a context is served with: layers on the GPU, expert layers in RAM, cache type, batch size, threads.
_Avoid_: config (for a setting), flags (for a setting)

**Profile**:
A named bundle of decision rules — `strict`, `balanced`, `long`. The profile decides which contexts are worth measuring and what a gate means, but never how a measurement is taken: the same probes run either way.
_Avoid_: mode, preset, ruleset

**Model entry**:
One model as the operator declared it in `models.toml`, with its own contexts, cache types and extra flags. Distinct from the model file itself.
_Avoid_: model entry vs model (when distinguished), instance