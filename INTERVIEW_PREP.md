# NOC Triage Copilot — Technical Deep Dive for Interview Prep

This document explains every significant technical concept used in this project, in
enough depth to defend design decisions in an interview. It's organized by project
phase, with a cross-cutting concepts section and a "debugging war stories" section at
the end (good material for "tell me about a hard bug you fixed" questions).

Repo: https://github.com/zankhana46/noc-triage-copilot

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Phase 1: Synthetic Data Simulation](#2-phase-1-synthetic-data-simulation)
3. [Phase 2: Knowledge Graph + Hybrid Retrieval](#3-phase-2-knowledge-graph--hybrid-retrieval)
4. [Phase 3: Multi-Agent Orchestration (LangGraph)](#4-phase-3-multi-agent-orchestration-langgraph)
5. [Phase 3: Evaluation Methodology](#5-phase-3-evaluation-methodology)
6. [Phase 4: QLoRA Fine-Tuning](#6-phase-4-qlora-fine-tuning)
7. [Phase 6: Infrastructure & DevOps](#7-phase-6-infrastructure--devops)
8. [Cross-Cutting Concepts](#8-cross-cutting-concepts)
9. [Debugging War Stories](#9-debugging-war-stories)
10. [Likely Interview Questions + How to Answer Them](#10-likely-interview-questions--how-to-answer-them)

---

## 1. Project Overview

**What it is:** An AI copilot for a telecom Network Operations Center (NOC). Given a
burst of network alarms, it (1) correlates related alarms into one incident, (2) uses
network topology to localize the root-cause node and type, (3) retrieves the relevant
runbook, and (4) produces grounded, cited remediation steps.

**Why it's structured the way it is:** The project is explicitly designed to
demonstrate four separate, measurable ML/infra competencies:

| Competency | Where it lives |
|---|---|
| Multi-agent orchestration | Phase 3 — LangGraph |
| Knowledge-graph RAG | Phase 2 — Neo4j + hybrid retrieval |
| Fine-tuning a small model vs. a large API model | Phase 4 — QLoRA |
| Low-latency serving | Phase 5 — vLLM (not completed; GPU-quota blocked) |

**Why synthetic data:** Real NOC alarm data is sensitive and hard to get. A simulator
that *plants ground truth* (the true root cause, the true affected nodes, the true
correct runbook) is what makes every metric in the project checkable — you're not
trusting an LLM's self-report, you're comparing its output against a known answer.
This is the single most important design decision in the whole project: **it's what
makes the evaluation trustworthy rather than vibes-based.**

**The 8 failure types modeled:** fiber_cut, site_power_failure, router_hardware_fault,
sync_loss, microwave_degradation, cell_congestion, cooling_failure, core_overload. Each
has a distinct alarm signature and propagation pattern through the topology — this
matters because some are deliberately *ambiguous* with each other (see §2.4) which
produces an honest, non-trivial classification task rather than a toy one.

---

## 2. Phase 1: Synthetic Data Simulation

### 2.1 Network topology as a directed graph

The topology is modeled as a **hierarchical mobile network**: core routers / AMF / UPF
→ aggregation routers → pre-aggregation routers → cell site routers (CSR) → per-site
equipment (gNodeB, 3 cells, power system, sync source).

**Why a directed graph, and why that specific direction:** Built with `networkx.DiGraph`,
with edges directed **parent → child** (upstream → downstream, i.e. core toward the
edge). This direction was chosen because it matches how two of the most important graph
operations are naturally expressed:

- `get_downstream(node)` = `nx.descendants(graph, node)` — "everything this node serves"
- `get_upstream_path(node)` = reverse traversal (or: find core nodes with a forward path
  *to* this node) — "the path from this node back to the core"

If you picked the opposite edge direction, these two operations would just swap which
one is "natural" — the key insight for an interview is **the edge direction should
match the direction of your most frequent query**, not an arbitrary convention.

**Redundancy modeling:** Some nodes are "dual-homed" — they have *two* parent edges
instead of one (e.g. an aggregation router might connect to two core routers). This is
modeled simply as `graph.in_degree(node) > 1`. The interesting design consequence: when
I inject a "fiber cut" failure on a link feeding a dual-homed node, the simulator
checks `has_redundant_uplink()` and if true, the failure **does not cascade downstream**
— it's absorbed by the redundant path, exactly like a real network would behave. This
is directly testable (see `tests/test_simulator.py::test_fiber_cut_on_dual_homed_preagg_does_not_cascade`)
and is a good example of **building a test that exercises a specific, named class of
behavior** rather than "it ran without crashing."

### 2.2 Failure injection and alarm propagation

Each of the 8 failure types is a small state machine: a root-cause node and alarm type,
then a sequence of propagation steps with **timing jitter** (random delays between
cause and downstream effect, mimicking real alarm storms which are never perfectly
synchronized) and **severity escalation** (e.g. `mains_failure` → after a delay →
`battery_low`, critical).

Two distinct propagation patterns are implemented:
- **Topology-descendant propagation** (fiber_cut, router_hardware_fault,
  microwave_degradation, core_overload): alarms appear on real graph descendants of the
  root cause, found via `nx.descendants()`.
- **Site-colocated propagation** (site_power_failure, sync_loss, cooling_failure): alarms
  appear on *siblings* at the same site (identified by a shared `site_id` property),
  **not** strict graph descendants — because a site's shared power/sync affects
  everything physically at that site regardless of its position in the topology tree.

This distinction matters for the Topology Analyst agent (§4.2): when it computes the
"lowest common ancestor" of a set of alarming nodes, that LCA is sometimes the *actual*
root cause (if the failure types is descendant-based) and sometimes just the *anchor
point of the site* (if it's colocation-based, in which case the LCA is the shared
upstream node like the CSR, and the real culprit, e.g. a POWER node, is a sibling, not
an ancestor). The agent pipeline is explicitly designed to handle both cases (see
§4.2's candidate-generation logic).

### 2.3 Noise, realism, and the "noise ratio" metric

Real alarm feeds are noisy: unrelated background alarms, duplicate alarms, and
"flapping" (the same alarm firing on/off repeatedly). All three are deliberately
injected:
- **Background noise**: random alarms on random nodes, unrelated to any incident
  (`incident_id = None` — this is itself the ground-truth label used to score the
  Alarm Correlator: can it find the *real* incident's alarms when noise is mixed in?)
- **Duplicates**: exact repeats of the same alarm
- **Flapping**: the same alarm firing 2-5 times within a short window

`results/data_summary.json` reports a measured **noise ratio of 0.376** — meaning
roughly 38% of all alarms in the generated dataset are noise, not signal. This number
is a real design decision (configurable in `configs/simulator.yaml`), not incidental.

### 2.4 Deliberate classification ambiguity

A fiber cut at the CSR layer and a router hardware fault at the CSR layer produce
**nearly identical alarm signatures** (`link_down` → `s1_ng_failure` → `cell_outage`).
This was observed empirically (the Diagnostician misclassified a fiber_cut as
router_hardware_fault in manual testing) and is an **honest finding, not a bug** — it
reflects a genuine real-world diagnostic ambiguity (you often can't tell "the fiber
snapped" from "the router's port died" from alarms alone; you'd need optical power
telemetry too). This is worth discussing in an interview as an example of **not
over-fitting a synthetic benchmark to make your own system look artificially good** —
the honest 95% top-1 accuracy (not 100%) is more credible than a suspiciously perfect
score would be.

### 2.5 Reproducibility: seeding

Every script accepts/uses `SEED=42` by default, threaded through as `random.Random(seed)`
instances passed explicitly to every generation function (never relying on global
`random` state). This is the standard pattern for reproducible ML data pipelines:
**pass the RNG object, don't call the global `random` module**, so that nested
generation steps don't perturb each other's sequences unpredictably and the whole
pipeline is deterministic end-to-end from one seed.

### 2.6 Train/dev/test splitting without leakage

**The problem:** randomly assigning each of 1,000 incidents to train/dev/test
independently risks the *same root-cause node* appearing in both train and test —
which would let a fine-tuned model "memorize" that node's correct answer rather than
learning to diagnose from evidence. Spec requirement: **no root-cause node may appear
in more than one split.**

**The approach:** partition at the *topology subtree* level, not the incident level.
Each aggregation router's entire downstream subtree (everything under it) is assigned
to exactly one split; core-level nodes (AMF/UPF/core routers) are assigned
independently the same way. Incidents are then only sampled from within one split's
assigned nodes.

**A bug I actually found and fixed here:** the first version assigned each subtree's
split via an independent weighted random draw per unit (`rng.choices(["train","dev","test"], weights=[.7,.15,.15])`
run once per aggregation router). With only 6 aggregation routers, there's a real
~17% probability that *zero* of them land in "test" purely by chance (6 independent
weighted coin flips can all miss a 15%-weight bucket). This actually happened on the
first real run — **953 train / 47 dev / 0 test**. The fix: switch from independent
per-unit random draws to **deterministic apportionment** (largest-remainder /
Hamilton apportionment method — the same algorithm used to allocate parliamentary
seats proportionally): compute exact integer counts summing to the total that match
the target ratios as closely as possible, with a floor correction so no category can
be zero when there are at least as many units as categories, *then* shuffle which
specific units get which label. This decouples "how many go to each split" (deterministic)
from "which ones" (random) — a generally useful pattern whenever you need both
balanced output sizes *and* randomization.

---

## 3. Phase 2: Knowledge Graph + Hybrid Retrieval

### 3.1 Why a graph database (Neo4j) instead of just SQL tables

The core operation the system needs — "find the lowest common ancestor of a set of
alarming nodes in a tree-shaped network" — is a graph traversal problem. You *can*
express this in SQL with recursive CTEs, but it's awkward and slow at scale. Neo4j's
query language (Cypher) expresses variable-length path traversal natively:

```cypher
MATCH (a:Node)-[:CONNECTS_TO*0..]->(n:Node {id: $id})
RETURN DISTINCT a.id AS id
```

This single query returns **every ancestor of a node, at any depth**, in one
round-trip — the `*0..` means "zero or more hops." This is the "knowledge-graph RAG"
part of the architecture: instead of retrieving unstructured text chunks only, the
system also retrieves *structured relational facts* (this node's upstream path, this
node's redundancy status, the common ancestor of this alarm cluster) and feeds them to
the LLM as grounding evidence alongside the retrieved runbook text.

### 3.2 The "lowest common ancestor" algorithm (the key RCA signal)

Given a set of alarming node IDs, how do you find the single most likely root-cause
anchor? The approach:

1. For each alarming node, compute its full **ancestor set** (itself + everything
   upstream, via the Cypher query above).
2. **Intersect** all the ancestor sets — this gives every node that is an ancestor of
   *all* the alarming nodes.
3. Among that intersection, pick the one with **maximum depth from the core** (i.e.,
   the most specific / "lowest" common ancestor, not a far-upstream generic one).

This is a direct analogue of the classic computer-science "lowest common ancestor"
(LCA) problem, generalized from 2 nodes to N nodes and from a tree to a DAG (since
redundant/dual-homed nodes mean the topology isn't strictly a tree). Depth is computed
as shortest-path length from the nearest core-type node, via another Cypher query.

### 3.3 Hybrid retrieval: BM25 + dense + reciprocal rank fusion + reranking

Four retrieval modes were built and ablated, each representing a different point on
the precision/recall/cost tradeoff curve:

- **BM25** (`rank_bm25` library): a classic sparse/lexical retrieval algorithm — think
  "smarter TF-IDF." It scores documents by term frequency, inverse document frequency,
  and document-length normalization. Good at exact keyword/terminology matches, weak at
  paraphrases ("fiber cut" vs. "optical link severed" would not match well).
- **Dense retrieval** (Sentence-Transformers embeddings + cosine similarity via
  ChromaDB): encodes both query and documents into a shared vector space; good at
  semantic/paraphrase matches, can miss exact rare terms.
- **Reciprocal Rank Fusion (RRF)**: a simple, robust way to combine two ranked lists
  without needing to calibrate their score scales (BM25 scores and cosine similarities
  aren't comparable numbers). For each document, `score = Σ 1/(k + rank)` summed across
  both rankings, where `k` is a constant (60, a commonly-used default from the original
  RRF paper) that dampens the influence of very low ranks. Documents that rank well in
  *either* list get boosted; documents that rank well in *both* get boosted most.
- **Cross-encoder reranking**: a separate, more expensive model (`ms-marco-MiniLM-L-6-v2`)
  that takes the *(query, candidate)* pair jointly as input (not separately encoded,
  unlike the bi-encoder used for dense retrieval) and outputs a single relevance score.
  More accurate because it can model fine-grained query-document interaction, but too
  slow to run against every document — so it's only used to **rerank a small candidate
  pool** (the top ~20 from RRF fusion), not the whole corpus. This bi-encoder-then-cross-encoder
  pattern ("retrieve-then-rerank") is the standard architecture for production RAG
  systems balancing speed and accuracy.

**Measured result:** `hybrid+rerank` won on MRR and recall@1; the ablation table in
`results/retrieval_eval.json` is designed to let you *see* this tradeoff rather than
asserting it.

### 3.4 A subtle vocabulary-leakage bug (and the fix) — great interview story

**The problem:** initial retrieval benchmark scores were suspiciously high (recall@5 =
100% for some modes). Investigation: the alarm message templates and the runbook text
were **both written by the same author (me) using the same vocabulary** — e.g. the
runbook said "Downstream sites report S1/NG interface failures and cell outages" and
the alarm taxonomy used `s1_ng_failure` / `cell_outage` as literal type names with
near-identical wording. The benchmark was measuring "can retrieval find text that
shares vocabulary with the query" rather than "can retrieval handle realistic
vocabulary mismatch" — not overfitting in the ML sense (nothing was *trained* on this
data; BM25 has no parameters and the embedding model never saw this corpus), but a
**construction-induced correlation that made the benchmark easier than reality.**

**The fix, two parts:**
1. Alarm messages are now **LLM-paraphrased independently** of the runbook text, in
   each vendor's own terse log style, specifically to decorrelate the two vocabularies.
   Paraphrase variants are cached to disk (`data/alarms/.cache/`) so generation stays
   reproducible and doesn't re-call the LLM on every run.
2. The retrieval query construction was changed to use only the human-readable alarm
   *message*, not the internal `alarm_type` code (e.g. `s1_ng_failure`) — because a
   real NOC query would be built from what the alarm displays, not its internal
   taxonomy key, and the taxonomy key itself was part of the leaking vocabulary.

**Result after the fix:** bm25 recall@1 dropped from 0.86 → 0.72 — a real, honest
difficulty increase. This is good interview material for "describe a time you found a
flaw in your own evaluation methodology."

---

## 4. Phase 3: Multi-Agent Orchestration (LangGraph)

### 4.1 Why a graph of agents instead of one big prompt

The task naturally decomposes into stages with **different failure modes and different
costs**: correlating alarms is a deterministic clustering problem (no LLM needed,
cheap, fast); diagnosing root cause requires judgment (LLM needed); writing the
remediation needs to be grounded in retrieved text (LLM needed, but a *different*
prompt/task than diagnosis). Splitting these into separate nodes means:
- Each node can be tested/evaluated independently (ablate "with graph tools" vs.
  "without" in isolation from the retrieval-mode choice).
- Cheap deterministic steps don't cost LLM tokens/latency.
- The LLM's two jobs (diagnosis vs. remediation writing) get separately-tuned
  system prompts rather than one prompt trying to do both.

### 4.2 The 5 nodes

1. **Alarm Correlator** (deterministic, no LLM): deduplicates flapping alarms (collapse
   to earliest occurrence per `(node_id, alarm_type)`), then **time-clusters** the
   remaining alarms (split into clusters wherever the gap between consecutive alarms
   exceeds a threshold — a simple, standard streaming-clustering technique), then (if
   graph tools are enabled) scores each cluster by `(cluster_size, topology_depth_of_LCA)`
   and picks the best cluster as "the real incident." This is explicitly testable
   without any LLM or database — see `tests/test_agents.py`.

2. **Topology Analyst** (deterministic, uses Neo4j): computes the LCA of the correlated
   alarm nodes (§3.2), then builds a **ranked candidate list** for "what is the actual
   root-cause node" — not just the LCA itself, but also every directly-alarming node
   (since for localized failures like cell_congestion, the root cause *is* the alarming
   node) and every site-sibling (since for colocated failures like site_power_failure,
   the root cause is a sibling of the alarming nodes, not an ancestor — see §2.2).
   Candidates are ranked by: has-direct-alarm first, then earliest alarm timestamp
   (propagation flows forward in time from the true cause), then depth (deeper =
   usually more specific). This ranking heuristic is itself a piece of **domain
   knowledge encoded as an algorithm**, handed to the LLM as structured evidence rather
   than making the LLM re-derive it from raw alarms every time.

3. **Diagnostician** (LLM, structured output): given the alarm evidence and the ranked
   topology candidates, outputs 1-3 hypotheses (`root_cause_type`, `root_cause_node`,
   `confidence`, `rationale`) via a **strict JSON schema** (see §4.3). If confidence is
   below a threshold (0.6) and the loop count hasn't hit its cap, control routes back
   to the Topology Analyst, which **widens its search** (moves the anchor one hop
   further toward the core) before trying again. This loop is capped
   (`max_diagnostic_loops`, default 2) to prevent infinite retries.

4. **Runbook Retriever**: builds a query from the top hypothesis's rationale, calls the
   Phase 2 hybrid retriever (mode configurable for ablation).

5. **Remediation Writer** (LLM, structured output): given the diagnosis + retrieved
   runbook chunks, produces the final report — summary, remediation steps, and
   **citations** (e.g. `runbook:fiber_cut::remediation`, `topology:csr-12`). The system
   prompt explicitly instructs it not to invent steps ungrounded in the retrieved text
   or tool outputs — this is the "faithfulness" property RAGAS later measures (§5).

### 4.3 Structured LLM outputs via JSON Schema, not prompt-and-pray

Rather than asking the model to "please return JSON" and hoping/regexing it out, the
system uses the LLM API's **strict JSON-schema response format**, built directly from
a Pydantic model's auto-generated schema:

```python
response_format = {
    "type": "json_schema",
    "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema(), "strict": True},
}
```

The provider (here, Gemini via its OpenAI-compatible endpoint) is contractually
constrained to emit only valid instances of that schema — this works *even for nested
models and enums* (verified empirically: `Hypothesis.root_cause_type` is a `Literal[...]`
of the 8 failure types + "unknown", rendered as a JSON schema `enum`, and the model
respects it). This is meaningfully more reliable than regex-parsing free text and
should be the default approach whenever an LLM API supports it.

### 4.4 LangGraph specifics

- **State** is a `TypedDict` (not a class instance) — this is LangGraph's convention;
  nodes are plain functions `(state) -> dict` that return a *partial update*, merged
  into the full state automatically.
- **Reducers**: the `trace` field is typed `Annotated[list[dict], operator.add]`,
  meaning LangGraph automatically *appends* each node's trace entries rather than
  overwriting — this is how telemetry accumulates across nodes without every node
  needing to know about every other node's trace entries.
- **Conditional edges**: `add_conditional_edges("diagnostician", route_after_diagnostician, {...})`
  — a plain function that inspects state and returns the next node's name as a string.
  Kept as a pure function (no side effects) specifically so it's unit-testable in
  isolation (see `tests/test_agents.py::test_route_after_diagnostician_*`).

### 4.5 Rate limiting and retry with exponential backoff

Free-tier LLM APIs have two *independent* quota dimensions that both had to be
respected: **requests-per-minute** (15/min observed) and **requests-per-day** (500/day
observed, then separately 20/day on a different model). The retry logic:

```python
for attempt in range(_MAX_RETRIES + 1):
    try:
        return client.chat.completions.create(...)
    except _RETRYABLE_ERRORS:
        if attempt == _MAX_RETRIES:
            raise
        time.sleep(_BACKOFF_SECONDS * (2**attempt))
```

This is textbook **exponential backoff**: each retry waits `base * 2^attempt` seconds,
so transient overload (a 503, or a per-minute rate limit that will clear shortly)
self-resolves without hammering the API, while a genuinely-exhausted daily quota (which
won't resolve by waiting 30 more seconds) still eventually surfaces as a real error
after the retry budget is spent. A refinement added later (for RAGAS scoring, which hit
rate limits harder): parse the server's own suggested `retry in Ns` delay out of the
error message and honor it directly instead of guessing — more accurate than blind
exponential backoff when the server tells you exactly how long to wait.

---

## 5. Phase 3: Evaluation Methodology

### 5.1 Custom ground-truth metrics

Because the simulator plants ground truth, these are *exact*, checkable metrics, not
LLM-judged approximations:

- **RCA type accuracy top-1 / top-3**: does the predicted (or any of the top-3
  hypothesized) root-cause type match the true failure type?
- **Root-node localization**: exact match, and "within one hop" (is the predicted node
  directly connected to the true root-cause node in the graph — computed via a direct
  Cypher adjacency check). The "within one hop" metric matters because sometimes the
  LCA-based candidate generation legitimately proposes a node one hop away from the
  true cause (e.g. the CSR instead of its POWER child) — a localization that's *useful
  to a human operator* even if not a pixel-perfect match.
- **Affected-node F1**: standard precision/recall/F1 over the set of predicted vs.
  true affected nodes.
- **Latency percentiles** (p50/p95): computed from real wall-clock measurements, with
  an explicit documented caveat that free-tier rate-limit backoff is baked into the
  numbers (honest about what's actually being measured vs. "pure" inference speed).

### 5.2 RAGAS metrics (LLM-as-judge style, for retrieval/generation quality)

RAGAS (Retrieval-Augmented Generation Assessment) is a framework that uses an LLM to
*judge* properties that don't have a simple ground-truth comparison:

- **Faithfulness**: are the claims in the generated answer actually supported by the
  retrieved context? (Computed by having an LLM extract atomic claims from the answer,
  then checking each against the retrieved text.)
- **Answer relevancy**: does the answer actually address the question? (Computed via
  generating synthetic questions *from* the answer and measuring their embedding
  similarity to the original question — if the answer were off-topic, the
  reverse-engineered questions wouldn't resemble the real one.)
- **Context precision / recall**: of the retrieved chunks, how many were actually
  relevant (precision), and of the relevant chunks that exist, how many were retrieved
  (recall) — both computed against a reference answer.

**Important interview-worthy nuance:** faithfulness scores in this project were
measured as quite low (0.03–0.38). This does **not** mean the system is hallucinating
badly — it means RAGAS's faithfulness metric only credits claims traceable to the
*retrieved runbook text specifically*. The Remediation Writer's citations also
legitimately reference **topology and alarm evidence** (e.g. `topology:csr-26`), which
RAGAS has no visibility into and can't credit. This is a great example of
**understanding what a metric actually measures before drawing conclusions from it** —
a low score here is a property of the metric's scope, not necessarily a real quality
problem, and the README says so explicitly rather than hiding or over-explaining it away.

### 5.3 Ablation study design

Two ablations were run:
1. **Graph tools on vs. off**: does removing the Topology Analyst's structured evidence
   change outcomes? Result: mixed — full system won exact root-node match (100% vs.
   97.5%) but *lost* slightly on top-3 type accuracy (97.5% vs. 100%) at n=40. This
   kind of non-dominant result is **more credible than a clean sweep** would be — real
   ablations often show genuine tradeoffs, and reporting an uneven result honestly is
   better science than cherry-picking.
2. **Retrieval mode** (bm25/dense/hybrid/hybrid+rerank): designed to be *cheap* to run
   by reusing the same diagnosis across all four modes and only re-running the
   retriever+writer tail — since the diagnosis happens *before* retrieval and doesn't
   depend on it, re-diagnosing per mode would be wasted compute. This is a good example
   of **designing an experiment to isolate exactly the variable you're testing** and
   nothing else.

### 5.4 Free-tier constraints shaping evaluation sample sizes

The project repeatedly had to right-size its evaluation sample (40 incidents for the
main eval, 10-row-per-mode for RAGAS) to fit within hard daily API quotas, discovered
empirically mid-run rather than looked up in advance. This is realistic: in industry,
you very often have to design evaluation methodology *around* a cost/quota budget
rather than assuming unlimited compute, and being upfront about sample size (rather
than implying a result is more statistically robust than it is) is the right call.

---

## 6. Phase 4: QLoRA Fine-Tuning

### 6.1 What LoRA actually is

**The problem:** fully fine-tuning an 8-billion-parameter model means updating all 8B
weights — expensive in compute and memory (you need to store gradients and optimizer
state for every parameter, typically 2-4x the model's own size in extra memory).

**The idea:** instead of updating the original weight matrix `W` (shape `d × k`)
directly, freeze `W` entirely and learn a *low-rank* update `ΔW = B·A`, where `B` is
`d × r` and `A` is `r × k`, with rank `r` much smaller than `d` or `k` (here, `r=16`).
The effective weight used at inference is `W + B·A`. Because `r` is small, `B` and `A`
together have *far* fewer parameters than `W` — e.g. for a `4096 × 4096` matrix,
full fine-tuning updates ~16.7M parameters; a rank-16 LoRA update uses
`4096×16 + 16×4096` ≈ 131K parameters, about **0.8%** of the original. This works
because the hypothesis (empirically well-supported) is that the *useful* update to an
already-well-trained model's weights for a new task has low "intrinsic rank" — you
don't need to move the weights far or in a very high-dimensional way to adapt behavior.

**Hyperparameters used:** `r=16`, `alpha=32` (a scaling factor applied as `alpha/r` to
the LoRA output — higher alpha relative to r means the adapter's contribution is
scaled up), `dropout=0.05`, applied to the attention projections (`q_proj, k_proj,
v_proj, o_proj`) and the MLP projections (`gate_proj, up_proj, down_proj`) — i.e.
essentially every linear layer in a transformer block, which is the common
"maximize adaptability" choice vs. only adapting attention.

### 6.2 What QLoRA adds: 4-bit quantization

QLoRA = LoRA + loading the *frozen* base model in 4-bit precision (`nf4`, "NormalFloat4,"
a quantization format designed to match the actual distribution of pretrained neural
network weights, which tend to be roughly normally distributed — so nf4's 16
representable values are spaced to minimize quantization error for that specific
distribution, rather than being linearly spaced like naive int4). This cuts the frozen
base model's memory footprint roughly 4x relative to fp16 (an 8B model: ~16GB in fp16
→ ~4-5GB in 4-bit), which is what makes fine-tuning an 8B model feasible at all on a
single consumer/free-tier GPU (T4, 16GB VRAM) — the LoRA adapter's own trainable
parameters stay in higher precision (here, forced to fp16 to match training precision;
see §9 for why).

`bnb_4bit_use_double_quant: true`: quantizes the quantization *constants themselves*
(every block of weights needs a scale factor; double quantization also quantizes those
scale factors), trading a small amount of additional precision loss for further memory
savings — a standard QLoRA paper recommendation.

### 6.3 Supervised fine-tuning (SFT) data format and TRL

Training data is in **chat/conversational format** — a list of `{role, content}`
messages per example, with `system` + `user` + `assistant` turns, where the
`assistant` turn is the target the model should learn to produce. `trl`'s `SFTTrainer`
auto-detects this format (as opposed to a flat "prompt completion" or raw-text format)
and applies the base model's own chat template to render it into token IDs.

**A deliberate design choice:** the training data was built with **zero LLM calls** —
every target is derived directly from the simulator's planted ground truth (the true
failure type, the true root-cause node, the true runbook's actual remediation bullets
extracted via regex) rather than generated by calling an LLM and hoping it's correct.
This guarantees the fine-tuning targets are *exactly* correct, by construction, which
you cannot guarantee if you generate training targets via another model.

### 6.4 Base model choice: Qwen3-8B over the spec's original suggestion

The spec originally suggested Qwen2.5-7B-Instruct. Before starting, I checked for a
more current recommended option (a good habit: **don't assume a spec written months
earlier named the still-current best choice** — verify). Qwen3-8B is a newer
generation, still Apache-2.0 licensed and ungated (vs. Llama models, which require
accepting Meta's license through a gated HF flow) — ungated matters a lot when
automating download in a script that shouldn't need interactive human approval
mid-pipeline. Qwen3 is a **hybrid thinking/non-thinking model** (it can either emit
extended chain-of-thought before answering, or answer directly) — fine-tuned here in
non-thinking mode specifically, by monkey-patching the tokenizer's
`apply_chat_template` to default `enable_thinking=False`, to keep the structured-JSON
output task simple and avoid the hidden-reasoning-token behavior that had already
caused real problems elsewhere in the project (see §9.1).

### 6.5 Training hyperparameters

- **Learning rate 2e-4** with a **cosine schedule** and **3% warmup ratio**: warmup
  (linearly ramping the LR from 0 up to the target over the first few steps) prevents
  large, destabilizing updates before the optimizer's moment estimates have "warmed
  up"; cosine decay smoothly reduces LR to ~0 by the end of training, which empirically
  tends to produce better final convergence than a constant or step-decay schedule.
- **Gradient accumulation** (`per_device_train_batch_size=2`,
  `gradient_accumulation_steps=8` → effective batch size 16): computes gradients over
  several small "micro-batches" and sums them before taking one optimizer step — lets
  you simulate a larger batch size than fits in memory at once, by trading extra
  forward/backward passes for reduced peak memory.
- **Weight decay 0.01**: L2 regularization on the weights, standard default to reduce
  overfitting risk.
- Final run: **1 epoch** (reduced from a planned 3 after measuring the actual observed
  throughput — see §9.3 for the full reasoning).

### 6.6 Reading the actual training metrics

Real numbers from this project's training run: loss dropped steadily 1.74 → 0.57;
`mean_token_accuracy` (the fraction of next-tokens predicted correctly) climbed from
64% to 89%; `eval_loss` at the end (0.596) was close to the final *training* loss,
not diverging upward — **the single most important sanity check for overfitting**: if
eval loss starts climbing while train loss keeps falling, that's the classic overfitting
signature; here it didn't happen, which is good evidence the model generalized to the
held-out dev set rather than memorizing the training examples.

### 6.7 Merging the adapter

`model.merge_and_unload()` algebraically folds the LoRA update back into the base
weights (`W_merged = W + B·A`), producing a single standalone model with no adapter
machinery — needed because vLLM serving (and many other inference-optimized servers)
either doesn't support LoRA adapters at all or supports them less efficiently than a
plain merged model. This step requires the base model in **full precision** (not
4-bit) because algebraic addition of a dense update into a quantized integer
representation isn't straightforward — another reason merging is memory-heavy (needs
nearly the full fp16 model size again) even though training itself fit in 4-bit.

---

## 7. Phase 6: Infrastructure & DevOps

### 7.1 Docker multi-stage dependency layering

The `Dockerfile` copies `pyproject.toml`/`uv.lock` and runs `uv sync --no-install-project`
*before* copying the rest of the source code, then does a second `uv sync` after. This
is the standard **Docker layer caching** pattern: Docker caches each instruction's
result, keyed by the inputs to that instruction. If only your Python source changes
(not your dependencies), the expensive dependency-install layer is reused from cache
and only the fast final `COPY . .` + final sync needs to rerun — without this ordering,
*any* source change would invalidate the dependency-install cache too, making every
rebuild slow.

### 7.2 Docker Compose service orchestration

Three services (`neo4j`, `api`, `ui`) with explicit **health-check-gated dependencies**
(`depends_on: neo4j: condition: service_healthy`) — not just "start neo4j first" (which
only guarantees process *start order*, not that Neo4j is actually ready to accept
connections yet), but "wait until neo4j's healthcheck actually passes." This matters
because Neo4j takes several seconds to become queryable after its process starts; a
naive `depends_on` without a health condition would let the API container start and
immediately fail its first connection attempt.

### 7.3 CI: mocking an external dependency, not skipping it

The spec requirement was "no GPU or API calls in CI; mock the LLM client" — the
distinction between **mocking** and **skipping** matters: skipping (e.g. `pytest.skip`
if no API key) means the data-generation pipeline literally never runs in CI, so a
regression that breaks `scripts/01_generate_data.py` wouldn't be caught. Instead, a
`MOCK_LLM=1` environment variable makes the LLM client's `chat()` function return a
deterministic canned response — the *real* pipeline code runs (real Markdown parsing,
real JSON parsing, real fallback-to-template logic when the canned paraphrase response
is empty), only the actual network call is swapped out. This is a general principle:
**mock at the narrowest possible boundary** (here, one function) so as much real code
as possible still executes and is covered by the test.

A secondary detail: Neo4j runs as a **GitHub Actions service container** (not something
the workflow installs itself) — services run as sibling Docker containers alongside the
job, with ports mapped to `localhost` for the job's own steps to connect to, which is
how CI gets a real (if tiny) Neo4j instance without needing to install/manage it
manually in the workflow script.

### 7.4 `uv` and platform-scoped dependency resolution

`uv` (and modern Python packaging generally) can resolve a lockfile for *multiple*
target platforms simultaneously (so the same `uv.lock` works whether you're on macOS or
Linux, with different platform-specific wheels selected at install time) — but by
default it tries to resolve for *every* platform combination including irrelevant ones
(e.g. s390x + Windows), which can produce unsolvable dependency conflicts from
packages that have nothing to do with your actual deployment targets. The fix —
`tool.uv.environments = ["sys_platform == 'darwin'", "sys_platform == 'linux'"]` —
scopes resolution to only the platforms actually used (dev laptop + Docker/CI),
sidestepping irrelevant conflicts entirely. A related real issue: `torch` on Linux
defaults to pulling full CUDA packages (multi-GB) even for CPU-only use (e.g. running
`sentence-transformers` for embeddings with no GPU) — fixed via `tool.uv.sources`
redirecting `torch` specifically to PyTorch's CPU-only wheel index on Linux, which only
works if the package is also listed as a *direct* dependency (uv only applies source
overrides to direct dependencies, not transitive ones pulled in by another package).

---

## 8. Cross-Cutting Concepts

### 8.1 Pydantic for runtime data validation

Used throughout for schema validation at every I/O boundary: the simulator's `Alarm`
and `IncidentBundle` models, the LLM structured-output schemas (`Hypothesis`,
`DiagnosticianOutput`, `RemediationOutput`), and the FastAPI request/response models.
Pydantic validates types at *runtime* (unlike plain type hints, which are just
documentation unless a tool checks them) — e.g. `confidence: float = Field(ge=0.0, le=1.0)`
actually rejects an out-of-range value at construction time, which matters a lot when
the data is coming from an LLM that could in principle emit anything.

### 8.2 Static typing (mypy) vs. runtime validation (Pydantic) — different jobs

mypy catches type errors **before the code ever runs** (e.g. passing a `str` where an
`int` is expected) by statically analyzing the code; Pydantic catches invalid data
**at runtime**, specifically at trust boundaries (API responses, user input) where the
data's shape isn't under your control at write-time. Using both is standard practice:
mypy for internal code correctness, Pydantic for anything crossing a boundary where the
actual data could violate your assumptions regardless of what the type hints say.

### 8.3 Testing patterns used

- **Deterministic unit tests** for pure functions (no I/O): e.g. the apportionment
  algorithm, the alarm deduplication logic, the route-after-diagnostician function.
- **Fixture-based integration tests against a live dependency** (Neo4j): a small,
  hand-built fixture topology (not the full real dataset) loaded under an isolated ID
  namespace (`fx-` prefix) so it can share the *same* database as real data without
  collision, with explicit setup/teardown cleanup — used because Neo4j Community
  Edition doesn't support multiple databases, so "use a separate test database" wasn't
  available; namespacing by ID prefix was the practical alternative.
- **Skip-if-unavailable pattern**: tests that need a live Neo4j or a real API key call
  `pytest.skip(...)` if the dependency isn't configured, rather than failing — lets the
  same test suite run meaningfully in different environments (full local dev, CI with
  a real Neo4j but no API key, etc.) without maintaining separate test suites.
- **One test per named behavior**: tests are named for the specific behavior they
  verify (`test_fiber_cut_on_dual_homed_preagg_does_not_cascade`, not
  `test_fiber_cut_1`) — makes a failing test immediately tell you *what broke*, not
  just *that* something broke.

### 8.4 The "one swappable client" abstraction

All LLM calls go through a single module (`llm/client.py`) that wraps the OpenAI
Python SDK, configured entirely via three environment variables
(`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`). This works because most LLM providers
(including Gemini, and self-hosted vLLM) expose an **OpenAI-compatible API surface** —
same request/response shape, different base URL. The payoff: swapping from the free
Gemini API to a self-hosted fine-tuned model (the Phase 4→5 transition) is a `.env`
change, not a code change — a concrete example of **programming to an interface, not
an implementation**.

---

## 9. Debugging War Stories

These are real bugs hit and fixed during this project, good material for "tell me
about a challenging technical problem" interview questions — each has a clear
symptom, root cause, and fix.

### 9.1 Gemini 3's hidden reasoning tokens silently eating the output budget

**Symptom:** a chat completion call with `max_tokens=10` returned `content: None` with
no error — the response object existed, `finish_reason` was present, but the message
content was empty.

**Root cause:** Gemini's newer model generation does internal "thinking"
(reasoning-before-answering) that consumes part of the token budget *invisibly* —
`total_tokens` in the usage object was 74 even though `completion_tokens` (the visible
output) was only 1. With a 10-token cap, the entire budget was consumed by invisible
reasoning before any visible output could be emitted.

**Fix:** don't cap `max_tokens` aggressively for anything using a reasoning-capable
model; for the actual fine-tuning base model (Qwen3, also a hybrid reasoning model),
explicitly disable thinking mode via `enable_thinking=False` in the chat template,
rather than fighting the token-budget symptom indirectly.

### 9.2 Free-tier rate limits discovered empirically, not documented

**Symptom:** mid-evaluation-run, a 429 error revealed a **daily** quota (500
requests/day on one model, 20/day on another) — not discoverable from public docs,
which just say "limits depend on your usage tier, check AI Studio."

**Approach:** rather than guessing a safe sample size upfront, the system was built to
**fail informatively and allow resuming** — incremental writes to a JSONL file as each
incident is scored (so a mid-run failure doesn't lose completed work), and a
`--limit`/`--output-name` CLI flag to deliberately right-size the evaluation to what
quota actually allows, discovered empirically.

### 9.3 Compounding precision/kernel bugs during QLoRA training on a T4 GPU

This is probably the richest debugging story in the project — four distinct, separate
bugs, each only revealed by fixing the previous one:

1. **`torchvision` binary-incompatible with a freshly-installed `torch`**: installing a
   specific pinned `torch==2.14.1` on a platform (Colab) that already had a different
   `torchvision` version pre-installed left two packages built for *different* CUDA/ABI
   versions coexisting — `torchvision::nms` (a custom CUDA operator) failed to
   register, and because `transformers`' internal module-loading graph touches
   `torchvision` unconditionally (even for pure-text models, via an internal
   object-detection loss-registry import chain), this broke loading *any* model, not
   just vision ones. **Fix:** explicitly pin a `torchvision` version whose own declared
   `torch` requirement matched the pinned `torch` version (checked via PyPI metadata:
   `torchvision>=0.29.1 requires torch>=2.14.0`).

2. **TRL's `assistant_only_loss` kernel hardcodes bf16 regardless of trainer settings**:
   even after explicitly setting `fp16=True, bf16=False` at the trainer level, training
   still crashed with a BFloat16-related error — traced to a *different* code path
   entirely: TRL's optimized "assistant-only loss" kernel (which masks loss to only the
   assistant's tokens, for efficiency) does its internal matrix multiply in bf16
   unconditionally, which requires GPU compute capability ≥ 8.0 (Ampere+) — a T4 is
   compute capability 7.5 (Turing) and simply cannot run that specific operation, full
   stop, regardless of any higher-level precision setting. **Fix:** disable that
   specific feature (`assistant_only_loss=False`) and accept loss computed over the
   full sequence instead — functionally fine, just marginally less training-efficient.

3. **LoRA adapter weights loaded in a different dtype than the trainer's mixed-precision
   mode**: after disabling the problem kernel, a *different* BF16-related crash
   appeared — this time in PyTorch's own gradient-scaler (`GradScaler`, the mechanism
   behind `fp16=True` automatic mixed precision), which cannot "unscale" a BFloat16
   gradient. Root cause: the base model's config declares `bfloat16` as its native
   dtype, and newly-initialized LoRA adapter parameters default to matching that,
   *independent* of the trainer's own fp16 setting. **Fix, round 1:** explicitly force
   `model_init_kwargs={"torch_dtype": torch.float16}` — this didn't fully work either
   (same error persisted), which led to...

4. **The actual fix: don't mix AMP with 4-bit quantization at all.** Realizing the
   previous three attempts were all symptom-chasing around the same underlying
   mismatch, the real fix was to recognize that **this is the standard, well-established
   QLoRA pattern**: the quantized base layers already compute in a fixed precision
   (`bnb_4bit_compute_dtype`), and the small set of trainable LoRA parameters run fine
   in plain fp32 without needing a global automatic-mixed-precision scaler at all.
   Setting `fp16=False, bf16=False` (no trainer-level AMP whatsoever) eliminated the
   entire class of dtype-mismatch errors in one step, because there was no longer a
   single global scaler trying to reconcile tensors of different precisions.

**The meta-lesson, good for an interview answer:** the first three fixes were each
individually reasonable responses to the error message in front of me, but each was
treating a *symptom* of the same root mismatch (AMP's assumption that the whole model
is in one uniform precision, violated by QLoRA's inherently mixed-precision design).
The actual fix came from stepping back and asking "what's the standard, well-trodden
pattern for this exact combination of techniques" rather than continuing to patch
forward from the immediate error.

### 9.4 Training time budget discovered mid-run, requiring a scope cut

**Symptom:** after fixing all training bugs, the first successful training step logged
`130.31s/step` — with 264 total planned steps (3 epochs), that's **~9.5 hours**, far
beyond what a free-tier Colab session reliably allows before disconnection.

**Decision:** reduce to 1 epoch (~88 steps, ~3.2 hours) rather than either (a) silently
accepting a near-certain failure, or (b) over-engineering a checkpoint-resume system
across multiple sessions when a simpler scope reduction solved the actual problem.
**This is a good example of recognizing when the simplest fix (do less work) beats a
more "complete" but more complex one (multi-session resume) given the actual
constraint.**

### 9.5 CI action version pins that were simply wrong

**Symptom:** the first real GitHub Actions run failed immediately with "unable to
resolve action `astral-sh/setup-uv@v8`, unable to find version `v8`" — a version I'd
cited from a web search result that turned out to be inaccurate/unreliable.

**Fix and lesson:** queried the GitHub API directly (`gh api repos/{owner}/{repo}/tags`)
for the actual list of published tags, rather than trusting a secondary source — found
the action only publishes floating major-version tags through `v7`, with the real
latest release being an exact-pinned `v10.3.2`. Also caught `actions/checkout@v4` was
similarly stale (`v7` current). **Lesson: for anything that will actually execute
(not just inform a decision), verify against the authoritative source directly** —
a web search result or memorized "v4 is the standard" assumption isn't a substitute
for checking the actual registry/API when precision matters (here, a non-existent tag
reference fails loudly, which is the *good* outcome; a wrong-but-existing tag could
have failed silently or subtly).

---

## 10. Likely Interview Questions + How to Answer Them

**"Walk me through the architecture."**
→ Start from the user-facing flow (alarm window in, triage report out), then name the
5 LangGraph nodes in order, then mention the two external dependencies (Neo4j for
topology, ChromaDB+BM25 for runbooks) and why each exists. Keep it to ~90 seconds
before pausing for follow-ups.

**"Why LangGraph instead of just chaining LLM calls yourself?"**
→ State management (the `TypedDict` + reducer pattern for accumulating trace/telemetry
automatically across nodes) and conditional routing (the confidence-based loop back to
the Topology Analyst) are both things you'd otherwise hand-rolled with a loop and a
mutable dict — LangGraph gives you that for free with less bespoke state-threading code.

**"How do you know your evaluation isn't just measuring something trivial?"**
→ The vocabulary-leakage story (§3.4) — found it, explained *why* it was easy (shared
authorship of alarm templates and runbook text), fixed it, and reported the harder,
more honest numbers afterward rather than keeping the inflated ones.

**"Tell me about a hard bug."**
→ The four-layer QLoRA/T4 precision bug chain (§9.3) is the richest answer — it has a
clear narrative arc (symptom → wrong fix → different symptom → wrong fix → stepping
back → right fix) and demonstrates systematic debugging rather than guessing.

**"What would you do differently, or what's left incomplete?"**
→ Phase 4's serving step (merging + vLLM) and Phase 5 (latency benchmarks) were not
completed — blocked on free-tier Colab GPU quota mid-debugging, not a design gap. Be
ready to say this plainly rather than hedge around it; it's a legitimate real-world
constraint (cost/compute budget), and the training that *did* complete has real,
measured, non-trivial metrics (loss, token accuracy) to point to.

**"How would this change at real production scale?"**
→ Neo4j Community Edition's single-database limitation (worked around via ID-prefix
namespacing for test fixtures) would push you toward Enterprise Edition or a
per-environment cluster at real scale; the free-tier LLM rate limits would be replaced
by a paid tier with proper SLA; vLLM serving (not completed here) is exactly the
component that would replace "a free third-party API" with "your own fine-tuned model
on your own GPU," which is the whole cost/latency argument the unfinished Phase 4→5
comparison was designed to make concrete.
