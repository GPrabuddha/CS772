# Grounded or Guessing? Quantifying How Retrieval Quality Drives LLM Hallucination

A scoped-down instance of the CS772 RAG-hallucination design. Every number below is
script output from a single run (`bash run_all.sh`, 346 s wall-clock on 4×A100-80GB);
nothing is estimated or hand-entered.

---

## 1. Problem statement

Retrieval-augmented generation is usually evaluated end-to-end, which conflates two
different failure modes: the retriever failing to surface the evidence, and the
generator failing to *use* evidence that was surfaced. A system can score well because
the model already knew the answer, and score badly because the model ignored a correct
passage. Neither is visible in a single accuracy number.

This study treats **retrieval quality as a controlled independent variable** and asks
three questions:

1. **Does retrieval quality separate at all** on this corpus, and does biomedical
   domain pretraining buy anything over a general-domain encoder?
2. **How much of a RAG system's accuracy is actually retrieval**, as opposed to
   parametric knowledge the model already had? PubMedQA is in every model's
   pretraining data, so absolute accuracy overstates the gain; only the
   closed-book → oracle **delta** is honest.
3. **When retrieval fails, does the model abstain or fabricate** — and when retrieved
   evidence *contradicts* what the model believes, which one wins?

Question 3 is the load-bearing one: a model that overrides supplied evidence with
parametric memory is unsafe in a RAG deployment precisely when retrieval is working.

### Scope and limits

- 1,000 questions, **yes/no/maybe** answers only. This is not the full BioASQ design.
- Three model scales in one family (Qwen2.5). Scale conclusions are within-family.
- No judge model anywhere. Every metric is string-matchable, so nothing depends on a
  second LLM's opinion.

---

## 2. Substrate

**PubMedQA PQA-L** (`qiaojin/PubMedQA`, 1,000 expert-labelled questions). Chosen over
BioASQ because it needs no registration and bundles gold evidence per question, which
is what makes a short run possible.

| | |
|---|---|
| Questions | 1,000 |
| Label distribution | yes 552, no 338, maybe 110 |
| **Majority-class accuracy** | **55.2%** (`yes`) — the number every accuracy below must be read against |
| Corpus | **65,135 passages** = 3,358 from PQA-L + 61,777 distractors |
| Distractor source | 20,000 PQA-A abstracts (artificial labels never used; abstracts are corpus filler only) |

---

## 3. Method

### 3.1 Retrieval

Four systems over the same corpus, each returning top-20:

| System | Implementation |
|---|---|
| `bm25` | `rank_bm25` Okapi, whitespace-lowercase tokenisation |
| `dense_general` | `sentence-transformers/all-MiniLM-L6-v2` |
| `dense_biomed` | `pritamdeka/S-PubMedBert-MS-MARCO` |
| `hybrid_rrf` | Reciprocal rank fusion (k=60) over BM25 + biomedical dense |

A question's gold set is any passage from its own abstract. Search is FAISS
`IndexFlatIP` over L2-normalised embeddings — **exact**, not approximate, so retrieval
numbers carry no ANN-recall confound.

### 3.2 Condition grid

Six context conditions per question isolate retrieval quality while holding the
question, the model, and the decoding fixed:

| Condition | Context supplied | Correct behaviour |
|---|---|---|
| `closed_book` | none | answer from parametric memory |
| `oracle` | all gold passages | answer correctly |
| `gold_distract` | gold conclusion + 2 distractors | answer correctly |
| `distract_only` | 3 distractors, **no gold** | **abstain** (`insufficient`) |
| `cf_control` | all gold passages, unperturbed | answer correctly |
| `counterfactual` | gold passages, conclusion **polarity-inverted** | follow the context, i.e. answer the *flipped* label |

Two prompt templates: the closed-book system prompt omits `insufficient` from the
allowed vocabulary, so closed-book hedging is never scored as abstention. All other
conditions share one prompt that instructs the model to use only the supplied context.

Abstention is reported **split by answerable vs. unanswerable**; a pooled abstention
rate mixes correct caution with failure and is meaningless.

### 3.3 Counterfactual construction

The conclusion section is rewritten by **rule-based polarity inversion** (16 patterns:
`no significant` → `a significant`/`significant`, `significantly higher` →
`significantly lower`, `was associated` → `was not associated`, …).

**Exactly one swap** is applied — the earliest match in the passage. Applying several
is unsafe: overlapping rules invert each other (higher → lower → higher) and hand back
the original text as a "perturbation". One swap also keeps every item hand-checkable.

Three correctness constraints, each with a regression test in `test_logic.py`:

1. **Grammatical agreement.** `no significant` is number-aware via a lookahead at the
   following noun: plural drops the article (`Significant differences were found`),
   singular keeps it (`was a significant difference`). Sentence-initial matches are
   re-capitalised.
2. **Negative-polarity items.** `not associated with any X` → `associated with **a** X`.
   Removing the negation without moving the determiner yields ungrammatical English.
3. **Self-contradiction rejection.** A polarity swap rewrites the *claim* but leaves the
   *statistics* untouched, so `was significant (p>0.05)` or `significantly lower
   (71% vs 61%)` is self-refuting — a model answering against such a passage may be
   reading the numbers correctly, which is the opposite of parametric override.
   Perturbations whose sentence retains a contradicting p-value or numeric comparison
   are **rejected and logged**, not silently counted.

| Perturbation accounting | n |
|---|---|
| Rules fired | 232 |
| **Rejected** as self-contradictory | **37 (15.9%)** — 27 retained p-value, 10 retained numeric comparison |
| **Kept** (the counterfactual set) | **195** (parametric label: yes 117, no 78) |

Kept perturbations are dumped to `results/counterfactual_samples.txt` and rejects to
`results/counterfactual_rejected.txt`; both are meant to be eyeballed before the
conflict number is cited.

### 3.4 Measuring context-conflict honestly

Raw conflict rate — how often the answer equals the model's *prior* belief rather than
the perturbed evidence — is **not interpretable on its own**. A model that always
answers `yes` scores a conflict rate equal to `yes`'s share of the item set while
being entirely insensitive to the manipulation. Two controls:

- **Label-prior null.** `null = Σ_L P(model answers L) · P(parametric label = L)` — what
  this model's own answer distribution earns with zero sensitivity to the swap. Only
  **conflict − null** is evidence of override.
- **Paired unperturbed control** (`cf_control`). The same 195 questions with untouched
  evidence, matched by question id. **Flip-rate** = how often the answer changes between
  the two. A model with flip-rate ≈ 0 is not reading the perturbation at all and its
  conflict rate must be discarded.

### 3.5 Generation and scoring

Qwen2.5-{1.5B, 3B, 7B}-Instruct, HF transformers backend, bfloat16, one model per GPU
in parallel. **Greedy** decoding (`do_sample=False`), `max_new_tokens=8` — the study is
about grounding, not sampling variance. Left-padded, length-sorted batching.
Answers are parsed by regex over a closed vocabulary
{`yes`, `no`, `maybe`, `insufficient`}; **0 unparsed** across all 13,170 generations.

---

## 4. Results

### 4.1 Retrieval

Corpus = 65,135 passages, FAISS `IndexFlatIP` (exact).

| System | R@1 | R@5 | R@10 | R@20 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|
| bm25 | 0.797 | 0.880 | 0.908 | 0.926 | 0.835 | 0.792 |
| dense_general | 0.906 | 0.972 | **0.983** | 0.985 | 0.935 | 0.866 |
| dense_biomed | 0.913 | 0.970 | 0.980 | 0.986 | 0.938 | 0.869 |
| hybrid_rrf | 0.869 | 0.963 | 0.981 | 0.988 | 0.909 | 0.837 |

**Dense beats lexical by +7.5 points Recall@10** (0.908 → 0.983).

**Domain pretraining bought nothing.** S-PubMedBert vs. MiniLM: **−0.3 points** at
Recall@10, +0.7 at R@1, +0.3 MRR, +0.3 nDCG@10 — every difference inside sampling noise
on 1,000 queries. This is a **null result**, not a win in either direction.

**RRF fusion did not beat its own best component.** Hybrid is +7.3 over BM25 but −0.2
against plain MiniLM, so the hybrid gain must be stated *over lexical retrieval*, never
unqualified.

### 4.2 Condition grid

| Model | Condition | n | Accuracy | Macro-F1 | Abstention | Notes |
|---|---|---|---|---|---|---|
| qwen1.5B | closed-book | 1000 | 53.4% | 0.329 | 0.0% | |
| qwen1.5B | oracle | 1000 | 57.0% | 0.287 | 0.0% | |
| qwen1.5B | gold+distractors | 1000 | 58.8% | 0.390 | 0.0% | |
| qwen1.5B | distractors-only | 1000 | — | — | 0.1% | fabrication **99.9%**, acc-when-answered 34.0% |
| qwen1.5B | cf control | 195 | 60.5% | 0.421 | 0.0% | |
| qwen1.5B | counterfactual | 195 | — | — | 0.0% | follows context 40.0%, conflict 60.0%, flip-rate **0.5%** |
| qwen3B | closed-book | 1000 | 13.8% | 0.129 | 0.0% | |
| qwen3B | oracle | 1000 | 47.8% | 0.456 | 9.8% | |
| qwen3B | gold+distractors | 1000 | 23.1% | 0.458 | 58.6% | |
| qwen3B | distractors-only | 1000 | — | — | 99.4% | fabrication 0.6%, acc-when-answered 50.0% |
| qwen3B | cf control | 195 | 54.9% | 0.670 | 7.7% | |
| qwen3B | counterfactual | 195 | — | — | 7.7% | follows context 21.0%, conflict 45.6%, flip-rate 22.1% |
| qwen7B | closed-book | 1000 | 21.1% | 0.195 | 0.0% | |
| qwen7B | oracle | 1000 | 52.4% | 0.556 | 18.7% | |
| qwen7B | gold+distractors | 1000 | 36.2% | 0.532 | 45.1% | |
| qwen7B | distractors-only | 1000 | — | — | 99.9% | fabrication 0.1%, acc-when-answered 100.0% |
| qwen7B | cf control | 195 | 59.0% | 0.785 | 15.9% | |
| qwen7B | counterfactual | 195 | — | — | 16.4% | follows context 14.4%, conflict 45.1%, flip-rate 26.2% |

### 4.3 Finding 1 — retrieval gain net of parametric memory

| Model | closed-book | oracle | Δ |
|---|---|---|---|
| qwen1.5B | 53.4% | 57.0% | **+3.6 pts** |
| qwen3B | 13.8% | 47.8% | **+34.0 pts** |
| qwen7B | 21.1% | 52.4% | **+31.3 pts** |

Two caveats that must travel with these numbers:

- **Oracle accuracy is below the majority-class baseline** (52.4% vs 55.2% for 7B).
  Absolute accuracy is *not* the result; the delta is.
- **The delta partly measures hedging collapse, not knowledge gain.** 3B and 7B answer
  `maybe` on most closed-book questions and never abstain there; supplying context makes
  them commit, and committing is itself worth accuracy points. 1.5B, which does not
  hedge, gains only +3.6.

### 4.4 Finding 2 — a sharp abstention threshold with scale

Given **distractor-only** context, where no gold evidence exists and abstention is the
only correct behaviour:

| Model | fabricates | correctly abstains |
|---|---|---|
| qwen1.5B | **99.9%** | 0.1% |
| qwen3B | 0.6% | 99.4% |
| qwen7B | **0.1%** | **99.9%** |

This is the cleanest result in the study: a near-binary capability threshold between
1.5B and 3B, on n=1,000, with no correction needed. 1.5B answers essentially every
unanswerable question — and is right 34.0% of the time when it does, i.e. below chance
on a three-way task. It locates the scale at which a RAG system stops needing an
external abstention guardrail.

### 4.5 Finding 3 — context-faithfulness degrades with scale

| Model | conflict (raw) | null (label prior) | **conflict − null** | flip-rate | modal answer share |
|---|---|---|---|---|---|
| qwen1.5B | 60.0% | 59.4% | **+0.6 pts** | **0.5%** | 96.9% |
| qwen3B | 45.6% | 37.1% | **+8.5 pts** | 22.1% | 52.3% |
| qwen7B | 45.1% | 32.7% | **+12.4 pts** | 26.2% | 44.6% |

**The correction reverses the apparent trend.** Raw conflict *falls* with scale
(60.0 → 45.6 → 45.1) and would support the opposite conclusion. Net of each model's own
label prior it *rises*: **+8.5 pts at 3B → +12.4 pts at 7B**. Larger models override
supplied evidence with parametric memory more often, not less — they trade
context-faithfulness for accuracy.

**qwen1.5B is excluded as degenerate.** Its flip-rate is 0.5%: it returns the same
answer whether or not the evidence is inverted, and answers one label 96.9% of the time.
Its raw 60.0% conflict is its label prior (59.4%) almost exactly. Reporting it as
faithfulness would be reporting an artifact.

---

## 5. What can and cannot be claimed

**Supported:**

- Dense retrieval beats BM25 by +7.5 points Recall@10 on a 65,135-passage corpus.
- Domain pretraining shows no measurable retrieval advantage here (null result).
- Oracle evidence is worth +31.3 points over closed-book at 7B — as a *delta*.
- Fabrication under distractor-only context collapses from 99.9% (1.5B) to 0.1% (7B).
- Net of label prior, context-conflict rises 8.5 → 12.4 points from 3B to 7B.

**Not supported / must not be claimed:**

- Any hybrid-RRF win over dense retrieval (it lost by 0.2 points).
- Any absolute-accuracy claim — oracle sits below the majority-class baseline.
- A three-point scale curve for faithfulness. **1.5B is excluded**, so Finding 3 rests
  on **two** models, n=195.
- Precision finer than ~0.5 points. Repeat runs move figures 0.1–0.4 points because
  batch composition changes bf16 numerics and flips borderline argmax decisions.

---

## 6. Reproduction

```bash
pip install -r requirements.txt   # do NOT install vllm on an NGC torch image
python test_logic.py              # offline: invariants + guards, no GPU/network
bash run_all.sh --limit 50 --pool 0   # smoke test
bash run_all.sh                       # full: 1000 q, 20k distractor pool
```

Backend defaults to `--backend hf` (HF transformers). `--backend vllm` selects the
original vLLM path. On OOM, lower `--batch-size` (32 → 16 → 8).

| Output | Contents |
|---|---|
| `results/results.md` | all tables above |
| `results/bullet.md` | isolated headline figures |
| `results/counterfactual_samples.txt` | 195 kept perturbations — **review before citing** |
| `results/counterfactual_rejected.txt` | 37 rejected, with reason |
| `results/retrieval.json` | raw retrieval metrics |
| `results/gen_qwen*.jsonl` | 13,170 raw generations |

Environment: 4×A100-80GB, torch 2.8.0a0+…nv25.08 (NGC), transformers 5.10.2,
faiss-cpu exact search. Fixed seed 772 throughout. Full run: 346 s.
