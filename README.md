# graph-rag

GraphRAG question answering with Claude, measured against plain RAG on the same documents.

- **Ingestion:** Claude extracts entities and relationships from each document into a knowledge graph. Duplicate entities are merged, communities are detected with Louvain, and Claude writes a summary for each community.
- **Query:**
  - **Local mode** walks the graph around the entities named in the question and adds the best plain-text passages.
  - **Global mode** answers from the community summaries.
  - **Auto mode** routes between the two: collection-wide phrasing, or a question that names no known entity, goes to global mode.

  Every answer cites chunk ids.
- **Baseline:** top-k chunks by BM25, fused with local MiniLM vectors.

Both systems use the same answer prompt and the same model (`claude-opus-5-5`). Everything is stored as local JSON.

## Interface

The Streamlit app (`streamlit run src/graphrag_qa/app.py`) answers a question with both systems side by side. Each answer cites the chunks it used, and the caption under it gives tokens, cost and latency. The question below is PM2 from held-out set 2, and both answers came from the call cache.

![Graph RAG and plain RAG answering the same question side by side](docs/ui-answers.jpg)

Under the graph answer the app draws the subgraph that local mode sent to the model. Here the question names OSPREY (thick outline): the trial links to Saltmarsh Clinical Institute, and Anselm Okoro works at the institute. The other trials and people come from the two-hop neighbourhood.

![Subgraph behind the graph answer for the OSPREY question](docs/subgraph-osprey.jpg)

The subgraph image was drawn from the same DOT that `graphrag-qa ask --offline --dot` writes, at full width; the app shows it in a narrower column.

## Results

**On questions it was never tuned on, the graph at best ties plain RAG, and it costs more per answer.** I evaluated it in three rounds, each on questions the graph side had not been changed for:

| Question set | Graph tuned on it? | Graph | Baseline, 8 chunks | Baseline, 16 chunks |
|---|---|---|---|---|
| `data/golden.json`, 26 questions | yes, four rounds | 45 of 52 | 39 | 44 |
| `data/golden_holdout.json`, 18 new questions, before the fix | no | **18 of 36** | 32 | 33 |
| the same 18, after the fix | yes: the fix was designed from their failures | 33 of 36 | 32 | 33 |
| `data/golden_holdout2.json`, 12 new questions, after the fix | no | **20 of 24** | 20 | 21 |

- **The first held-out set exposed overfitting.** The tie on the original 26 questions came from tuning on them, and on 18 new questions the graph collapsed to half marks.
- **The fix closed most of the gap on fresh questions.** On 12 more new questions, written and committed before the fix was made, the graph scored 20 of 24. The 8-chunk baseline also scored 20 and the 16-chunk baseline 21.
- **The graph answer costs about 55% more** than a 16-chunk baseline answer: $0.039 against $0.025.

All of this is n = 12 to 26 per set, judged by Claude. Only held-out set 2 was run twice (graph and 16-chunk baseline), and every score came out the same both times; see "Second run" below. That shows the tie is stable, not that one point is a real difference: with 12 questions it still could go either way.

### Held-out set 2 (12 new questions, after the fix)

I wrote these questions and committed them (`04d2721`) before changing any code. Before the paid run I ran the free retrieval check on them. Nothing was changed after seeing either result.

Correctness is the mean judge score (0, 1 or 2 against the reference answer) divided by 2. Fact recall is the share of required facts present in the retrieved context.

| System | Multi-hop (4) | Relationship (3) | Global (3) | Single-hop (2) | **All (12)** | Fact recall, all |
|---|---|---|---|---|---|---|
| Baseline, 8 chunks | **1.00** | **1.00** | 0.33 | **1.00** | **0.83** (20 pts) | 0.85 |
| Baseline, 16 chunks | **1.00** | **1.00** | **0.50** | **1.00** | **0.88** (21 pts) | **0.92** |
| Graph, auto mode | **1.00** | 0.83 | **0.50** | **1.00** | **0.83** (20 pts) | 0.90 |

| System | Full marks (2) | Zero | Answer $/query | Median latency | Input tokens/query |
|---|---|---|---|---|---|
| Baseline, 8 chunks | 9 | 1 | $0.020 | 6.3 s | 1,615 |
| Baseline, 16 chunks | 9 | 0 | $0.025 | 7.1 s | 3,006 |
| Graph, auto mode | 8 | 0 | $0.039 | 7.3 s | 6,324 |

The run cost $1.28 (`results/holdout2/`).

Where the graph lost points:

- **Global answers dropped details that the documents have.** All three global questions scored 1. The answers said the documents give no frequency for Kessler's arteritis, no dose for Tymbrel and no evidence for TLX-2, but the source passages state all three. The community reports had left them out. The baselines did no better on these questions (0.33 and 0.50).
- **One relationship question was routed to global mode and lost a fact.** "Which drugs should not be combined with certain other medicines?" names no entity, so the new routing rule sent it to global mode. The reports kept Velorin's interaction and dropped Cardexa's.

#### Second run: how much do scores move?

I asked the 12 questions again with the graph and the 16-chunk baseline, with every call made anew: an empty cache folder, new answers and new judge calls (`--cache-dir data/cache/llm_rerun1`, results in `results/holdout2/rerun1/`). Retrieval is deterministic, so both runs gave the model the same context; only the generation and the judging changed.

| System | First run | Second run | Answers whose score changed |
|---|---|---|---|
| Baseline, 16 chunks | 21 of 24 | 21 of 24 | 0 of 12 |
| Graph, auto mode | 20 of 24 | 20 of 24 | 0 of 12 |

- **The texts changed; the scores did not.** No answer was identical to its first version (about 65% of words in common, median), yet every one kept its score.
- **The judge named the same gaps both times,** for example Cardexa's QT interaction (PR1) and the prevalence of Kessler's arteritis (PG1).
- **What decides a score here is the retrieved context, not chance in the generation.** The points the graph lost come from what its context leaves out, so they repeat.

The second run cost $0.95 ($0.77 answers, $0.18 judge), under its $1.13 cap. Two runs on 12 questions show the results repeat; they do not make the one-point gap between the systems significant.

### The fix (made after held-out set 1)

Two changes, both made from the held-out set 1 failures and committed before set 2 was scored (`b3f7eec`):

- **Local mode is now hybrid.** It adds the 5 best passages from plain text search to its graph passages, and those passages get a reserved share of the context ahead of the relationship list. Before, passages got whatever space the graph sections left, often none.
- **Auto mode sends a question that names no known entity to global mode,** besides the phrase patterns it already had.

The fix made the tuning-set retrieval slightly worse: fact recall in auto mode fell from 0.98 to 0.95, mostly on multi-hop questions (0.97 to 0.88). I did not re-run the paid tuning-set evaluation after the fix, so its answer tables below are for the code before the fix.

### Tried and not adopted: text passages in global mode

After held-out set 2, I checked for free whether global mode would do better if it also got the top plain-text passages. The check measures fact recall only, with no model calls, and covers the questions that auto mode sends to global mode.

| Questions routed to global | Current global mode | Plus 8 passages | Only the 16 best passages |
|---|---|---|---|
| Tuning set (9) | 0.98 | 1.00 | 0.89 |
| Held-out set 1 (6) | 0.88 | 1.00 | 0.92 |
| Held-out set 2 (5) | 0.75 | 0.75 | 0.80 |

The gain appears only on the two sets the graph was tuned on. On held-out set 2 the passages added nothing. Its three global questions ask for something across every document, such as each drug's dosing schedule, and top-8 text search misses the same documents the community reports leave out. I did not adopt the change. Held-out set 2 has now been looked at in detail too, so a further fix would need new questions.

### Held-out set 1 (18 new questions, before the fix)

| System | Multi-hop (6) | Relationship (6) | Global (4) | Single-hop (2) | **All (18)** | Fact recall, all |
|---|---|---|---|---|---|---|
| Baseline, 8 chunks | 0.92 | **1.00** | 0.62 | **1.00** | **0.89** (32 pts) | 0.90 |
| Baseline, 16 chunks | 0.92 | **1.00** | **0.75** | **1.00** | **0.92** (33 pts) | **0.97** |
| Graph, auto mode | 0.42 | 0.67 | 0.38 | 0.50 | **0.50** (18 pts) | 0.72 |
| Graph after the fix (in-sample) | 1.00 | 1.00 | 0.62 | 1.00 | 0.92 (33 pts) | 0.96 |

| System | Full marks (2) | Zero | Answer $/query | Median latency | Input tokens/query |
|---|---|---|---|---|---|
| Baseline, 8 chunks | 14 | 0 | $0.021 | 6.5 s | 1,662 |
| Baseline, 16 chunks | 15 | 0 | $0.029 | 7.8 s | 3,102 |
| Graph, auto mode | 4 | 4 | $0.035 | 7.8 s | 4,280 |
| Graph after the fix (in-sample) | 15 | 0 | $0.041 | 11.7 s | 6,046 |

Latency is given as a median because one baseline call took 122 s on a bad network moment. The first run cost $2.00 and the graph re-run after the fix $0.91 (`results/holdout/`; `full_eval_20261225-210100.json` is the run before the fix).

Why the graph lost before the fix:

- **The router never chose global mode.** All 4 held-out global questions went to local mode. Its patterns matched the phrasing of the original global questions, such as "what role does" and "what business events", and nothing else. In global mode alone, fact recall on these questions would have been 0.81 instead of 0.58.
- **Local mode left out facts that the graph has.** I checked four of the missed facts, and each one is in `data/index/graph.json`:
  - the 11 Calder Bay spin-outs (HS1);
  - the 410 million Pellucid price (HM4);
  - Anselm Okoro's rule that a cardiac signal triggers an independent review (HM5);
  - the trial principal investigators (HR3).

  Local mode picked other entities and relations for the context, and the answer then said the context did not contain them. Graph fact recall was 0.72, against 0.97 for the 16-chunk baseline.
- **Entity linking and relation ranking were shaped by the 26 tuning questions.** The changes in [Runs](#runs) fixed specific misses there and did not carry over to new wording.

### Tuning set: answer quality (run 4, before the fix, judged by Claude)

The tables below are for the 26 questions the graph was tuned on, with the code before the fix. They are in-sample. One run per system, n = 26; the run is `results/full_eval_latest.json`.

Correctness is the mean judge score divided by 2. The judge scores each answer 0, 1 or 2 against the reference answer. Fact recall is the share of the question's required facts that appear in the retrieved context.

| System | Multi-hop (8) | Relationship (8) | Global (6) | Single-hop (4) | **All (26)** | Fact recall, all |
|---|---|---|---|---|---|---|
| Baseline, 8 chunks | 0.75 | 0.75 | 0.58 | 1.00 | **0.75** (39 pts) | 0.81 |
| Baseline, 16 chunks | 0.94 | **0.88** | 0.58 | 1.00 | **0.85** (44 pts) | 0.92 |
| Graph, auto mode | **1.00** | 0.75 | **0.75** | 1.00 | **0.86** (45 pts) | **0.98** |

| System | Full marks (2) | Zero | Answer $/query | Mean / median latency | Input tokens/query |
|---|---|---|---|---|---|
| Baseline, 8 chunks | 16 | 3 | $0.022 | 7.2 s / 6.7 s | 1,645 |
| Baseline, 16 chunks | 18 | 0 | $0.028 | 7.1 s / 7.1 s | 3,061 |
| Graph, auto mode | 19 | 0 | $0.039 | 8.1 s / 8.2 s | 5,445 |

- **Global questions cost the most.** The graph sends every community report on them: about 8,700 input tokens and $0.059 per answer.
- **Retrieval itself takes about 10 ms.** Nearly all latency is generation.
- **Citations:** the three systems made 501 citations in all, and none pointed outside the context they were given.

Against the 16-chunk baseline, question by question:

- **The graph scored higher on 6 questions:** M4, R1, R7, G1, G2 and G3.
- **It scored lower on 5:** R3, R4, R5, R8 and G4.

### What still goes wrong in the graph answers

Seven graph answers scored 1, and none scored 0. I checked the four context gaps below by searching the final contexts for the missing detail.

- **The context lacked the detail (4).**
  - **R4:** OSPREY's sponsor was missing, and the answer said so (fact recall 0.83).
  - **R5:** the context had no Saltmarsh, the trial site that links the two companies.
  - **R8:** the context did not include the cause of the Ferasol recall, contamination at the Vasshavn plant.
  - **G5:** no community report kept Brightwater's 180 million financing. The report prompt now asks for figures, and that report still dropped it.

  R5 and R8 had fact recall 1.0 all the same, because the golden facts for them do not include the missing detail.
- **The context had the facts, but the answer missed them (3).**
  - **R3:** counted "Pravikor and the PCS-4 inhibitor class" as a pair of drugs sharing a target.
  - **G4** and **G6:** left out secondary points such as royalties starting in 2024 and KESTREL-1 results expected in 2025.

### Runs

The baseline answers were made in run 1 and replayed from the cache afterwards, so the baselines never changed.

| Run | Change to the graph side | Graph points (of 52) | Graph correctness | Spend |
|---|---|---|---|---|
| 1 | first evaluation of all three systems | 41 | 0.79 | $2.90 |
| 2 | shared-entity lines show relation labels | 41 | 0.79 | $0.65 |
| 3 | several changes at once (list below) | 44 | 0.85 | $1.26, plus $0.25 to re-generate the reports (counted under ingestion) |
| 4 | fixed a bug that dropped one community report | 45 | 0.86 | $0.44 |

Run 3 changed four things at once, so I can't say which one helped:

- question words "rules"/"monitoring" map to regulatory actions (this fixed M7, which had scored 0);
- a note at the top of the local context says the relation lines are facts from the passages they cite;
- community reports are re-generated with an instruction to keep figures and name every drug, trial and event;
- global mode adds "entities that link several communities".

The bug fixed in run 4: global mode had a 9,000-character limit and silently skipped any report that did not fit. Even at 16,000 it still dropped the Quintavir community, which is the only one that mentions the MARLOW-QV trial. At 20,000 all 7 reports fit.

### Tuning set: retrieval only (free, deterministic, gated in CI)

Fact recall of the context each system builds, with BM25 only / with BM25 + MiniLM vectors. Graph retrieval does not use vectors.

| System | Multi-hop | Relationship | Global | Single-hop | All | Context chars |
|---|---|---|---|---|---|---|
| Baseline, 4 chunks | 0.62 / 0.66 | 0.71 / 0.75 | 0.31 / 0.50 | 1.00 | 0.64 / 0.70 | 1.7k / 1.9k |
| Baseline, 8 chunks | 0.70 / 0.77 | 0.80 / 0.82 | 0.47 / 0.70 | 1.00 | 0.72 / 0.81 | 3.1k / 3.8k |
| Baseline, 16 chunks | 0.77 / 0.85 | 0.80 / 0.96 | 0.47 / 0.89 | 1.00 | 0.74 / 0.92 | 4.7k / 7.5k |
| Graph, local only | 0.88 | 1.00 | 0.70 | 1.00 | 0.89 | 9.4k |
| Graph, global only | 1.00 | 1.00 | 0.97 | 0.92 | 0.98 | 19.7k |
| Graph, auto mode | 0.88 | 1.00 | 0.97 | 1.00 | 0.95 | 13.0k |

The graph rows are for the code after the fix. Before it, auto mode had 0.98 overall and 0.97 on multi-hop, with 11.4k characters of context.

- **The graph's edge in fact recall is largest over a BM25-only baseline.** MiniLM vectors close much of the gap once the baseline gets 16 chunks.
- **The graph also reads more text** than any baseline. Part of its recall comes from that.

### Ingestion and spend

Ingestion of 33 documents (2,544 words, 38 chunks):

- **Output:** 192 entity mentions merged into 98 entities, with 178 relations.
- **Merges:** 7 merges of duplicate entities.
- **Communities:** 7, all summarised.
- **Errors:** none.

| Step | Cost |
|---|---|
| Extraction (33 calls) | $0.914 |
| Entity dedup (1 call) | $0.033 |
| Community reports, first version (7 calls) | $0.226 |
| Community reports, re-generated for run 3 (7 calls; extraction and dedup came from the cache) | $0.254 |
| **Ingestion total** | **$1.43** (estimated beforehand for one pass: $2.3) |
| Evaluation runs 1–4 on the tuning set (answers and judgements) | $5.25 |
| Held-out set 1, 18 questions × 3 systems | $2.00 |
| Held-out set 1, graph re-run after the fix (baselines from the cache) | $0.91 |
| Held-out set 2, 12 questions × 3 systems | $1.28 |
| Held-out set 2, second run of the graph and the 16-chunk baseline, no cache | $0.95 |
| **Total spent** | **$11.82** (approved cap: $12) |

`results/ingest_report_run1.json` is the report of the first ingestion; `data/index/ingest_report.json` is the current one.

**Cost against benefit.** On this corpus the graph is not worth its cost. On the latest held-out questions it tied plain RAG (20 points against 20 and 21, out of 24), and it costs more:

- **Up front:** $1.43 of ingestion.
- **Per answer:** about $0.014 more than a 16-chunk baseline answer, roughly 55% more.

**Dedup.** Claude's merges look right except one: it picked "Lumetrin Phase 2 study" as the canonical name for HELIX-3. The trial id survives only as an alias, and the context shows it.

## What has not been verified

- **I wrote the corpus and the questions myself,** knowing what the systems would be asked. The documents were written so that facts such as shared side effects are spread across several of them. That design favours graph retrieval, so a real collection could come out differently in either direction.
- **The graph side was tuned on the same 26 questions.** It went from 41 to 45 points over four rounds of reading its failures and changing:
  - the entity linker (it now uses only capitalised or id-like words);
  - the words that map a question to entity types;
  - how the context is formatted;
  - the community report prompt;
  - the global-mode budget.

  The baseline got no tuning beyond its chunk count. On the 18 questions of held-out set 1 the graph then fell to 0.50, against 0.92 for the 16-chunk baseline.
- **Held-out set 1 is now a tuning set too.** I designed the fix from its failures, so its after-the-fix score (33 of 36) is in-sample. Only held-out set 2 (12 questions) measures the fixed graph on unseen questions, and I ran its free retrieval check before its paid run.
- **I wrote the held-out questions as well,** knowing the corpus, the system and its router patterns. They are new questions, not independent ones.
- **Claude judged Claude.** The judge is the same model as the answerer, and nobody checked its scores against a human. The only check is free and mechanical; see "Checking the judge" below. It cannot show whether the judge favours answers written by its own model.
- **The sample is small.** With 26 questions and one run each:
  - one question moves an 8-question category by up to 0.13, the 6 global questions by up to 0.17, and the 4 single-hop questions by up to 0.25;
  - it moves the total by up to 0.04.

  The graph and the 16-chunk baseline are one judge point apart (45 against 44). Even the global gain is only two points (9 against 7, out of 12).
- **Answer variance was measured once, on one set.** Held-out set 2 was answered and judged twice for the graph and the 16-chunk baseline, and no score changed. The other sets were run once, and two runs are too few to put a number on how often a score flips.
- **Extraction recall was not audited** against a hand-labelled graph. "0 errors" means every call returned valid JSON, not that every relation was found.
- **Fact recall is a string test:** all terms of a fact must appear in one line of the context. It also counts only the facts listed for each question. R5 and R8 scored 1.0 while missing the detail the judge wanted, and R3, G4 and G6 had the facts and still lost points.
- **Global mode is a single prompt** over all community reports from one level of Louvain communities (7 communities). That fits here only because the corpus is small. A larger collection needs a map-reduce over the reports, and that path is not built.
- **Latency was measured once, on a heavily loaded Windows machine,** and includes network time.
- **CI runs no model.** It checks offline tests and BM25-only retrieval recall against `results/retrieval_eval.json`. The paid numbers are from the runs above and are not re-checked.

### Checking the judge

I compared the judge's scores with a string test applied to the answers themselves: the share of each question's listed facts that appear in the answer, with the same one-line rule as for contexts. The comparison covers the 186 judged answers in the four answer runs above (tuning run 4, held-out set 1 before and after the fix, held-out set 2). Duplicate baseline rows are counted once. No model was called.

| Judge score | Answers | Mean share of facts found in the answer |
|---|---|---|
| 2 | 127 | 0.98 |
| 1 | 51 | 0.75 |
| 0 | 8 | 0.23 |

The two measures disagree in two ways, and I read the answers in both groups:

- **The judge gave 2 to 7 answers that miss a string fact.** I read 5. All 5 are right; the string test missed paraphrases such as "60 beds" for "60-bed" and "small molecules" for "small-molecule", or a fact split across two lines.
- **The judge gave 1 to 17 answers that contain every string fact.** I read the judge's stated reason for all 17, and the full answer for 3 of them (R5, HM1 and HR2, graph). Each reason names a real gap or a wrong claim:
  - a key point of the reference that is not in the fact list, such as Saltmarsh as the link between Brightwater and Corvane (R5);
  - a wrong count, such as five trials instead of six (G6, both baselines);
  - a wrong statement, such as "the context gives no reason" for the Ferasol recall (R8, graph).

  One case is strict but within the rubric: HR2 lost a point for leaving out that HELIX-3 resumed with ECG checks at every visit.

So in this sample the judge is consistent with the facts and stricter than the string test, never looser in a way I could find. That supports the relative comparisons above. It is not a human audit, and the analysis is a one-off script, not part of the repository.

## Layout

| Path | What it is |
|---|---|
| `data/corpus/` | 33 short documents about a fictional pharmaceutical world (fictional drugs, targets, companies, people, trials) |
| `data/golden.json` | 26 questions (multi-hop, relationship, global, single-hop controls), each with a reference answer and required facts; the graph was tuned on these |
| `data/golden_holdout.json` | held-out set 1: 18 questions in the same format, committed before any system ran on them; the fix was designed from its failures |
| `data/golden_holdout2.json` | held-out set 2: 12 questions, committed before the fix |
| `data/index/` | the built graph, communities, chunks, raw extractions and the ingestion report |
| `data/cache/llm/` | every Claude call: request hash, response and cost |
| `results/` | `retrieval_eval*.json` (free) and `full_eval_*.json` (paid; one per run, `full_eval_latest.json` is run 4) with every answer and judgement; `results/holdout/` and `results/holdout2/` hold the held-out runs, and `results/holdout2/rerun1/` the second run of set 2 |
| `src/graphrag_qa/` | ingestion (`extract`, `graph`, `communities`, `ingest`), query (`retrieval`, `answer`), `evaluate`, `viz`, `cli`, Streamlit `app` |
| `tests/` | offline tests with a scripted fake model |

## Run

```bash
pip install -e ".[dev,ui,dense]"
pytest
```

Free commands, which work without a key:

```bash
graphrag-qa stats
graphrag-qa ask "Which drugs share a side effect?" --offline --dot subgraph.dot
graphrag-qa eval --retrieval-only --no-dense
streamlit run src/graphrag_qa/app.py
```

- **`ask --offline`** prints the evidence the graph found, with no model call.
- **`--dot`** writes the subgraph behind the answer as Graphviz DOT.
- **The Streamlit app** draws that subgraph next to the baseline's chunks.

**Paid commands** need credentials: `ant auth login`, or set `ANTHROPIC_API_KEY` (ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart).

```bash
graphrag-qa ask "Which trials did Saltmarsh Clinical Institute run, and who sponsored them?"
graphrag-qa ingest --max-usd 5
graphrag-qa eval --max-usd 6
# second run of held-out set 2, every call made again
graphrag-qa eval --golden data/golden_holdout2.json --systems graph,baseline@k16 \
  --cache-dir data/cache/llm_rerun1 --max-usd 1.13 --out results/holdout2/rerun1
```

**Spending cap.** Each paid run takes a hard cap. Before every call, the budget assumes the call uses all of its `max_tokens` and refuses it if that worst case would cross the cap.

**Cache.** Calls are cached on disk by a hash of their full request, and the cache is checked before the budget. A re-run that builds exactly the same contexts is answered from `data/cache/llm/` and bills nothing.

The baseline contexts in `results/` used the MiniLM ONNX model. It is read from `~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx`, or from `GRAPHRAG_EMBED_PATH`. Without it, the baseline falls back to BM25 only, its contexts change, and its calls miss the cache and are billed. The graph contexts do not depend on it.

**Model.** Set `GRAPHRAG_MODEL` to use another model.

## License

MIT
