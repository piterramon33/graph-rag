# graph-rag

GraphRAG question answering with Claude, measured against plain RAG on the same documents.

- **Ingestion:** Claude extracts entities and relationships from each document into a knowledge graph. Duplicate entities are merged, communities are detected with Louvain, and Claude writes a summary for each community.
- **Query:**
  - **Local mode** walks the graph around the entities named in the question.
  - **Global mode** answers from the community summaries.
  - **Auto mode** routes between the two.

  Every answer cites chunk ids.
- **Baseline:** top-k chunks by BM25, fused with local MiniLM vectors.

Both systems use the same answer prompt and the same model (`claude-opus-5-5`). Everything is stored as local JSON.

## Results

**On questions the graph was not tuned on, plain RAG is far better.** I tuned the graph side over four rounds against the 26 questions in `data/golden.json`. On those questions it ended level with a 16-chunk baseline: 45 judge points against 44, out of 52.

I then wrote 18 new questions (`data/golden_holdout.json`) and committed them before running any system on them. On the new questions:

- the graph scored **18 of 36 points**;
- the 8-chunk baseline scored 32 and the 16-chunk baseline 33.

The gain on the original set was overfitting to those questions.

### Held-out questions (18 new questions, run once, nothing changed afterwards)

Correctness is the mean judge score (0, 1 or 2 against the reference answer) divided by 2. Fact recall is the share of required facts present in the retrieved context.

| System | Multi-hop (6) | Relationship (6) | Global (4) | Single-hop (2) | **All (18)** | Fact recall, all |
|---|---|---|---|---|---|---|
| Baseline, 8 chunks | 0.92 | **1.00** | 0.62 | **1.00** | **0.89** (32 pts) | 0.90 |
| Baseline, 16 chunks | 0.92 | **1.00** | **0.75** | **1.00** | **0.92** (33 pts) | **0.97** |
| Graph, auto mode | 0.42 | 0.67 | 0.38 | 0.50 | **0.50** (18 pts) | 0.72 |

| System | Full marks (2) | Zero | Answer $/query | Median latency | Input tokens/query |
|---|---|---|---|---|---|
| Baseline, 8 chunks | 14 | 0 | $0.021 | 6.5 s | 1,662 |
| Baseline, 16 chunks | 15 | 0 | $0.029 | 7.8 s | 3,102 |
| Graph, auto mode | 4 | 4 | $0.035 | 7.8 s | 4,280 |

Latency is given as a median because one baseline call took 122 s on a bad network moment. The run cost $2.00 in all (`results/holdout/`).

Why the graph lost:

- **The router never chose global mode.** All 4 held-out global questions went to local mode. Its patterns match the phrasing of the original global questions, such as "what role does" and "what business events", and nothing else. In global mode alone, fact recall on these questions would have been 0.81 instead of 0.58 (free retrieval check in `results/holdout/retrieval_eval.json`).
- **Local mode left out facts that the graph has.** I checked four of the missed facts, and each one is in `data/index/graph.json`:
  - the 11 Calder Bay spin-outs (HS1);
  - the 410 million Pellucid price (HM4);
  - Anselm Okoro's rule that a cardiac signal triggers an independent review (HM5);
  - the trial principal investigators (HR3).

  Local mode picked other entities and relations for the context, and the answer then said the context did not contain them. Graph fact recall was 0.72, against 0.97 for the 16-chunk baseline.
- **Entity linking and relation ranking were shaped by the 26 tuning questions.** The changes in [Runs](#runs) fixed specific misses there and did not carry over to new wording.

I have not changed anything after seeing these results. A fix would have to be checked on yet another set of unseen questions.

### Tuning set: answer quality (final run, judged by Claude)

The tables below are for the 26 questions the graph was tuned on. They are in-sample; the held-out results above are the fair comparison. One run per system, n = 26; the final run is `results/full_eval_latest.json`.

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
| Graph, local only | 0.97 | 0.98 | 0.60 | 1.00 | 0.89 | 8.6k |
| Graph, global only | 1.00 | 1.00 | 0.97 | 0.92 | 0.98 | 19.7k |
| Graph, auto mode | 0.97 | 0.98 | 0.97 | 1.00 | 0.98 | 11.4k |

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
| Held-out evaluation, 18 questions × 3 systems | $2.00 |
| **Total spent** | **$8.68** (approved cap: $12) |

`results/ingest_report_run1.json` is the report of the first ingestion; `data/index/ingest_report.json` is the current one.

**Cost against benefit.** On this corpus the graph is not worth its cost. It did better on the collection-wide questions in the tuning set, but on held-out questions it was worse in every category. It also costs more:

- **Up front:** $1.43 of ingestion.
- **Per answer:** about $0.011 more than a 16-chunk baseline answer.

**Dedup.** Claude's merges look right except one: it picked "Lumetrin Phase 2 study" as the canonical name for HELIX-3. The trial id survives only as an alias, and the context shows it.

## What has not been verified

- **I wrote the corpus and the questions myself,** knowing what the systems would be asked. The documents were written so that facts such as shared side effects are spread across several of them. That design favours graph retrieval, so a real collection could come out differently in either direction.
- **The graph side was tuned on the same 26 questions.** It went from 41 to 45 points over four rounds of reading its failures and changing:
  - the entity linker (it now uses only capitalised or id-like words);
  - the words that map a question to entity types;
  - how the context is formatted;
  - the community report prompt;
  - the global-mode budget.

  The baseline got no tuning beyond its chunk count. The final graph numbers are in-sample. On the 18 held-out questions the graph fell to 0.50, against 0.92 for the 16-chunk baseline.
- **Claude judged Claude.** The judge is the same model as the answerer. Nobody checked its scores against a human. I read the graph answers that scored below 2 and agree with those judgements; I did not audit the rest.
- **The sample is small.** With 26 questions and one run each:
  - one question moves an 8-question category by up to 0.13, the 6 global questions by up to 0.17, and the 4 single-hop questions by up to 0.25;
  - it moves the total by up to 0.04.

  The graph and the 16-chunk baseline are one judge point apart (45 against 44). Even the global gain is only two points (9 against 7, out of 12).
- **Answer variance was not measured.** Each answer was generated once. Re-asking the same question can change its score.
- **Extraction recall was not audited** against a hand-labelled graph. "0 errors" means every call returned valid JSON, not that every relation was found.
- **Fact recall is a string test:** all terms of a fact must appear in one line of the context. It also counts only the facts listed for each question. R5 and R8 scored 1.0 while missing the detail the judge wanted, and R3, G4 and G6 had the facts and still lost points.
- **Global mode is a single prompt** over all community reports from one level of Louvain communities (7 communities). That fits here only because the corpus is small. A larger collection needs a map-reduce over the reports, and that path is not built.
- **Latency was measured once, on a heavily loaded Windows machine,** and includes network time.
- **CI runs no model.** It checks offline tests and BM25-only retrieval recall against `results/retrieval_eval.json`. The paid numbers are from the runs above and are not re-checked.

## Layout

| Path | What it is |
|---|---|
| `data/corpus/` | 33 short documents about a fictional pharmaceutical world (fictional drugs, targets, companies, people, trials) |
| `data/golden.json` | 26 questions (multi-hop, relationship, global, single-hop controls), each with a reference answer and required facts; the graph was tuned on these |
| `data/golden_holdout.json` | 18 held-out questions in the same format, committed before any system ran on them |
| `data/index/` | the built graph, communities, chunks, raw extractions and the ingestion report |
| `data/cache/llm/` | every Claude call: request hash, response and cost |
| `results/` | `retrieval_eval*.json` (free) and `full_eval_*.json` (paid; one per run, `full_eval_latest.json` is run 4) with every answer and judgement; `results/holdout/` holds the held-out run |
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
```

**Spending cap.** Each paid run takes a hard cap. Before every call, the budget assumes the call uses all of its `max_tokens` and refuses it if that worst case would cross the cap.

**Cache.** Calls are cached on disk by a hash of their full request, and the cache is checked before the budget. A re-run that builds exactly the same contexts is answered from `data/cache/llm/` and bills nothing.

The baseline contexts in `results/` used the MiniLM ONNX model. It is read from `~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx`, or from `GRAPHRAG_EMBED_PATH`. Without it, the baseline falls back to BM25 only, its contexts change, and its calls miss the cache and are billed. The graph contexts do not depend on it.

**Model.** Set `GRAPHRAG_MODEL` to use another model.

## License

MIT
