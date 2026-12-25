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

The measured result on this corpus is mixed:

- **Graph retrieval puts more of the needed facts in front of the model.**
- **Correct answers did not improve to match.** A plain baseline given 16 chunks answered better than the graph, at lower cost. The graph beat a typical 8-chunk baseline only on multi-hop questions.

Every number below comes from `results/`. One run per system; n = 26 questions.

### Answer quality (paid run, judged by Claude)

Correctness is the mean judge score divided by 2. The judge scores each answer 0, 1 or 2 against the reference answer. Fact recall is the share of the question's required facts that appear in the retrieved context.

| System | Multi-hop (8) | Relationship (8) | Global (6) | Single-hop (4) | **All (26)** | Fact recall, all |
|---|---|---|---|---|---|---|
| Baseline, 8 chunks | 0.75 | 0.75 | 0.58 | 1.00 | **0.75** | 0.81 |
| Baseline, 16 chunks | **0.94** | **0.88** | 0.58 | 1.00 | **0.85** | 0.92 |
| Graph, auto mode | 0.88 | 0.75 | 0.58 | 1.00 | **0.79** | **0.94** |

| System | Full marks (2) | Zero | Answer $/query | Mean / median latency | Input tokens/query |
|---|---|---|---|---|---|
| Baseline, 8 chunks | 16 | 3 | $0.022 | 7.0 s / 6.7 s | 1,645 |
| Baseline, 16 chunks | 18 | 0 | $0.028 | 7.1 s / 7.1 s | 3,061 |
| Graph, auto mode | 16 | 1 | $0.034 | 7.4 s / 7.7 s | 4,293 |

**Citations.** The three systems made 497 citations in all, and none pointed outside the context they were given.

**Retrieval time.** Retrieval itself takes about 10 ms. Nearly all latency is generation.

### What went wrong in the graph answers

I read all 10 graph answers that scored below 2 in run 2. In 6 of them, every required fact was in the context. That is why fact recall of 0.94 did not turn into correctness of 0.94.

- **Global questions (5 of the 10: G2–G6).** Every system scored 0.58 on these, so global mode only tied the baselines.
  - In G3 and G5 the community summaries left out a detail: Saltmarsh as the shared trial site, and Brightwater's 180 million financing. Global mode reads only the summaries, so it could not recover them.
  - In G2, G4 and G6 the facts were in the context, but the answer still left points out; G6 counted five trials instead of six.
- **The facts were there, but the answer was wrong or hedged (3: R3, R5, R8).**
  - **R3:** counted "Pravikor and the PCS-4 inhibitor class" as a pair of drugs sharing a target.
  - **R5:** did not connect the two companies through the trial site they share.
  - **R8:** said the context did not give a reason for the Ferasol recall. The contamination was in the context.
- **Retrieval missed (2: M7, R4).**
  - **M7:** after I tightened the entity linker, the question about ARC-201 no longer reached the regulator bulletin. The answer said the context didn't name the regulator. Both baselines answered it.
  - **R4:** the context did not have OSPREY's sponsor (fact recall 0.83). The answer said so instead of guessing.

The graph's clear wins were questions whose facts are spread across many documents:

- **R1** (which drugs share a side effect): the graph scored 2, both baselines 1.
- **M4:** graph 2, baselines 0 and 1.
- **G1:** graph 2, both baselines 1.

### Retrieval only (free, deterministic, gated in CI)

Fact recall of the context each system builds, with BM25 only / with BM25 + MiniLM vectors. Graph retrieval does not use vectors.

| System | Multi-hop | Relationship | Global | Single-hop | All | Context chars |
|---|---|---|---|---|---|---|
| Baseline, 4 chunks | 0.62 / 0.66 | 0.71 / 0.75 | 0.31 / 0.50 | 1.00 | 0.64 / 0.70 | 1.7k / 1.9k |
| Baseline, 8 chunks | 0.70 / 0.77 | 0.80 / 0.82 | 0.47 / 0.70 | 1.00 | 0.72 / 0.81 | 3.1k / 3.8k |
| Baseline, 16 chunks | 0.77 / 0.85 | 0.80 / 0.96 | 0.47 / 0.89 | 1.00 | 0.74 / 0.92 | 4.7k / 7.5k |
| Graph, local only | 0.89 | 0.98 | 0.60 | 1.00 | 0.87 | 8.5k |
| Graph, global only | 0.94 | 0.92 | 0.93 | 0.92 | 0.93 | 8.4k |
| Graph, auto mode | 0.89 | 0.98 | 0.93 | 1.00 | 0.94 | 8.7k |

The graph's edge is largest over a BM25-only baseline. MiniLM vectors close most of the gap once the baseline gets 16 chunks.

### Ingestion and spend

Ingestion of 33 documents (2,544 words, 38 chunks):

- **Output:** 192 entity mentions merged into 98 entities, with 178 relations.
- **Merges:** 7 merges of duplicate entities.
- **Communities:** 7, all summarised.
- **Errors:** none.
- **Calls:** 41 Claude calls, 376 s in total.

| Step | Cost |
|---|---|
| Extraction (33 calls) | $0.914 |
| Entity dedup (1 call) | $0.033 |
| Community summaries (7 calls) | $0.226 |
| **Ingestion total, one-off** | **$1.17** (estimated beforehand: $2.3) |
| Evaluation run 1: 78 answers, 78 judgements | $2.90 |
| Evaluation run 2: 15 graph answers and their judgements redone after a context change; the other 63 answers and 63 judgements came from the cache | $0.65 |
| **Total spent** | **$4.72** (approved cap: $12) |

**No break-even here.** Ingestion is a one-off $1.17, about the price of 35 graph answers. After that, every graph answer costs about $0.006 more than a 16-chunk baseline answer and was not better on this corpus, so the cost is never recovered.

The first evaluation scored the graph 0.79 overall, the same as run 2. Between the runs, the shared-entity lines in the context gained relation labels; this did not change the total.

**Dedup.** Claude's merges look right except one: it picked "Lumetrin Phase 2 study" as the canonical name for HELIX-3. The trial id survives only as an alias, and the context now shows it.

## What has not been verified

- **I wrote the corpus and the questions myself,** knowing what the systems would be asked. The documents were written so that facts such as shared side effects are spread across several of them. That design favours graph retrieval, so a real collection could come out differently in either direction.
- **The graph side was tuned on the same 26 questions.** After the first retrieval check, I changed three things while looking at its misses:
  - the entity linker, which now uses only capitalised or id-like words;
  - the words that map a question to entity types;
  - the shared-entity formatting.

  The baseline got no tuning beyond its chunk count. The graph numbers are in-sample.
- **Claude judged Claude.** The judge is the same model as the answerer. Nobody checked its scores against a human. I read the graph answers that scored below 2 and agree with those judgements; I did not audit the rest.
- **The sample is small.** With 26 questions and one run each:
  - one question moves an 8-question category by up to 0.13, the 6 global questions by up to 0.17, and the 4 single-hop questions by up to 0.25;
  - it moves the total by up to 0.04.

  The 0.06 gap between the graph and the 16-chunk baseline is three judge points (44 against 41 out of 52). That is not a measured difference.
- **Extraction recall was not audited** against a hand-labelled graph. "0 errors" means every call returned valid JSON, not that every relation was found.
- **Fact recall is a string test:** all terms of a fact must appear in one line of the context. It says nothing about whether the model will use them, as R5, R8 and G6 show.
- **Global mode is a single prompt** over the top community summaries from one level of Louvain communities (7 communities). It does not do a map-reduce over many summaries, so results for larger corpora are unknown.
- **Latency was measured once, on a heavily loaded Windows machine,** and includes network time.
- **CI runs no model.** It checks offline tests and BM25-only retrieval recall against `results/retrieval_eval.json`. The paid numbers are from the two runs above and are not re-checked.

## Layout

| Path | What it is |
|---|---|
| `data/corpus/` | 33 short documents about a fictional pharmaceutical world (fictional drugs, targets, companies, people, trials) |
| `data/golden.json` | 26 questions (multi-hop, relationship, global, single-hop controls), each with a reference answer and required facts |
| `data/index/` | the built graph, communities, chunks, raw extractions and the ingestion report |
| `data/cache/llm/` | every Claude call: request hash, response and cost |
| `results/` | `retrieval_eval*.json` (free) and `full_eval_*.json` (paid; `full_eval_latest.json` is run 2) with every answer and judgement |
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
