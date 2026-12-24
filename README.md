# graph-rag

GraphRAG question answering with Claude: an ingestion pipeline extracts entities and relationships from a
document collection into a knowledge graph, deduplicates entities, detects communities and summarises them;
the query side answers with graph traversal (local mode) or community summaries (global mode), with
citations, and is measured against a plain BM25/vector RAG baseline on the same corpus.

**Status: built and tested offline. The paid ingestion and evaluation run has not happened yet, so there are
no measured numbers in this README yet.**

## Layout

| Path | What it is |
|---|---|
| `data/corpus/` | 33 short documents about a fictional pharmaceutical world (fictional drugs, companies, people) |
| `data/golden.json` | 26 questions: multi-hop, relationship, global and single-hop controls, with reference answers and required facts |
| `src/graphrag_qa/` | ingestion (`extract`, `graph`, `communities`, `ingest`), query (`retrieval`, `answer`), `evaluate`, `cli`, Streamlit `app` |
| `tests/` | offline tests with a scripted fake model |

## Run

```bash
pip install -e ".[dev]"
pytest
```

Paid steps (need `ANTHROPIC_API_KEY`; every run takes a hard spending cap):

```bash
graphrag-qa ingest --max-usd 5
graphrag-qa eval --max-usd 6
```
