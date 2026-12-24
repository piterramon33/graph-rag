"""Entity and relation extraction with Claude, one call per document, chunk-level provenance."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .corpus import Chunk
from .llm import LLM, LLMError

ENTITY_TYPES = [
    "DRUG",
    "PROTEIN_TARGET",
    "CONDITION",
    "SIDE_EFFECT",
    "ORGANIZATION",
    "PERSON",
    "CLINICAL_TRIAL",
    "REGULATORY_ACTION",
    "EVENT",
    "LOCATION",
    "OTHER",
]

SUGGESTED_RELATIONS = (
    "TARGETS, TREATS, HAS_SIDE_EFFECT, DEVELOPED_BY, MARKETED_BY, MANUFACTURED_AT, TESTED_IN, SPONSORED_BY, "
    "CONDUCTED_BY, PRINCIPAL_INVESTIGATOR, DISCOVERED, CHARACTERISED, INVENTED, WORKS_AT, FOUNDED, LEADS, "
    "TRAINED_UNDER, ACQUIRED, PARTNERED_WITH, LICENSED_FROM, LICENSED_TO, ISSUED, CONCERNS, LOCATED_IN, REPORTS_TO"
)

SYSTEM = f"""You build a knowledge graph from documents. Extract the entities and the relationships between them that the text states.

Entity types: {", ".join(ENTITY_TYPES)}.
- Use the most specific, complete name the text gives ("Anselm Okoro", not "Okoro" or "Dr. Okoro"; "KRN-7 kinase").
- A side effect is its own SIDE_EFFECT entity (e.g. "hepatotoxicity"), linked to the drug with HAS_SIDE_EFFECT.
- Name an entity even when the text only refers to it indirectly, if the document makes clear which one it is
  (for example "the company's first KRN-7 compound" in a document about that company's drugs). Never guess.
- description: one sentence with the facts this document gives about the entity.

Relationships: use an uppercase label, preferably one of {SUGGESTED_RELATIONS}; invent a short label only if none fits.
- Direction: source does the action to target ("Velorin" TARGETS "KRN-7 kinase", "ARC-201" SPONSORED_BY "Brightwater Therapeutics").
- description: one self-contained sentence stating the fact, including numbers and dates the text gives.
- chunk_id: the chunk that states the fact. Every source and target must also appear in entities.

Extract only what the document says. Do not add outside knowledge."""


@dataclass
class Extraction:
    doc_id: str
    entities: list[dict] = field(default_factory=list)
    relations: list[dict] = field(default_factory=list)
    error: str = ""


def _schema(chunk_ids: list[str]) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["entities", "relations"],
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["name", "type", "description", "chunk_ids"],
                    "properties": {
                        "name": {"type": "string"},
                        "type": {"type": "string", "enum": ENTITY_TYPES},
                        "description": {"type": "string"},
                        "chunk_ids": {"type": "array", "items": {"type": "string", "enum": chunk_ids}},
                    },
                },
            },
            "relations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["source", "target", "relation", "description", "chunk_id"],
                    "properties": {
                        "source": {"type": "string"},
                        "target": {"type": "string"},
                        "relation": {"type": "string"},
                        "description": {"type": "string"},
                        "chunk_id": {"type": "string", "enum": chunk_ids},
                    },
                },
            },
        },
    }


def render_document(chunks: list[Chunk]) -> str:
    head = f"Document: {chunks[0].title} (id {chunks[0].doc_id})\n\n"
    return head + "\n\n".join(f"[chunk {c.id}]\n{c.text}" for c in chunks)


def clean(raw: dict, doc_id: str, chunk_ids: list[str]) -> Extraction:
    ex = Extraction(doc_id=doc_id)
    names: set[str] = set()
    for e in raw.get("entities", []):
        name = " ".join(str(e.get("name", "")).split())
        if not name:
            continue
        etype = e.get("type") if e.get("type") in ENTITY_TYPES else "OTHER"
        cids = [c for c in e.get("chunk_ids", []) if c in chunk_ids] or chunk_ids[:1]
        ex.entities.append({"name": name, "type": etype, "description": str(e.get("description", "")).strip(), "chunk_ids": cids})
        names.add(name)
    for r in raw.get("relations", []):
        src, tgt = " ".join(str(r.get("source", "")).split()), " ".join(str(r.get("target", "")).split())
        if src not in names or tgt not in names or src == tgt:
            continue
        label = re.sub(r"[^A-Z0-9]+", "_", str(r.get("relation", "RELATED_TO")).upper()).strip("_") or "RELATED_TO"
        cid = r.get("chunk_id") if r.get("chunk_id") in chunk_ids else chunk_ids[0]
        ex.relations.append(
            {"source": src, "target": tgt, "relation": label, "description": str(r.get("description", "")).strip(), "chunk_id": cid}
        )
    return ex


def extract_document(llm: LLM, chunks: list[Chunk]) -> Extraction:
    ids = [c.id for c in chunks]
    try:
        raw, _ = llm.generate_json(
            purpose=f"extract:{chunks[0].doc_id}",
            system=SYSTEM,
            user=render_document(chunks),
            schema=_schema(ids),
            max_tokens=12000,
            effort="low",
        )
    except LLMError as exc:
        return Extraction(doc_id=chunks[0].doc_id, error=str(exc))
    return clean(raw, chunks[0].doc_id, ids)
