from graphrag_qa.answer import answer, offline_answer, parse_citations
from graphrag_qa.retrieval import baseline, global_search, graph_search, link_entities, local, route


def test_ingest_builds_deduplicated_graph(tiny_index):
    index, report = tiny_index
    g = index.graph
    names = {d["name"] for _, d in g.nodes(data=True)}
    # "ZX-1 kinase" / "ZX-1 Kinase" merge by normalisation; Claude merges the synonym pair.
    assert "hepatotoxicity" in names and "liver toxicity" not in names
    assert sum(1 for n in names if n.lower() == "zx-1 kinase") == 1
    assert "Nobody" not in names  # dangling relation dropped
    assert g.nodes["hepatotoxicity"]["aliases"] == {"liver toxicity"}
    rels = {d["relation"] for _, _, d in g.edges(data=True)}
    assert "DEVELOPED_BY" in rels  # label normalised from "developed by"
    assert report["entities"] == g.number_of_nodes()
    assert report["extraction_errors"] == []
    assert report["merges"] >= 2


def test_every_relation_keeps_provenance(tiny_index):
    index, _ = tiny_index
    for _, _, d in index.graph.edges(data=True):
        assert d["chunk_id"] in index.chunk_by_id


def test_communities_summarised_with_valid_citations(tiny_index):
    index, _ = tiny_index
    assert index.communities
    for c in index.communities:
        for f in c.findings:
            assert all(cid in c.chunk_ids for cid in f["chunk_ids"])  # bogus id filtered out


def test_entity_linking_names_surnames_and_types(tiny_index):
    index, _ = tiny_index
    named, types = link_entities(index, "Which drugs share a side effect with Alphazol, and what did Dunn find?")
    assert "alphazol" in named and "cara dunn" in named
    assert {"DRUG", "SIDE_EFFECT"} <= types


def test_local_search_finds_path_and_shared_neighbour(tiny_index):
    index, _ = tiny_index
    ret = local(index, "What connects Cara Dunn to Bolt Bio?")
    assert "Paths between" in ret.context
    assert "Bolt Bio" in ret.context and "Cara Dunn" in ret.context
    ret2 = local(index, "Which drugs share a side effect?")
    assert (
        "hepatotoxicity [SIDE_EFFECT] is connected to: Alphazol (HAS_SIDE_EFFECT), Betamab (HAS_SIDE_EFFECT)" in ret2.context
    )
    assert ret2.edges and ret2.chunk_ids


def test_global_and_routing(tiny_index):
    index, _ = tiny_index
    assert route("What are the main themes across the corpus?") == "global"
    assert route("Who discovered ZX-1?") == "local"
    ret = global_search(index, "main themes")
    assert ret.mode == "global" and "Community C0" in ret.context
    assert graph_search(index, "What are the main themes?", "auto").mode == "global"


def test_baseline_bm25(tiny_index):
    index, _ = tiny_index
    ret = baseline(index, "Who discovered ZX-1 kinase?", k=1, dense=False)
    assert ret.chunk_ids == ["person-cara#1"] and ret.mode == "bm25"


def test_answer_flags_invalid_citations(tiny_index, fake_llm):
    index, _ = tiny_index
    ret = local(index, "Which drugs share a side effect?")
    ans = answer(fake_llm, "Which drugs share a side effect?", ret)
    assert ans.invalid_citations == ["made-up#1"]
    assert len(ans.citations) == 2
    assert offline_answer(ret).text.startswith("(offline mode")


def test_parse_citations_groups():
    assert parse_citations("x [a-b#1, c#2] y [a-b#1] [not a cite]") == ["a-b#1", "c#2"]
