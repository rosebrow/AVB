import pytest

from hsi import GraphBuilder, NodeType, RelationType
from hsi.scenarios.performance_decline import build_graph


def test_paths_follow_direction_only():
    graph = build_graph()
    assert graph.paths("training_load", "performance")
    assert graph.paths("performance", "training_load") == []


def test_path_sign_multiplies_edge_signs():
    graph = build_graph()
    (path,) = [
        p
        for p in graph.paths("training_load", "performance")
        if p.nodes
        == ("training_load", "recovery", "neuromuscular_state", "performance")
    ]
    assert path.sign == -1
    assert 0.0 < path.strength < 1.0


def test_downstream_reports_net_direction():
    graph = build_graph()
    effects = graph.downstream("training_load")
    assert effects["recovery"] == -1
    assert effects["performance"] == -1
    assert effects["sprint_time"] == 1


def test_unknown_nodes_and_bad_edges_are_rejected():
    builder = GraphBuilder().node("a", "A", NodeType.STATE)
    with pytest.raises(KeyError):
        builder.edge("a", "missing", RelationType.CAUSES)
    with pytest.raises(ValueError):
        builder.node("b", "B", NodeType.OUTCOME).edge(
            "a", "b", RelationType.CAUSES, sign=0
        )


def test_cycles_do_not_produce_infinite_paths():
    graph = (
        GraphBuilder()
        .node("a", "A", NodeType.STATE)
        .node("b", "B", NodeType.STATE)
        .edge("a", "b", RelationType.CAUSES)
        .edge("b", "a", RelationType.CAUSES)
        .build()
    )
    assert len(graph.paths("a", "b")) == 1
