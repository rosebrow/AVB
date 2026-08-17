"""HSI — an evidence-aware causal reasoning agent.

HSI holds a set of competing explanations, updates them transparently as
evidence arrives, and answers the question that actually advances an
investigation: what should we measure next?
"""

from .agent import HSIAgent
from .causal_graph import (
    CausalGraph,
    CausalPath,
    Edge,
    GraphBuilder,
    Node,
    NodeType,
    RelationType,
)
from .counterfactual import (
    Counterfactual,
    CounterfactualEngine,
    Direction,
    Intervention,
)
from .evidence import Evidence, EvidenceEngine, Polarity
from .hypotheses import Belief, Hypothesis, HypothesisEngine
from .information_gain import (
    InformationGainEngine,
    Measurement,
    MeasurementValue,
    Outcome,
    entropy,
)

__version__ = "0.2.0"

__all__ = [
    "Belief",
    "CausalGraph",
    "CausalPath",
    "Counterfactual",
    "CounterfactualEngine",
    "Direction",
    "Edge",
    "Evidence",
    "EvidenceEngine",
    "GraphBuilder",
    "HSIAgent",
    "Hypothesis",
    "HypothesisEngine",
    "InformationGainEngine",
    "Intervention",
    "Measurement",
    "MeasurementValue",
    "Node",
    "NodeType",
    "Outcome",
    "Polarity",
    "RelationType",
    "__version__",
    "entropy",
]
