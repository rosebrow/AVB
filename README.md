# AVB

Two things live in this repository:

* `fascia-swe` — shear-wave elastography pipeline for a fascia-detecting wearable
  (implementation lands via PR).
* `hsi` — HSI V0.2, an evidence-aware causal reasoning agent.

---

## HSI V0.2 — Evidence + Causal Graph

V0.1 ranked hypotheses with fixed weights. V0.2 reasons about them: evidence
carries polarity, quality and relevance; hypotheses are anchored to mechanisms
in a typed causal graph; and the agent's primary output is not a verdict but
the next measurement worth taking.

```bash
python -m hsi report            # full investigation report
python -m hsi next              # ranked next measurements
python -m hsi explain <id>      # audit trail for one hypothesis
python -m hsi counterfactuals   # predicted signature of each mechanism
python -m hsi json              # machine-readable state
```

### Evidence Engine (`hsi/evidence.py`)

Every observation carries:

| field | meaning |
| --- | --- |
| `polarity` | `SUPPORTS`, `CONTRADICTS` or `NEUTRAL` |
| `likelihood_ratio` | raw diagnostic strength, always > 1 |
| `quality` | how much the observation can be trusted |
| `relevance` | how much it bears on the hypothesis |
| `targets` | which hypotheses it speaks to at all |

The applied ratio is `LR ** (quality × relevance)`, inverted for
`CONTRADICTS`. Direction lives in `polarity` and never in the ratio, so a piece
of evidence cannot silently flip meaning — and contradictory evidence *lowers*
a hypothesis instead of being ignored.

### Causal Graph (`hsi/causal_graph.py`)

Typed nodes (`STATE`, `OBSERVABLE`, `OUTCOME`, `CONTEXT`, `ARTIFACT`), typed
signed edges (`CAUSES`, `MODULATES`, `CONSTRAINS`, `INDICATES`, `BIASES`) and
directed path search. Mechanisms in the shipped scenario:

```
Training Load → Recovery → Neuromuscular State → Performance
Mechanical State → Performance
```

### Hypothesis Engine (`hsi/hypotheses.py`)

Transparent odds-form updating, reported two ways:

* `posterior` — each hypothesis updated against its own complement. These do
  not sum to 1, which is correct when explanations are not mutually exclusive.
* `normalized` — renormalised over the set, used wherever a distribution is
  needed (entropy, information gain).

Output for the shipped scenario:

| Hypothesis | Prior | Posterior |
| --- | --- | --- |
| Mechanical constraint | 0.200 | 0.387 |
| Training-load mismatch | 0.180 | 0.356 |
| Recovery limitation | 0.180 | 0.356 |
| Neuromuscular fatigue | 0.140 | 0.291 |
| Metabolic/nutritional | 0.100 | 0.219 |
| Environmental | 0.080 | 0.180 |
| Measurement artifact | 0.120 | 0.064 |

The measurement-artifact hypothesis is demoted by the evidence but never
erased; later contradicting evidence can revive it.

> These are prototype Bayesian-style scores, not validated probabilities.

### Information-Gain Engine (`hsi/information_gain.py`)

Each candidate measurement declares its possible outcomes and
`P(outcome | hypothesis)`. HSI then computes the expected posterior under each
outcome, the mutual information with the hypothesis set, and a
cost/feasibility-adjusted utility:

```
hypotheses → candidate measurement → possible outcomes
  → posterior under each outcome → expected information gain
  → cost / feasibility → next best action
```

### Counterfactual Engine (`hsi/counterfactual.py`)

Interventions propagate along signed edges within the mechanism a hypothesis
claims, so each explanation produces a distinct predicted signature — and
`discriminators()` returns the observables where those predictions disagree.
Removing a mechanical constraint should raise range of motion and performance;
removing a measurement bias should move the recorded time and nothing else.

### Testing

```bash
pytest -q
ruff check .
```
