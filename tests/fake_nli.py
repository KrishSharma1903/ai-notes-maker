from types import SimpleNamespace

import numpy as np

ENTAILED = 0.9
NOT_ENTAILED = 0.1


class FakeNLIModel:
    def __init__(self, label2id=None):
        self.config = SimpleNamespace(label2id=label2id or {"contradiction": 0, "entailment": 1, "neutral": 2})
        self.hypotheses = []

    def predict(self, pairs, apply_softmax=True, show_progress_bar=False):
        rows = []
        for premise, hypothesis in pairs:
            self.hypotheses.append(hypothesis)
            entailment = ENTAILED if hypothesis.lower().rstrip(".") in premise.lower() else NOT_ENTAILED
            scores = [0.0, 0.0, 0.0]
            scores[self.config.label2id["entailment"]] = entailment
            scores[self.config.label2id["neutral"]] = 1 - entailment
            rows.append(scores)
        return np.array(rows)
