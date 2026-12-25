from .common import fill_gaps


class HybridDetector:
    def __init__(self, model, rules):
        self.model, self.rules = model, rules

    def predict(self, text):
        return fill_gaps(self.model.predict(text), self.rules.predict(text))

    def explain(self, text):
        from .common import overlaps

        model, rules = self.model.predict(text), self.rules.predict(text)
        decisions = []
        for span in rules:
            blockers = [e for e in model if overlaps(span, e)]
            decisions.append(
                dict(
                    span,
                    accepted=not blockers,
                    blocked_by=blockers,
                    reason="model_overlap" if blockers else "accepted",
                )
            )
        return {
            "combined": fill_gaps(model, rules),
            "ner": model,
            "rules": rules,
            "decisions": decisions,
        }
