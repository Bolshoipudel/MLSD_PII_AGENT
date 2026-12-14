from __future__ import annotations

import ipaddress
import re

from .common import HERE, LABELS, load, resolve


def valid_checksum(kind, surface):
    digits = "".join(c for c in surface if c in "0123456789")

    def weighted(weights, prefix):
        return sum(int(d) * w for d, w in zip(prefix, weights, strict=False)) % 11 % 10

    if kind == "inn":
        if len(digits) == 10:
            return weighted((2, 4, 10, 3, 5, 9, 4, 6, 8), digits[:9]) == int(digits[9])
        if len(digits) == 12:
            return weighted((7, 2, 4, 10, 3, 5, 9, 4, 6, 8), digits[:10]) == int(
                digits[10]
            ) and weighted((3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8), digits[:11]) == int(digits[11])
        return False
    if kind in ("ogrn", "ogrnip"):
        length, modulus = (13, 11) if kind == "ogrn" else (15, 13)
        return len(digits) == length and int(digits[:-1]) % modulus % 10 == int(digits[-1])
    if kind == "snils":
        if len(digits) != 11:
            return False
        total = sum(int(d) * w for d, w in zip(digits[:9], range(9, 0, -1), strict=False))
        return (total if total < 100 else total % 101 % 100) == int(digits[9:])
    if kind == "card":
        if not 13 <= len(digits) <= 19:
            return False
        values = [int(c) for c in reversed(digits)]
        total = sum(
            v if i % 2 == 0 else (2 * v if v < 5 else 2 * v - 9) for i, v in enumerate(values)
        )
        return total % 10 == 0 and len(set(digits)) > 1
    raise ValueError(f"Unknown checksum: {kind}")


class RegexDetector:
    def __init__(self, path=None):
        self.spec = load(path) if path is not None else load(HERE / "rules.json")
        if {r["type"] for r in self.spec} != set(LABELS):
            raise ValueError("Rules must cover all 19 types")
        self.rules = [
            (rule, re.compile(rule["pattern"], 0 if rule.get("case_sensitive") else re.IGNORECASE))
            for rule in self.spec
        ]

    def predict(self, text):
        found = []
        for rule, pattern in self.rules:
            for match in pattern.finditer(text):
                start, end = match.span("entity")
                while end > start and text[end - 1] in ".,;: \t":
                    end -= 1
                if start == end:
                    continue
                surface = text[start:end]
                if rule.get("checksum") and not valid_checksum(rule["checksum"], surface):
                    continue
                if rule["type"] == "IP_ADDRESS":
                    try:
                        ipaddress.ip_address(surface)
                    except ValueError:
                        continue
                found.append(
                    {
                        "start": start,
                        "end": end,
                        "type": rule["type"],
                        "priority": rule["priority"],
                        "rule_id": rule["id"],
                    }
                )
        return resolve(found)

    def explain(self, text):
        spans = self.predict(text)
        return {"combined": spans, "ner": [], "rules": spans}
