import re
from dataclasses import dataclass

import yaml

from kb.labels import (
    NAME_PATTERN,
    LabelError,
    PartialLabel,
    PolicyError,
    Sensitivity,
    intersect_groups,
    check_catalog,
)

RULE_KEYS = {"name", "pattern", "validator", "raise_to", "add_topics", "restrict_to_groups", "pii", "flag"}
LLM_KEYS = {"enabled", "model", "threshold"}
SUSPECT_INJECTION = "suspect_injection"
REDACTED = "[redacted]"

NRIC_WEIGHTS = (2, 7, 6, 5, 4, 3, 2)
NRIC_LETTERS = {"S": "JZIHGFEDCBA", "T": "JZIHGFEDCBA", "F": "XWUTRQPNMLK", "G": "XWUTRQPNMLK"}


def nric_checksum(value):
    prefix, digits, letter = value[0], value[1:8], value[8]
    if prefix == "M":
        return True
    total = sum(int(d) * w for d, w in zip(digits, NRIC_WEIGHTS))
    if prefix in "TG":
        total += 4
    return NRIC_LETTERS[prefix][total % 11] == letter


VALIDATORS = {"nric_checksum": nric_checksum}


@dataclass(frozen=True)
class ClassifierRule:
    name: str
    pattern: re.Pattern
    validator: str | None
    partial: PartialLabel | None
    pii: str | None
    flag: bool

    def matches(self, text):
        return [
            m for m in self.pattern.finditer(text)
            if self.validator is None or VALIDATORS[self.validator](m.group(0))
        ]


@dataclass(frozen=True)
class LLMSettings:
    enabled: bool = False
    model: str = "llama3"
    threshold: float = 0.8


@dataclass(frozen=True)
class Classifier:
    rules: tuple
    llm: LLMSettings

    @property
    def label_rules(self):
        return frozenset(r.name for r in self.rules if r.partial is not None)

    def redact(self, text):
        for rule in self.rules:
            if rule.partial is not None or rule.pii:
                for match in reversed(rule.matches(text)):
                    text = text[:match.start()] + REDACTED + text[match.end():]
        return text


@dataclass(frozen=True)
class Findings:
    rules: frozenset
    partial: PartialLabel | None
    pii: frozenset
    suspect_injection: bool


def _names(raw, key, origin):
    values = raw.get(key, [])
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise PolicyError(f"{origin}: '{key}' must be a list of names")
    return frozenset(values)


def _rule(raw, origin, catalog):
    if not isinstance(raw, dict):
        raise PolicyError(f"{origin}: must be a mapping")
    unknown = set(raw) - RULE_KEYS
    if unknown:
        raise PolicyError(f"{origin}: unknown keys {sorted(unknown)}")
    name = raw.get("name")
    if not isinstance(name, str) or not NAME_PATTERN.match(name):
        raise PolicyError(f"{origin}: 'name' must match [a-z0-9_]+")
    origin = f"{origin} ({name})"
    if not isinstance(raw.get("pattern"), str):
        raise PolicyError(f"{origin}: needs a string 'pattern'")
    try:
        pattern = re.compile(raw["pattern"])
    except re.error as e:
        raise PolicyError(f"{origin}: bad pattern: {e}") from e
    validator = raw.get("validator")
    if validator is not None and validator not in VALIDATORS:
        raise PolicyError(f"{origin}: unknown validator {validator!r}")
    pii = raw.get("pii")
    if pii is not None and not (isinstance(pii, str) and NAME_PATTERN.match(pii)):
        raise PolicyError(f"{origin}: 'pii' must match [a-z0-9_]+")
    flag = raw.get("flag")
    if flag is not None and flag != SUSPECT_INJECTION:
        raise PolicyError(f"{origin}: 'flag' may only be {SUSPECT_INJECTION!r}")

    fields = {}
    if "raise_to" in raw:
        if raw["raise_to"] not in Sensitivity.__members__:
            raise PolicyError(f"{origin}: unknown sensitivity {raw['raise_to']!r}")
        fields["sensitivity"] = Sensitivity[raw["raise_to"]]
    topics = _names(raw, "add_topics", origin)
    groups = _names(raw, "restrict_to_groups", origin)
    try:
        check_catalog(topics, groups, catalog)
    except LabelError as e:
        raise PolicyError(f"{origin}: {e}") from e
    if topics:
        fields["topics"] = topics
    if groups:
        fields["allowed_groups"] = groups
    partial = PartialLabel(**fields) if fields else None
    return ClassifierRule(name, pattern, validator, partial, pii, flag is not None)


def _llm_settings(raw, path):
    if raw is None:
        return LLMSettings()
    if not isinstance(raw, dict):
        raise PolicyError(f"{path}: 'llm' must be a mapping")
    unknown = set(raw) - LLM_KEYS
    if unknown:
        raise PolicyError(f"{path}: unknown llm keys {sorted(unknown)}")
    settings = LLMSettings(**raw)
    if not isinstance(settings.enabled, bool):
        raise PolicyError(f"{path}: llm.enabled must be true or false")
    if not isinstance(settings.model, str) or not settings.model:
        raise PolicyError(f"{path}: llm.model must be a non-empty string")
    threshold = settings.threshold
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise PolicyError(f"{path}: llm.threshold must be a number between 0 and 1")
    return settings


def load_classifier(path, catalog):
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise PolicyError(f"{path}: {e}") from e
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("rules"), list):
        raise PolicyError(f"{path}: expected 'version: 1' and a 'rules' list")
    unknown = set(data) - {"version", "rules", "llm"}
    if unknown:
        raise PolicyError(f"{path}: unknown keys {sorted(unknown)}")
    rules = tuple(_rule(raw, f"{path} rule {n}", catalog) for n, raw in enumerate(data["rules"], start=1))
    names = [r.name for r in rules]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise PolicyError(f"{path}: duplicate rule names {duplicates}")
    return Classifier(rules, _llm_settings(data.get("llm"), path))


def combine(partials):
    sensitivity, topics, groups = None, None, None
    for partial in partials:
        if partial.sensitivity is not None:
            sensitivity = partial.sensitivity if sensitivity is None else max(sensitivity, partial.sensitivity)
        if partial.topics is not None:
            topics = partial.topics if topics is None else topics | partial.topics
        if partial.allowed_groups is not None:
            groups = partial.allowed_groups if groups is None else intersect_groups(groups, partial.allowed_groups)
    return PartialLabel(sensitivity, topics, groups)


def classify(text, classifier):
    matched = [rule for rule in classifier.rules if rule.matches(text)]
    partials = [rule.partial for rule in matched if rule.partial is not None]
    return Findings(
        rules=frozenset(rule.name for rule in matched),
        partial=combine(partials) if partials else None,
        pii=frozenset(rule.pii for rule in matched if rule.pii),
        suspect_injection=any(rule.flag for rule in matched),
    )
