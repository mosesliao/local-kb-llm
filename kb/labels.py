import hashlib
import json
import re
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import yaml

ALL_GROUP = "all"
NAME_PATTERN = re.compile(r"[a-z0-9_]+\Z")
LABEL_KEYS = ("sensitivity", "topics", "allowed_groups", "owner_unit", "region")
LABELLING_VERSION = "2"
POLICY_FILES = ("labels.yaml", "catalog.yaml", "group_map.json", "classifier.yaml")


class LabelError(Exception):
    pass


class PolicyError(Exception):
    pass


class Sensitivity(IntEnum):
    public = 0
    internal = 1
    confidential = 2
    restricted = 3


@dataclass(frozen=True)
class Catalog:
    topics: frozenset
    groups: frozenset


def load_catalog(path):
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise PolicyError(f"{path}: {e}") from e
    if not isinstance(data, dict):
        raise PolicyError(f"{path}: expected a mapping with 'topics' and 'groups'")
    names = {}
    for key in ("topics", "groups"):
        values = data.get(key)
        if not isinstance(values, list):
            raise PolicyError(f"{path}: '{key}' must be a list")
        for value in values:
            if not isinstance(value, str) or not NAME_PATTERN.match(value):
                raise PolicyError(f"{path}: invalid {key} name {value!r}; use [a-z0-9_]+")
        names[key] = frozenset(values)
    return Catalog(topics=names["topics"], groups=names["groups"] | {ALL_GROUP})


@dataclass(frozen=True)
class Label:
    sensitivity: Sensitivity
    topics: frozenset
    allowed_groups: frozenset
    owner_unit: str | None = None
    region: str | None = None

    def __post_init__(self):
        if not self.allowed_groups:
            raise LabelError("allowed_groups must not be empty")

    def as_partial(self):
        return PartialLabel(self.sensitivity, self.topics, self.allowed_groups, self.owner_unit, self.region)


@dataclass(frozen=True)
class PartialLabel:
    sensitivity: Sensitivity | None = None
    topics: frozenset | None = None
    allowed_groups: frozenset | None = None
    owner_unit: str | None = None
    region: str | None = None

    @classmethod
    def from_mapping(cls, data, origin):
        if not isinstance(data, dict):
            raise LabelError(f"{origin}: label must be a mapping")
        unknown = set(data) - set(LABEL_KEYS)
        if unknown:
            raise LabelError(f"{origin}: unknown label keys {sorted(unknown)}")
        fields = {}
        if "sensitivity" in data:
            value = data["sensitivity"]
            if not isinstance(value, str) or value not in Sensitivity.__members__:
                raise LabelError(f"{origin}: unknown sensitivity {value!r}")
            fields["sensitivity"] = Sensitivity[value]
        for key in ("topics", "allowed_groups"):
            if key in data:
                values = data[key]
                if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                    raise LabelError(f"{origin}: '{key}' must be a list of names")
                fields[key] = frozenset(values)
        for key in ("owner_unit", "region"):
            if key in data:
                value = data[key]
                if not isinstance(value, str) or not value:
                    raise LabelError(f"{origin}: '{key}' must be a non-empty string")
                fields[key] = value
        return cls(**fields)


def intersect_groups(current, new):
    if ALL_GROUP in current:
        return new
    if ALL_GROUP in new:
        return current
    return current & new


def _single_value(current, new, name):
    if new is None:
        return current
    if current is not None and current != new:
        raise LabelError(f"conflicting {name}: {current!r} vs {new!r}")
    return new


def merge_strictest(partials, catalog):
    sensitivity = None
    topics = frozenset()
    groups = None
    owner_unit = None
    region = None
    for partial in partials:
        if partial.sensitivity is not None:
            sensitivity = partial.sensitivity if sensitivity is None else max(sensitivity, partial.sensitivity)
        if partial.topics is not None:
            topics |= partial.topics
        if partial.allowed_groups is not None:
            groups = partial.allowed_groups if groups is None else intersect_groups(groups, partial.allowed_groups)
        owner_unit = _single_value(owner_unit, partial.owner_unit, "owner_unit")
        region = _single_value(region, partial.region, "region")

    if sensitivity is None:
        raise LabelError("no sensitivity set")
    if groups is None:
        raise LabelError("no allowed_groups set")
    if not groups:
        raise LabelError("allowed_groups intersection is empty")
    check_catalog(topics, groups, catalog)
    return Label(sensitivity, topics, groups, owner_unit, region)


def check_catalog(topics, groups, catalog):
    unknown_topics = topics - catalog.topics
    if unknown_topics:
        raise LabelError(f"unknown topics {sorted(unknown_topics)}")
    unknown_groups = groups - catalog.groups
    if unknown_groups:
        raise LabelError(f"unknown groups {sorted(unknown_groups)}")


def label_properties(label):
    return {
        "sensitivity": label.sensitivity.name,
        "sensitivity_rank": int(label.sensitivity),
        "topics": sorted(label.topics),
        "allowed_groups": sorted(label.allowed_groups),
        "owner_unit": label.owner_unit or "",
        "region": label.region or "",
    }


def label_key(label):
    canonical = json.dumps(label_properties(label), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def label_version(policy_dir):
    policy_dir = Path(policy_dir)
    digest = hashlib.sha256(LABELLING_VERSION.encode("utf-8"))
    for name in POLICY_FILES:
        path = policy_dir / name
        if name == "group_map.json" and not path.exists():
            continue
        try:
            digest.update(path.read_bytes())
        except OSError as e:
            raise PolicyError(f"{path}: {e}") from e
    return digest.hexdigest()[:12]


def to_chroma_metadata(label, catalog, *, chunk_id, doc_id, source, doc_sha256, label_version, valid_from,
                       section, section_title, label_reasons, doc_label_hash, llm_model, pii, suspect_injection):
    metadata = {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "source": source,
        "doc_sha256": doc_sha256,
        "section": section,
        "section_title": section_title,
        "sensitivity": label.sensitivity.name,
        "sensitivity_rank": int(label.sensitivity),
        "topics": ",".join(sorted(label.topics)),
        "allowed_groups": ",".join(sorted(label.allowed_groups)),
        "owner_unit": label.owner_unit or "",
        "region": label.region or "",
        "pii": ",".join(sorted(pii)),
        "suspect_injection": suspect_injection,
        "label_reasons": ",".join(label_reasons),
        "label_version": label_version,
        "doc_label_hash": doc_label_hash,
        "llm_model": llm_model,
        "valid_from": valid_from,
    }
    for topic in sorted(catalog.topics):
        metadata[f"topic__{topic}"] = topic in label.topics
    for group in sorted(catalog.groups):
        metadata[f"grp__{group}"] = group in label.allowed_groups
    return metadata


def _flags(metadata, prefix, names):
    selected = set()
    for name in names:
        value = metadata.get(f"{prefix}{name}")
        if not isinstance(value, bool):
            raise LabelError(f"missing or non-boolean flag {prefix}{name}")
        if value:
            selected.add(name)
    return frozenset(selected)


def from_chroma_metadata(metadata, catalog):
    name = metadata.get("sensitivity")
    if name not in Sensitivity.__members__:
        raise LabelError(f"unknown sensitivity {name!r}")
    sensitivity = Sensitivity[name]
    if metadata.get("sensitivity_rank") != int(sensitivity):
        raise LabelError("sensitivity_rank does not match sensitivity")
    return Label(
        sensitivity=sensitivity,
        topics=_flags(metadata, "topic__", catalog.topics),
        allowed_groups=_flags(metadata, "grp__", catalog.groups),
        owner_unit=metadata.get("owner_unit") or None,
        region=metadata.get("region") or None,
    )
