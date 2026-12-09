"""Label sources: policy/labels.yaml rules, Markdown front-matter, sidecar JSON.

Rule `match` patterns are matched case-insensitively against the file path
relative to the ingest folder, with POSIX separators. `**/` matches zero or
more directories, `**` matches anything, `*` and `?` stay within one path
segment.
"""
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from kb.classify import load_classifier
from kb.labels import (
    Catalog,
    LABEL_KEYS,
    LabelError,
    PartialLabel,
    PolicyError,
    check_catalog,
    load_catalog,
    label_version,
    merge_strictest,
)

FRONT_MATTER = re.compile(r"\A\ufeff?---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
SIDECAR_SUFFIX = ".rbic.json"


@dataclass(frozen=True)
class Rule:
    pattern: re.Pattern
    folder: str | None
    label: PartialLabel


@dataclass(frozen=True)
class Policy:
    catalog: Catalog
    rules: tuple
    group_map: dict
    version: str
    classifier: object


def glob_to_regex(pattern):
    parts = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            parts.append(".*")
            i += 2
        elif pattern[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(parts), re.IGNORECASE)


def _path_key(path):
    return os.path.normcase(str(Path(path).resolve()))


def _translate_groups(data, group_map):
    groups = data.get("allowed_groups")
    if not isinstance(groups, list):
        return data
    return {**data, "allowed_groups": [group_map.get(g, g) if isinstance(g, str) else g for g in groups]}


def load_group_map(path):
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise PolicyError(f"{path}: {e}") from e
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("map"), list):
        raise PolicyError(f"{path}: expected {{\"version\": 1, \"map\": [...]}}")
    group_map = {}
    for entry in data["map"]:
        if not (isinstance(entry, dict) and isinstance(entry.get("group"), str) and isinstance(entry.get("role"), str)):
            raise PolicyError(f"{path}: each map entry needs string 'group' and 'role'")
        group_map[entry["group"]] = entry["role"]
    return group_map


def load_rules(path, catalog, group_map, project_root):
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise PolicyError(f"{path}: {e}") from e
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("rules"), list):
        raise PolicyError(f"{path}: expected 'version: 1' and a 'rules' list")
    rules = []
    for n, raw in enumerate(data["rules"], start=1):
        origin = f"{path} rule {n}"
        if not isinstance(raw, dict) or not isinstance(raw.get("match"), str):
            raise PolicyError(f"{origin}: needs a string 'match'")
        unknown = set(raw) - {"match", "folder", *LABEL_KEYS}
        if unknown:
            raise PolicyError(f"{origin}: unknown keys {sorted(unknown)}")
        folder = raw.get("folder")
        if folder is not None:
            if not isinstance(folder, str):
                raise PolicyError(f"{origin}: 'folder' must be a string")
            folder_path = Path(folder)
            if not folder_path.is_absolute():
                folder_path = project_root / folder_path
            folder = _path_key(folder_path)
        fields = {k: v for k, v in raw.items() if k in LABEL_KEYS}
        try:
            label = PartialLabel.from_mapping(_translate_groups(fields, group_map), origin)
            check_catalog(label.topics or frozenset(), label.allowed_groups or frozenset(), catalog)
        except LabelError as e:
            raise PolicyError(str(e)) from e
        rules.append(Rule(glob_to_regex(raw["match"]), folder, label))
    return tuple(rules)


def load_policy(policy_dir):
    policy_dir = Path(policy_dir).resolve()
    catalog = load_catalog(policy_dir / "catalog.yaml")
    group_map = load_group_map(policy_dir / "group_map.json")
    rules = load_rules(policy_dir / "labels.yaml", catalog, group_map, policy_dir.parent)
    classifier = load_classifier(policy_dir / "classifier.yaml", catalog)
    return Policy(catalog, rules, group_map, label_version(policy_dir), classifier)


def rule_labels(path, ingest_folder, policy):
    try:
        relative = Path(path).resolve().relative_to(Path(ingest_folder).resolve()).as_posix()
    except ValueError as e:
        raise LabelError(f"resolves outside the ingest folder {ingest_folder}") from e
    folder_key = _path_key(ingest_folder)
    return [
        rule.label for rule in policy.rules
        if (rule.folder is None or rule.folder == folder_key) and rule.pattern.fullmatch(relative)
    ]


def front_matter_label(path, group_map):
    path = Path(path)
    if path.suffix.lower() != ".md":
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise LabelError(f"cannot read front-matter: {e}") from e
    match = FRONT_MATTER.match(text)
    if not match:
        return None
    try:
        data = yaml.safe_load(match.group(1))
    except yaml.YAMLError as e:
        raise LabelError(f"malformed front-matter: {e}") from e
    if data is None:
        return None
    if not isinstance(data, dict):
        raise LabelError("malformed front-matter: expected a mapping")
    if "rbic" not in data:
        return None
    label = data["rbic"]
    if isinstance(label, dict):
        label = _translate_groups(label, group_map)
    return PartialLabel.from_mapping(label, "front-matter rbic")


def sidecar_label(path, group_map):
    sidecar = Path(path).with_name(Path(path).name + SIDECAR_SUFFIX)
    if not sidecar.exists():
        return None
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise LabelError(f"malformed sidecar {sidecar.name}: {e}") from e
    if not isinstance(data, dict):
        raise LabelError(f"malformed sidecar {sidecar.name}: expected an object")
    return PartialLabel.from_mapping(_translate_groups(data, group_map), f"sidecar {sidecar.name}")


def label_for(path, ingest_folder, policy):
    partials = rule_labels(path, ingest_folder, policy)
    for source in (front_matter_label, sidecar_label):
        partial = source(path, policy.group_map)
        if partial is not None:
            partials.append(partial)
    if not partials:
        raise LabelError("no label: no rule, front-matter or sidecar applies")
    return merge_strictest(partials, policy.catalog)
