import pytest
from conftest import write_rules, write_sidecar

from kb.label_sources import glob_to_regex, label_for, load_policy
from kb.labels import LabelError, PolicyError, Sensitivity


@pytest.fixture
def folder(tmp_path):
    path = tmp_path / "docs"
    (path / "HR" / "payroll").mkdir(parents=True)
    return path


def write(path, text="hello"):
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("pattern, path, expected", [
    ("**", "a/b/c.pdf", True),
    ("hr/**", "HR/payroll/x.PDF", True),
    ("hr/**", "finance/x.pdf", False),
    ("**/*.md", "notes.md", True),
    ("**/*.md", "a/b/notes.md", True),
    ("*.md", "a/notes.md", False),
    ("hr/*.pdf", "hr/payroll/x.pdf", False),
])
def test_glob_patterns(pattern, path, expected):
    assert bool(glob_to_regex(pattern).fullmatch(path)) is expected


def test_rule_matching_is_case_insensitive_and_all_rules_apply(policy_dir, folder):
    write_rules(policy_dir, [
        {"match": "**", "sensitivity": "internal", "topics": ["general"], "allowed_groups": ["all"]},
        {"match": "hr/**", "sensitivity": "confidential", "topics": ["hr"], "allowed_groups": ["hr_manager", "hr_staff"]},
    ])
    policy = load_policy(policy_dir)
    label = label_for(write(folder / "HR" / "payroll" / "May.TXT"), folder, policy)
    assert label.sensitivity is Sensitivity.confidential
    assert label.topics == {"general", "hr"}
    assert label.allowed_groups == {"hr_manager", "hr_staff"}
    assert label_for(write(folder / "other.txt"), folder, policy).sensitivity is Sensitivity.internal


def test_folder_scoping_relative_to_project_root(policy_dir, tmp_path):
    scoped = tmp_path / "project" / "data"
    scoped.mkdir()
    other = tmp_path / "elsewhere"
    other.mkdir()
    write_rules(policy_dir, [
        {"folder": "data", "match": "**", "sensitivity": "public", "allowed_groups": ["all"]},
    ])
    policy = load_policy(policy_dir)
    assert label_for(write(scoped / "a.txt"), scoped, policy).sensitivity is Sensitivity.public
    with pytest.raises(LabelError, match="no label"):
        label_for(write(other / "a.txt"), other, policy)


def test_front_matter_only_under_rbic_key(policy_dir, folder):
    policy = load_policy(policy_dir)
    labelled = write(folder / "a.md", "---\ntitle: x\nrbic:\n  sensitivity: internal\n  allowed_groups: [all]\n---\nbody\n")
    assert label_for(labelled, folder, policy).sensitivity is Sensitivity.internal
    top_level = write(folder / "b.md", "---\nsensitivity: internal\nallowed_groups: [all]\n---\nbody\n")
    with pytest.raises(LabelError, match="no label"):
        label_for(top_level, folder, policy)
    not_markdown = write(folder / "c.txt", "---\nrbic:\n  sensitivity: internal\n  allowed_groups: [all]\n---\n")
    with pytest.raises(LabelError, match="no label"):
        label_for(not_markdown, folder, policy)


def test_malformed_front_matter_is_a_label_error(policy_dir, folder):
    policy = load_policy(policy_dir)
    path = write(folder / "a.md", "---\nrbic: [unclosed\n---\nbody\n")
    with pytest.raises(LabelError, match="front-matter"):
        label_for(path, folder, policy)


def test_sidecar(policy_dir, folder):
    policy = load_policy(policy_dir)
    path = write(folder / "report.txt")
    write_sidecar(path, {"sensitivity": "restricted", "topics": ["finance"], "allowed_groups": ["finance_analyst"]})
    label = label_for(path, folder, policy)
    assert label.sensitivity is Sensitivity.restricted
    assert label.allowed_groups == {"finance_analyst"}


def test_malformed_sidecar_is_a_label_error(policy_dir, folder):
    policy = load_policy(policy_dir)
    path = write(folder / "report.txt")
    (folder / "report.txt.rbic.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(LabelError, match="sidecar"):
        label_for(path, folder, policy)


def test_strictest_across_all_three_sources(policy_dir, folder):
    write_rules(policy_dir, [
        {"match": "**", "sensitivity": "public", "topics": ["general"], "allowed_groups": ["all"]},
    ])
    policy = load_policy(policy_dir)
    path = write(folder / "a.md", "---\nrbic:\n  sensitivity: confidential\n  topics: [hr]\n"
                                  "  allowed_groups: [hr_manager, hr_staff]\n---\nbody\n")
    write_sidecar(path, {"sensitivity": "internal", "topics": ["pay"], "allowed_groups": ["hr_manager", "finance_analyst"]})
    label = label_for(path, folder, policy)
    assert label.sensitivity is Sensitivity.confidential
    assert label.topics == {"general", "hr", "pay"}
    assert label.allowed_groups == {"hr_manager"}


def test_group_map_translation(policy_dir, folder):
    write_rules(policy_dir, [{"match": "**", "sensitivity": "internal", "allowed_groups": ["HR Staff", "Finance"]}])
    policy = load_policy(policy_dir)
    path = write(folder / "a.txt")
    write_sidecar(path, {"allowed_groups": ["HR Managers", "HR Staff"]})
    assert label_for(path, folder, policy).allowed_groups == {"hr_staff"}


def test_unknown_group_in_sidecar_is_a_label_error(policy_dir, folder):
    policy = load_policy(policy_dir)
    path = write(folder / "a.txt")
    write_sidecar(path, {"sensitivity": "public", "allowed_groups": ["Marketing"]})
    with pytest.raises(LabelError, match="unknown groups"):
        label_for(path, folder, policy)


@pytest.mark.parametrize("name, content", [
    ("labels.yaml", "version: 1\nrules: [\n"),
    ("labels.yaml", "version: 2\nrules: []\n"),
    ("labels.yaml", "version: 1\nrules:\n  - match: '**'\n    sensitivity: top_secret\n"),
    ("labels.yaml", "version: 1\nrules:\n  - match: '**'\n    topics: [gossip]\n"),
    ("labels.yaml", "version: 1\nrules:\n  - match: '**'\n    colour: red\n"),
    ("catalog.yaml", "topics: general\ngroups: [all]\n"),
    ("group_map.json", "{\"version\": 1, \"map\": [{\"group\": \"HR\"}]}"),
])
def test_malformed_policy_files_raise_policy_error(policy_dir, name, content):
    (policy_dir / name).write_text(content, encoding="utf-8")
    with pytest.raises(PolicyError):
        load_policy(policy_dir)
