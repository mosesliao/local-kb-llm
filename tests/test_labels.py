import pytest

from kb.labels import (
    Catalog,
    Label,
    LabelError,
    PartialLabel,
    PolicyError,
    Sensitivity,
    from_chroma_metadata,
    label_version,
    load_catalog,
    merge_strictest,
    to_chroma_metadata,
)

CATALOG = Catalog(
    topics=frozenset({"general", "hr", "pay", "finance", "legal"}),
    groups=frozenset({"all", "hr_manager", "hr_staff", "finance_analyst", "warehouse_worker"}),
)


def partial(**fields):
    for key in ("topics", "allowed_groups"):
        if key in fields:
            fields[key] = frozenset(fields[key])
    if "sensitivity" in fields:
        fields["sensitivity"] = Sensitivity[fields["sensitivity"]]
    return PartialLabel(**fields)


def test_merge_takes_highest_sensitivity():
    label = merge_strictest([
        partial(sensitivity="internal", allowed_groups=["all"]),
        partial(sensitivity="confidential"),
        partial(sensitivity="public"),
    ], CATALOG)
    assert label.sensitivity is Sensitivity.confidential


def test_merge_intersects_groups_with_all_as_everyone():
    label = merge_strictest([
        partial(sensitivity="public", allowed_groups=["all"]),
        partial(allowed_groups=["hr_manager", "hr_staff"]),
        partial(allowed_groups=["hr_manager", "finance_analyst"]),
    ], CATALOG)
    assert label.allowed_groups == {"hr_manager"}


def test_merge_unions_topics():
    label = merge_strictest([
        partial(sensitivity="public", topics=["general"], allowed_groups=["all"]),
        partial(topics=["hr", "pay"]),
    ], CATALOG)
    assert label.topics == {"general", "hr", "pay"}


def test_merge_owner_conflict_is_an_error():
    with pytest.raises(LabelError, match="owner_unit"):
        merge_strictest([
            partial(sensitivity="public", allowed_groups=["all"], owner_unit="hr"),
            partial(owner_unit="finance"),
        ], CATALOG)


def test_merge_same_owner_is_fine():
    label = merge_strictest([
        partial(sensitivity="public", allowed_groups=["all"], owner_unit="hr", region="sg"),
        partial(owner_unit="hr"),
    ], CATALOG)
    assert (label.owner_unit, label.region) == ("hr", "sg")


def test_merge_empty_group_intersection_is_an_error():
    with pytest.raises(LabelError, match="empty"):
        merge_strictest([
            partial(sensitivity="public", allowed_groups=["hr_manager"]),
            partial(allowed_groups=["finance_analyst"]),
        ], CATALOG)


@pytest.mark.parametrize("fields", [
    {"allowed_groups": ["all"]},
    {"sensitivity": "public"},
])
def test_merge_requires_sensitivity_and_groups(fields):
    with pytest.raises(LabelError):
        merge_strictest([partial(**fields)], CATALOG)


@pytest.mark.parametrize("fields", [
    {"topics": ["gossip"]},
    {"allowed_groups": ["ceo"]},
])
def test_merge_rejects_values_outside_catalog(fields):
    with pytest.raises(LabelError, match="unknown"):
        merge_strictest([partial(sensitivity="public", allowed_groups=["all"]), partial(**fields)], CATALOG)


def test_partial_from_mapping_rejects_unknown_sensitivity_and_keys():
    with pytest.raises(LabelError):
        PartialLabel.from_mapping({"sensitivity": "secret"}, "test")
    with pytest.raises(LabelError):
        PartialLabel.from_mapping({"allowed_group": ["all"]}, "test")


def metadata_for(label):
    return to_chroma_metadata(
        label, CATALOG, chunk_id="abc:0:0", doc_id="abc", source="x.md",
        doc_sha256="f" * 64, label_version="123456789abc", valid_from="2026-12-09",
        section=2, section_title="Payroll", label_reasons=("source", "rule:salary"), doc_label_hash="d" * 64,
        llm_model="llama3",
        pii=frozenset({"phone", "email"}), suspect_injection=True,
    )


def test_metadata_round_trip():
    label = Label(Sensitivity.restricted, frozenset({"hr", "pay"}), frozenset({"hr_manager"}), "hr", "sg")
    metadata = metadata_for(label)
    assert from_chroma_metadata(metadata, CATALOG) == label
    assert metadata["sensitivity"] == "restricted"
    assert metadata["sensitivity_rank"] == 3
    assert metadata["topics"] == "hr,pay"
    assert metadata["topic__hr"] is True and metadata["topic__legal"] is False
    assert metadata["grp__hr_manager"] is True and metadata["grp__all"] is False
    assert metadata["pii"] == "email,phone" and metadata["suspect_injection"] is True
    assert metadata["section"] == 2 and metadata["section_title"] == "Payroll"
    assert metadata["label_reasons"] == "source,rule:salary" and metadata["doc_label_hash"] == "d" * 64
    assert metadata["llm_model"] == "llama3"
    assert all(isinstance(v, (str, int, bool)) for v in metadata.values())


def test_metadata_round_trip_with_unset_owner_and_region():
    label = Label(Sensitivity.public, frozenset(), frozenset({"all"}))
    metadata = metadata_for(label)
    assert metadata["owner_unit"] == "" and metadata["region"] == ""
    assert from_chroma_metadata(metadata, CATALOG) == label


def test_missing_flag_fails_closed():
    metadata = metadata_for(Label(Sensitivity.public, frozenset(), frozenset({"all"})))
    del metadata["grp__hr_staff"]
    with pytest.raises(LabelError, match="grp__hr_staff"):
        from_chroma_metadata(metadata, CATALOG)


def test_catalog_always_has_all_and_rejects_bad_names(tmp_path):
    path = tmp_path / "catalog.yaml"
    path.write_text("topics: [general]\ngroups: [hr_manager]\n", encoding="utf-8")
    assert load_catalog(path).groups == {"all", "hr_manager"}
    path.write_text("topics: [General]\ngroups: []\n", encoding="utf-8")
    with pytest.raises(PolicyError):
        load_catalog(path)


def test_label_version_tracks_policy_files(policy_dir):
    before = label_version(policy_dir)
    assert len(before) == 12
    (policy_dir / "group_map.json").unlink()
    after_group_map = label_version(policy_dir)
    assert after_group_map != before
    with open(policy_dir / "classifier.yaml", "a", encoding="utf-8") as f:
        f.write("# tuned\n")
    assert label_version(policy_dir) != after_group_map
