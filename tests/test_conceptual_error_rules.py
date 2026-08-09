from conceptual_error_rules import ConceptualErrorRule, conceptual_rule_id, load_conceptual_rules, write_conceptual_rules_json


def test_conceptual_rule_roundtrip(tmp_path):
    rule = ConceptualErrorRule(
        bad_rule=(1, 2, 3, "out"),
        normal_counterparts=((1, 4, 3, "out"),),
        conflict_axis="relation_corruption",
        feature_type="type_relation_incompatibility",
        counterpart_support=5,
        bad_rule_normal_support=1,
        counterpart_margin=0.2,
        weight=0.7,
        meta={"auc": 0.6},
    )
    path = tmp_path / "rules.json"
    write_conceptual_rules_json(path, [rule])

    loaded = load_conceptual_rules(path)

    assert loaded == [rule]
    assert conceptual_rule_id(rule).startswith("conceptual|relation_corruption")
