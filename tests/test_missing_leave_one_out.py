from missing_contrastive_support_evidence import MissingContrastiveSupportEvidenceExtractor
from missing_support_evidence import MissingSupportEvidenceExtractor
from missing_support_rules import MissingSupportRule


def test_missing_contrastive_gap_matching_excludes_target_time():
    extractor = MissingContrastiveSupportEvidenceExtractor.__new__(MissingContrastiveSupportEvidenceExtractor)
    rule = MissingSupportRule(
        context_rule=(1, 2, 3, "out"),
        target_rule=(1, 4, 3, "out"),
        role="pair",
        gap_lower=0,
        gap_upper=30,
        weight=1.0,
    )

    assert not extractor._matches_gap(10, [10], rule, target=(7, 4, 8, 10))
    assert extractor._matches_gap(10, [9], rule, target=(7, 4, 8, 10))


def test_leave_one_out_removes_target_fact_before_protocol_assertion():
    extractor = MissingSupportEvidenceExtractor.__new__(MissingSupportEvidenceExtractor)
    target = (7, 4, 8, 10)
    rule = MissingSupportRule(
        context_rule=(1, 2, 3, "out"),
        target_rule=(1, 4, 3, "out"),
        role="pair",
        gap_lower=0,
        gap_upper=30,
        weight=1.0,
    )
    extractor._candidate_context_facts = lambda edge, candidate_rule: [target, (7, 2, 8, 9)]

    assert extractor._leave_one_out_context_times(target, rule) == [9]
