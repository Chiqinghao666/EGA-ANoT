from scripts.evaluate_ca_rgs import calibrate_missing_temporal_oof, temporal_oof_splits


FEATURES = (
    "support_feature",
    "missing_support_feature",
    "missing_broad_support_feature",
)


def _rows(offset=0):
    rows = []
    for time in range(1, 9):
        for index in range(8):
            label = 1 if index < 3 else 0
            signal = 0.85 if label else 0.15
            rows.append(
                {
                    "t": time + offset,
                    "label": label,
                    "anot_score": signal,
                    "support_feature": signal,
                    "missing_support_feature": signal,
                    "missing_broad_support_feature": signal,
                }
            )
    return rows


def test_temporal_oof_splits_hold_out_later_timestamps():
    rows = _rows()
    splits = temporal_oof_splits(rows, folds=4)

    assert len(splits) == 3
    for train_index, holdout_index, _ in splits:
        assert max(rows[index]["t"] for index in train_index) < min(rows[index]["t"] for index in holdout_index)


def test_missing_temporal_oof_returns_frozen_calibration():
    result = calibrate_missing_temporal_oof(
        _rows(),
        _rows(offset=10),
        FEATURES,
        c_values=(0.1,),
        folds=4,
        min_recall=0.5,
        show_progress=False,
    )

    assert result["weights"]["calibrator"] == "missing_temporal_oof"
    assert result["weights"]["candidate_count"] > 0
    assert result["weights"]["folds"] == 3
    assert 0.0 <= result["threshold"] <= 1.0
    assert result["test_summary"]["f05"] > 0.9
