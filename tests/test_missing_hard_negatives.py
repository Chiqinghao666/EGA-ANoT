from missing_contrastive_support_mining import MissingContrastiveSupportConfig


def test_missing_contrastive_config_keeps_hard_negative_parameters():
    config = MissingContrastiveSupportConfig(seed=7, missing_ratio=0.3, max_context_gap=200)

    assert config.seed == 7
    assert config.missing_ratio == 0.3
    assert config.max_context_gap == 200
