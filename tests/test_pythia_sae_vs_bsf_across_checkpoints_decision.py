"""Pre-registration 06 decision rules: validity, formation lag, UNRELIABLE, compactness shares, labels."""

from src.analysis import pythia_sae_vs_bsf_across_checkpoints_decision as rules

STEPS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]


def points(circle: list[bool], fvu: list[float] | None = None, under_trained: list | None = None) -> list[dict]:
    fvu = fvu or [0.05] * len(circle)
    under_trained = under_trained or [False] * len(circle)
    built = [{"step": s, "circle_present_restricted_statistical": c, "heldout_fvu": f, "under_trained": u}
             for s, c, f, u in zip(STEPS, circle, fvu, under_trained)]
    for point in built:
        point["valid"] = rules.fit_is_valid(point)
    return built


def test_labels():
    assert rules.trajectory_label(143000, "vanilla_bsf", 16) == "step143000__vanilla_bsf__l16__seed0"
    assert rules.trajectory_label(512, "batchtopk_sae", 16) == "chain__step000512__batchtopk_sae"


def test_fit_validity_needs_low_fvu_and_no_under_training_flag():
    assert rules.fit_is_valid({"heldout_fvu": 0.20, "under_trained": False})
    assert rules.fit_is_valid({"heldout_fvu": 0.10, "under_trained": None})
    assert not rules.fit_is_valid({"heldout_fvu": 0.2001, "under_trained": False})
    assert not rules.fit_is_valid({"heldout_fvu": 0.10, "under_trained": True})


def test_same_later_earlier_and_never():
    circle_from = lambda index: [i >= index for i in range(len(STEPS))]  # noqa: E731
    same = rules.decide_formation_lag(STEPS, points(circle_from(3)), raw_formation_step=4, run_length=5)
    assert (same["outcome"], same["lag"], same["tracks_formation"], same["F_feat"]) == ("SAME", 0, True, 4)
    later = rules.decide_formation_lag(STEPS, points(circle_from(5)), raw_formation_step=4, run_length=5)
    assert (later["outcome"], later["lag"], later["tracks_formation"]) == ("LATER", 2, False)
    earlier = rules.decide_formation_lag(STEPS, points(circle_from(2)), raw_formation_step=4, run_length=5)
    assert (earlier["outcome"], earlier["lag"], earlier["tracks_formation"]) == ("EARLIER", -1, True)
    never = rules.decide_formation_lag(STEPS, points([False] * 10), raw_formation_step=4, run_length=5)
    assert (never["outcome"], never["F_feat"], never["lag"]) == ("NEVER", None, None)
    undefined = rules.decide_formation_lag(STEPS, points(circle_from(3)), raw_formation_step=None, run_length=5)
    assert undefined["outcome"] == "RAW_UNDEFINED"


def test_an_invalid_checkpoint_does_not_count_towards_formation():
    fvu = [0.05, 0.05, 0.05, 0.30, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]  # the checkpoint at step 4 is invalid
    result = rules.decide_formation_lag(STEPS, points([True] * 10, fvu), raw_formation_step=0, run_length=5)
    assert result["F_feat"] == 8 and result["F_feat_ignoring_validity"] == 0
    assert result["outcome"] == "LATER" and result["lag"] == 4 and result["lag_ignoring_validity"] == 0


def test_unreliable_when_more_than_a_fifth_of_the_checkpoints_from_raw_formation_are_invalid():
    flags = [False] * 5 + [True, True, False, False, False]  # 2 of the 5 checkpoints from step 16 on are flagged
    result = rules.decide_formation_lag(STEPS, points([True] * 10, under_trained=flags), raw_formation_step=16, run_length=3)
    assert result["outcome"] == "UNRELIABLE" and result["invalid_share_from_F_raw"] == 0.4
    result = rules.decide_formation_lag(STEPS, points([True] * 10, under_trained=flags), raw_formation_step=0, run_length=3)
    assert result["outcome"] == "SAME"  # 2 of 10 is not more than 20%


def test_compactness_shares_count_only_raw_circle_checkpoints():
    sae = [{"step": s, "U90_statistical": u, "D90_statistical": u} for s, u in zip(STEPS[:4], (10, 65, 12, 3))]
    bsf = [{"step": s, "U90_statistical": u, "D90_statistical": 3 * u} for s, u in zip(STEPS[:4], (4, 65, 12, 9))]
    raw = {0: True, 1: True, 2: True, 4: False}
    result = rules.compactness_shares(sae, bsf, raw)
    assert result["num_raw_circle_checkpoints"] == 3
    assert result["counts"]["units"] == {"BSF_FEWER": 1, "SAE_FEWER": 0, "TIE": 2}
    assert result["counts"]["dimensions"] == {"BSF_LEANER": 0, "SAE_LEANER": 3, "TIE": 0}
    assert result["num_checkpoints_where_neither_reached_90_percent"] == 1
