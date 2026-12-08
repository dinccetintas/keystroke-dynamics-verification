"""Decision 010's grid choice: highest seed-mean, near ties go to the cheaper configuration."""

import pytest

from keystroke.eval.tuning import Config, choose

CHEAP_TO_DEAR = [Config(500, 1e-3), Config(500, 3e-4), Config(2000, 1e-3), Config(2000, 3e-4)]


def _scores(means: dict[Config, float], spread: float) -> dict[Config, list[float]]:
    return {c: [m - spread, m, m + spread] for c, m in means.items()}


def test_clear_winner_is_chosen():
    means = dict(zip(CHEAP_TO_DEAR, [0.80, 0.81, 0.90, 0.82], strict=True))
    assert choose(_scores(means, 0.005)) == Config(2000, 1e-3)


def test_a_cheaper_configuration_within_one_seed_sd_of_the_best_wins():
    means = dict(zip(CHEAP_TO_DEAR, [0.895, 0.80, 0.90, 0.82], strict=True))
    # best is 2000/1e-3 with seed sd 0.01; 500/1e-3 trails by 0.005 < 0.01
    assert choose(_scores(means, 0.01)) == Config(500, 1e-3)


def test_cheapness_orders_steps_first_then_the_higher_learning_rate():
    means = dict(zip(CHEAP_TO_DEAR, [0.70, 0.899, 0.90, 0.899], strict=True))
    assert choose(_scores(means, 0.01)) == Config(500, 3e-4)


def test_every_configuration_needs_the_same_number_of_seeds():
    scores = _scores(dict(zip(CHEAP_TO_DEAR, [0.8] * 4, strict=True)), 0.01)
    scores[CHEAP_TO_DEAR[0]] = scores[CHEAP_TO_DEAR[0]][:2]
    with pytest.raises(ValueError, match="seeds"):
        choose(scores)
