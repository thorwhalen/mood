"""What a mood score means does not depend on the batch, nor on how many classes there are."""

import pickle

import numpy as np
import pytest
from scipy.stats import kendalltau
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC, SVR

from mood.mood_modeling import MoodEstimator, MoodModelingManager, OrdinalRandomForest

RNG = np.random.default_rng(0)
X = RNG.normal(size=(120, 4))
RAW = X @ np.array([1.0, -0.5, 0.25, 0.0])
RANKS = np.digitize(RAW, np.quantile(RAW, [0.2, 0.4, 0.6, 0.8]))  # 0 to 4


def _fitted(model, y, **options):
    options = {"output_transform": "minmax", **options}
    return MoodEstimator(model, **options).fit(X, y)


@pytest.mark.parametrize(
    "model, y",
    [
        (SVR(kernel="linear"), RAW),
        (Ridge(), RAW),
        (OrdinalRandomForest(n_estimators=10, random_state=0), RANKS),
    ],
)
def test_a_score_does_not_depend_on_the_batch(model, y):
    mood = _fitted(model, y)
    scores = mood.transform(X)
    assert scores.min() == 0 and scores.max() == 1
    one_by_one = np.concatenate([mood.transform(x[None]) for x in X])
    np.testing.assert_allclose(one_by_one, scores)
    assert len(set(np.round(one_by_one, 6))) > 3


def test_a_score_beyond_what_was_seen_stays_in_the_range():
    mood = _fitted(Ridge(), RAW)
    assert mood.transform(np.vstack([X * 10, X * -10])).min() == 0
    assert mood.transform(np.vstack([X * 10, X * -10])).max() == 1


def test_a_model_that_says_one_value_scores_in_the_middle():
    assert set(_fitted(Ridge(), np.ones(len(X))).transform(X)) == {0.5}


def test_one_prediction_of_a_whole_number_scores_in_the_middle():
    forest = _fitted(OrdinalRandomForest(n_estimators=10, random_state=0), RANKS)
    forest._output_limits = None  # as in a model saved without them
    assert forest.transform(X[:1]).tolist() == [0.5]


def test_labels_of_text_can_be_fitted_without_probabilities():
    labels = np.array(["bad", "good"])[(RAW > 0).astype(int)]
    mood = _fitted(SVC(), labels, data_type="binary")
    assert set(mood.predict(X)) == {"bad", "good"}


def test_a_threshold_keeps_the_probabilities_out():
    y = (RAW > 0).astype(int)
    mood = _fitted(LogisticRegression(), y, data_type="binary", threshold=0.5)
    assert set(mood.transform(X)) == {0, 1}


def test_limits_are_learned_again_at_each_fit():
    mood = _fitted(Ridge(), RAW)
    before = mood.transform(X)
    np.testing.assert_allclose(mood.fit(X, RAW * 100).transform(X), before, atol=1e-6)


def test_a_model_saved_without_limits_still_scores():
    mood = _fitted(Ridge(), RAW)
    del mood._output_limits
    old = pickle.loads(pickle.dumps(mood))
    scores = old.transform(X)
    assert (scores.min(), scores.max()) == (0, 1)
    assert old.transform(X[:1]).tolist() == [0.5]


@pytest.mark.parametrize("labels", [[0, 1, 2, 3, 4], [1, 2, 3, 5, 8]])
def test_an_ordinal_score_is_the_expected_rank(labels):
    y = np.array(labels)[RANKS]
    mood = _fitted(LogisticRegression(max_iter=1000), y, data_type="ordinal")
    p = mood.predict_proba(X)
    scale = (np.array(labels) - labels[0]) / (labels[-1] - labels[0])
    np.testing.assert_allclose(mood.transform(X), p @ scale)
    assert np.corrcoef(mood.transform(X), RAW)[0, 1] > 0.9


def test_classes_without_a_number_are_ranked_in_order():
    y = np.array(list("abcde"))[RANKS]
    mood = _fitted(LogisticRegression(max_iter=1000), y, data_type="ordinal")
    expected = mood.predict_proba(X) @ np.linspace(0, 1, 5)
    np.testing.assert_allclose(mood.transform(X), expected)


def test_a_binary_score_is_the_probability_of_the_second_class():
    mood = _fitted(LogisticRegression(), (RAW > 0).astype(int), data_type="binary")
    np.testing.assert_array_equal(mood.transform(X), mood.predict_proba(X)[:, 1])


MODELS = {
    "classes": {
        "data_type": "ordinal",
        "model_class": LogisticRegression,
        "model_params": {"max_iter": 1000},
    },
    "ridge": {
        "data_type": "numerical",
        "model_class": Ridge,
        "output_transform": "minmax",
    },
    "high_vs_low": {"data_type": "binary", "model_class": LogisticRegression},
}


def _manager(models=MODELS):
    return MoodModelingManager.from_arrays(X, RANKS, models=models, verbose=0)


def test_the_ordinal_model_follows_the_scores():
    results = _manager().train_and_evaluate()
    assert results["classes"]["test_metrics"]["spearman"] > 0.8


@pytest.mark.parametrize("names", [list(MODELS), list(MODELS)[::-1]])
def test_the_best_model_is_chosen_among_those_with_the_metric(names):
    manager = _manager({name: MODELS[name] for name in names})
    manager.cross_validate_models(n_splits=3)
    metrics = {name: r["metrics"] for name, r in manager.cv_results.items()}
    assert metrics["high_vs_low"]["spearman"] is None
    for name in ("classes", "ridge"):
        assert 0.7 < metrics[name]["spearman"] <= 1
        assert 0.6 < metrics[name]["kendall_tau"] <= 1
    best, model = manager.get_best_model(metric="spearman", use_cv=True)
    assert best == max(["classes", "ridge"], key=lambda n: metrics[n]["spearman"])
    assert model.transform(X[:2]).shape == (2,)


def test_the_rank_metrics_of_a_fold_are_those_of_scipy():
    from mood.mood_modeling import _RANK_SCORERS

    model = Ridge().fit(X, RANKS)
    expected = kendalltau(RANKS, model.predict(X))[0]
    assert _RANK_SCORERS["kendall_tau"](model, X, RANKS) == pytest.approx(expected)
    assert _RANK_SCORERS["spearman"](model, X, RANKS) != pytest.approx(expected)


def test_a_missing_metric_is_never_the_best():
    manager = _manager()
    manager.cv_results = {
        "nan": {"metrics": {"spearman": np.nan}, "data_type": "numerical"},
        "none": {"metrics": {"spearman": None}, "data_type": "numerical"},
        "absent": {"metrics": {}, "data_type": "numerical"},
    }
    with pytest.raises(ValueError, match="No models found"):
        manager.get_best_model(metric="spearman", use_cv=True)
    manager.results = {
        k: {"test_metrics": v["metrics"], **v} for k, v in manager.cv_results.items()
    }
    manager.results["ridge"] = {
        "test_metrics": {"spearman": -0.5},
        "data_type": "numerical",
    }
    assert manager.get_best_model(metric="spearman")[0] == "ridge"
