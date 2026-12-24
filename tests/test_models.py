"""Tests for src/models.py: the models, their grids, and saving and loading the final model."""
import pytest

from features import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS
from models import PARAM_GRIDS, get_models, load_model, save_model


def test_every_model_has_a_parameter_grid():
    assert set(get_models()) == set(PARAM_GRIDS)


def test_bundle_holds_what_predict_needs(small_bundle):
    assert small_bundle["threshold"] == 0.5
    assert small_bundle["trained_rows"] == 1000
    assert set(small_bundle["known_categories"]) == set(CATEGORICAL_COLUMNS)
    assert small_bundle["known_categories"]["housing"] == ["other", "own", "rent"]
    assert set(small_bundle["numeric_ranges"]) == set(NUMERIC_COLUMNS)
    assert small_bundle["numeric_ranges"]["amount"] == (250, 18424)


def test_save_then_load_gives_the_same_bundle(small_bundle, tmp_path):
    path = tmp_path / "new_folder" / "model.joblib"  # The folder does not exist yet: save_model must create it
    save_model(small_bundle, path)
    loaded = load_model(path)

    assert loaded["threshold"] == small_bundle["threshold"]
    assert loaded["known_categories"] == small_bundle["known_categories"]
    assert list(loaded["model"].classes_) == ["no", "yes"]


def test_load_model_without_a_saved_file_says_to_run_train(tmp_path):
    with pytest.raises(SystemExit, match="python src/train.py"):
        load_model(tmp_path / "missing.joblib")
