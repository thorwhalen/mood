# Changelog

All notable changes to this project are documented in this file.

The format is inspired by [Keep a Changelog](https://keepachangelog.com/);
each section corresponds to a git version tag (which is also the release
published to PyPI). Entries are commit subjects and PR titles, verbatim.

## Unreleased

### Changed

- **Mood scores change** for classifiers of more than two classes, such as `ordinal_svm`: the score is the expected rank, scaled to [0, 1]. It was the probability of the second class.
- **Mood scores change** with `output_transform="minmax"` (`svr`, `ordinal_forest`): the limits are those of the predictions for the training data, learned by `fit`, and scores are cut to [0, 1]. They were the limits of the batch being scored, so an item scored alone always got 0.5 (0 when the predictions are integers, as those of `ordinal_forest`).
- **Models saved by an earlier version**: classifiers of more than two classes that give probabilities have the new scores at once. The others keep the limits of the batch until they are fitted again; when all of a batch's predictions are the same integer, they now score 0.5 instead of 0.

### Fixed

- `cross_validate_models` gives `spearman` and `kendall_tau` for numerical and ordinal models, and `get_best_model` leaves out the models that have no value for the metric (binary classifiers have none). `get_best_model(metric="spearman", use_cv=True)`, as in the README, raised a `TypeError`.

## [0.0.16] - 2026-05-15

- test: mark from_arrays doctest as skip (uses undefined X, y placeholders)
- chore(ci): bump action pins to checkout@v6, setup-uv@v7
- chore: Update CI configuration and add pyproject.toml for project management
- Refactor imports and enhance dataset creation

### Changed

- refactor: Update type hints to use new syntax and improve import organization
- refactor: Rename get_app_data_folder to get_app_config_folder

## [0.0.15] - 2025-08-22

- edit setup.cfg

## [0.0.14] - 2025-04-11

- sonifying trumpvs zelenskyy

### Added

- feat: making datasets and modeling them

### Fixed

- fix: remove unnecessary line breaks in dataset examples for improved readability
- fix: clean up whitespace and improve formatting in dataset_makers.py

## [0.0.13] - 2025-03-13

### Fixed

- fix: query as file

## [0.0.12] - 2025-03-12

- Changes
- No code changes made.
- wip: learn sentiments, with standardscale

### Added

- feat: add scikit-learn, numpy, and pandas to dependencies
- feat: minor changes to tools

### Fixed

- fix: update execution counts and improve model performance output in mood_wip notebook

## [0.0.11] - 2025-02-28

- chore: add project description to setup.cfg

## [0.0.10] - 2025-02-27

- add 5 items in financial_news_search_words.json

## [0.0.9] - 2025-02-19

### Added

- feat: some data for users to play with

## [0.0.8] - 2025-02-19

### Added

- feat: script

## [0.0.7] - 2025-02-19

- ci
- 0.0.5:
- scrap: headlines_from_newsdata_io
- historical news?
- 0.0.4:

### Added

- feat: Sentiment140 (1.6M tweets and sentiment)

### Changed

- refactor: remove Sphinx documentation files and related configurations
