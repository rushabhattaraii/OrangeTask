# Changelog

## 0.5.0
- Serving n raised from 4 to 16 for policy v5 (`configs/reranker.toml`).
- New candidates table `candidates_v5.tab` with QA audit scores as a meta column.
- Orange workflow: Best-of-n widget prints the curve for n = 1, 4, 16.

## 0.4.0
- Diagnostic columns `sentences` and `repetition` added to the feature tables.
- `Reranker` serving class with the same tie rule as offline selection.

## 0.3.0
- Batch pipeline and CLI (`python -m replyrank`), pair-level hold-out split.

## 0.2.0
- Orange workflow `reranker.ows` with Feature builder, Logistic Regression and Test and Score.

## 0.1.0
- Feature extraction and Bradley-Terry reward model.
