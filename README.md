# ERSP: Kalypso research

UMass Amherst ERSP project working with [Kalypso](https://github.com/goodluck-hojae/kalypso), a relational LLM serving system built on vLLM. We're starting by reproducing Kalypso's baseline performance, and will later study shared-prompt tuple blocking for semantic operators.

## Layout

- `kalypso/`: Kalypso vLLM 0.32.0, imported without source changes from upstream commit `31b99e4aeae663959a7e594836e43b95b49052fa`. The original SemEval environment is available at ERSP commit `82ee03332`.
- `experiments/`: setup scripts, benchmark clients, and results. Start with `experiments/README.md`.

## Updating Kalypso from upstream

```bash
git subtree pull --prefix=kalypso https://github.com/goodluck-hojae/kalypso.git main --squash
```

Record the new commit in `experiments/modal/kalypso_app.py` (`KALYPSO_COMMIT`) and rerun the baseline after updating.
