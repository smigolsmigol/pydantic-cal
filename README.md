# pydantic-cal

[![PyPI](https://img.shields.io/pypi/v/pydantic-cal)](https://pypi.org/project/pydantic-cal/)
[![CI](https://github.com/smigolsmigol/pydantic-cal/actions/workflows/ci.yml/badge.svg)](https://github.com/smigolsmigol/pydantic-cal/actions/workflows/ci.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/smigolsmigol/pydantic-cal/badge)](https://scorecard.dev/viewer/?uri=github.com/smigolsmigol/pydantic-cal)

Calibration tools for confidence-aware Python evaluation.

`pydantic-cal` measures whether predicted confidence agrees with observed outcomes. It provides
calibration errors, Brier analysis, reliability curves, post-hoc scalers, bootstrap comparisons,
and optional report evaluators for
[`pydantic-evals`](https://ai.pydantic.dev/evals/).

```bash
pip install pydantic-cal
```

```python
import numpy as np

from pydantic_cal import ace, brier, ece, mce

confidence = np.array([0.95, 0.80, 0.70, 0.60, 0.45, 0.30])
correct = np.array([1, 1, 0, 1, 0, 0])

print(f"ECE:   {ece(confidence, correct):.4f}")
print(f"MCE:   {mce(confidence, correct):.4f}")
print(f"ACE:   {ace(confidence, correct):.4f}")
print(f"Brier: {brier(confidence, correct):.4f}")
```

## Why this exists

Accuracy and confidence answer different questions. A system can predict the correct label often
while assigning confidence values that do not match its observed success rate. That difference
matters when confidence controls review, fallback, routing, or user-facing uncertainty.

This package measures calibration. It does not claim that calibration alone improves task accuracy,
that a fitted scaler transfers across distributions, or that one summary statistic is sufficient
for a deployment decision.

## Modules

| Module | Public surface |
|---|---|
| `pydantic_cal.metrics` | ECE, MCE, ACE, smECE, Brier score, and reliability curves |
| `pydantic_cal.decomposition` | Brier reliability, resolution, and uncertainty terms |
| `pydantic_cal.scalers` | Temperature, Platt, and isotonic scalers |
| `pydantic_cal.bootstrap` | Bootstrap intervals and paired before/after comparisons |
| `pydantic_cal.evaluators` | Optional `pydantic-evals` report evaluators |

The internal `pydantic_cal._geometry` module contains conventional probability-simplex utilities.
It is not part of the stable public API.

## Pydantic Evals integration

Install the optional adapter:

```bash
pip install "pydantic-cal[pydantic-evals]"
```

```python
from pydantic_cal.evaluators import Brier, ECE, ReliabilityDiagram
from pydantic_evals import Case, Dataset

dataset = Dataset(
    cases=[
        Case(
            name="example",
            inputs={"prompt": "..."},
            expected_output="yes",
            metadata={"confidence": 0.82},
        )
    ]
)

report = await dataset.evaluate(
    task_fn,
    report_evaluators=[ECE(), Brier(), ReliabilityDiagram()],
)
```

By default, the adapter reads confidence from `case.metrics["confidence"]`, then from
`case.metadata["confidence"]`. It reads correctness from the `correct` assertion when present,
then falls back to strict equality between expected and observed output. These fields and the
correctness function are configurable.

## Fitting and comparison

Fit scalers on a calibration split and evaluate them on held-out observations:

```python
from pydantic_cal import TemperatureScaler, ece

scaler = TemperatureScaler().fit(calibration_confidence, calibration_labels)
held_out_scaled = scaler.transform(held_out_confidence)
held_out_ece = ece(held_out_scaled, held_out_labels)
```

Do not fit and report on the same observations. Calibration estimates can be unstable on small
samples, and adaptive bins or optimizer behavior still require project-specific checks.

## Research gate

`pydantic_cal.crazy` is a locked placeholder for an unvalidated research method. Importing it raises
`ImportError` unless its explicit development override is set. It is not part of the published,
supported calibration surface and no performance claim from that lane applies to this package.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src tests examples
python -m mypy src
```

The repository currently supports Python 3.10 and newer. The package is MIT licensed.

## Related work

- [`tracewright`](https://github.com/smigolsmigol/tracewright) converts supported trace exports into
  replayable `pydantic-evals` datasets.
- [`f3dx`](https://github.com/smigolsmigol/f3dx) provides optional Rust-backed execution primitives
  beneath existing Python AI SDKs.

## References

- Murphy, A. H. (1973). *A New Vector Partition of the Probability Score*.
- Naeini, M. P., Cooper, G. F., and Hauskrecht, M. (2015). *Obtaining Well Calibrated Probabilities
  Using Bayesian Binning*.
- Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). *On Calibration of Modern Neural
  Networks*.
- Nixon, J., et al. (2019). *Measuring Calibration in Deep Learning*.
