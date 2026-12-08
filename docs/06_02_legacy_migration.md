# 06.2 — Legacy Results Migration

## Objective

This stage provides a compatibility audit and optional reuse mechanism for machine learning
experiments generated before the introduction of the persistent execution registry.

## Compatibility Verification

Historical results are evaluated against the current experimental configuration using:

- Experiment and model identifiers.
- Model hyperparameters.
- Random seeds and worker configuration.
- Feature schema.
- Partition sizes.
- Test sample identifiers.
- Classification labels.
- Recalculated predictive metrics.
- Available historical artifacts.

Subsampled historical training runs are excluded from automatic reuse because the exact training
subset cannot be retrospectively verified.

## Historical Provenance

Historical results do not contain complete input fingerprints.

Consequently, compatibility verification does not establish that the original training feature
matrices were identical to the current matrices.

Historical experiments are explicitly classified as legacy-compatible or legacy-unverified.

## Optional Reuse

Compatible historical results can be reused by explicitly enabling the `--trust-legacy` execution
option.

Reused experiments receive a separate `legacy_reused` registry status.

They are not represented as newly trained or fully verified experiments.

## Reporting

Separate comparative reports are generated for historical results, fingerprinted results and the
complete result inventory.

Historical experiments without resource monitoring are not assigned synthetic resource measurements.

## Limitations

Historical training inputs and software environments cannot be reconstructed with certainty.

Legacy compatibility does not constitute complete experimental reproducibility.

The strict execution mode remains the preferred protocol for the final scientific benchmark.
