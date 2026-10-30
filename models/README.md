# Local model artifacts

This directory preserves the original ARIMA models, LSTM weights, scalers and related objects. Artifacts are excluded from Git. Training versions, input checksums and complete model lineage are not yet verified; do not infer validation from filenames.

Only deserialize pickle/joblib files you trust. Reproduce training and record dataset hash, configuration, split dates, package versions and metrics before distributing an artifact. See `docs/file_migration.csv` for original hashes and locations.
