# Contributing

Keep original experiment provenance and distinguish exploratory results from validated benchmarks. Propose changes with a clear target, data source, split dates, forecast horizon and validation evidence.

For a new experiment, document dataset checksum and license, input schema and units, preprocessing, seeds, exact environment, model configuration, temporal validation protocol and baseline comparisons. Fit transforms on training data only. Keep the final test interval out of feature selection and tuning.

Place notebooks in the appropriate numbered group and all Python files in `python_scripts/`. Update the notebook catalogue when adding or moving a notebook. Store large artifacts outside ordinary Git and document retrieval and lineage. Never commit credentials or restricted data.

Before proposing a change:

```bash
python python_scripts/audit_project.py
python -m unittest discover -s python_scripts -p "test_*.py" -v
```

For notebook changes, also restart the kernel and run the relevant workflow with its documented inputs. Report which notebooks were actually executed. Do not report historical outputs as a newly reproduced result.
