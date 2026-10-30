# GitHub preparation

## Already prepared

- Research notebooks are grouped by purpose and indexed in the notebook catalogue.
- All Python files are in `python_scripts/`.
- Original files and migration hashes are preserved; unrelated coursework and interaction logs are archived.
- Raw data, model weights, local secrets and archive contents are excluded by `.gitignore`.
- A deterministic baseline, protocol tests, static audit and GitHub Actions checks are included.
- API keys were removed from the comparison notebook in favor of environment lookups.

## Owner decisions before a public release

1. Confirm project title, authors, supervisor, affiliation and contributor consent. Add these to the README without implying unconfirmed endorsement.
2. Confirm dataset sources and redistribution rights. Either publish permitted data with source metadata or provide a stable acquisition link and checksum. Raw datasets currently stay local, so a public clone cannot reproduce the reference numbers unaided.
3. Rotate/revoke previously embedded API keys. Review code, outputs, images and metadata for personal or restricted information. Static pattern checks are not a complete security review.
4. Choose a code license with all contributors' agreement, and document separate data/model terms. No license is invented here.
5. Reproduce the chosen presentation notebook in a clean environment. Record versions and correct its paths and scientific validation issues before reporting model performance.
6. Decide how to distribute trained artifacts: an approved release, institutional storage, or Git LFS. Do not force-add the ignored 1.34 GB or 353 MB pickle files.

## Review and upload

The local project is prepared for Git tracking. For a new checkout, create an empty GitHub repository and use the commands below; skip initialization and the initial commit if they already exist:

```bash
git init
git branch -M main
git add .
git status --short
git diff --cached --stat
python python_scripts/audit_project.py
python -m unittest discover -s python_scripts -p "test_*.py" -v
git commit -m "Organize air quality forecasting research and add reproducible baselines"
```

Inspect the staged files before committing; `.gitignore` is not a substitute for that review. Set the remote to the repository you created, then push `main`. Do not use `git add -f` for data, models, credentials or archived material without resolving rights and size constraints.
