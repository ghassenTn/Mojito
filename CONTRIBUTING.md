# Contributing to Mojito

## Branch model

- `main` — default branch and latest stable release. Updated from `develop`
  through a pull request.
- `develop` — integration branch for the next release (v1.2) and base for all
  feature/fix pull requests.
- `feature/<short-name>` — branches created from `develop` for a change.
- `fix/<short-name>` — branches created from `develop` for a bug fix.

`develop` is protected: direct pushes, force pushes, and branch deletion are
disabled. Every change must arrive through a pull request opened against
`develop`.

## Workflow

```bash
git switch develop
git pull --ff-only
git switch -c feature/my-change

# edit, build, and test
./tests/run_tests.sh

git add <files>
git commit -m "Add my change"
git push -u origin feature/my-change
gh pr create --base develop --head feature/my-change
```

Open pull requests against `develop`, not `main`. Keep each PR focused, describe
the behavior change, and include the test command(s) you ran.

## Requirements

- Mojo 1.2.0 (matching the version used by the test suite).
- CPython 3.14 with NumPy 2.5.5 for regenerating the differential fixtures.
- `bash`, `git`, and `grep` for the test/benchmark runners.

Point the runners at your toolchains when they are not in the workspace layout:

```bash
export MOJO=/path/to/mojo
export PYTHON=/path/to/python
```

## Tests

The full differential suite regenerates the NumPy golden fixtures and runs all
22 test suites:

```bash
./tests/run_tests.sh
```

To run one suite against the committed fixtures:

```bash
$MOJO run -I src -I tests tests/test_smoke.mojo
```

Do not edit files under `tests/fixtures/` by hand; regenerate them with
`tests/gen_fixtures.py` from the NumPy 2.5.5 oracle environment.

## Commit messages

Use a short imperative subject line, for example:

```text
Add FFT window helpers
Fix strided reduction overlap
```
