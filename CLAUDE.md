# AURORA

Python package `brainles_aurora` (Poetry): deep learning models for brain metastasis segmentation (Buchner et al. 2023, Radiotherapy and Oncology, and the AURORA multicenter study).

## Layout
- `brainles_aurora/`: package with the subpackages `inferer` and `utils`. `tests/`: pytest suite. `example/`: example script and BraTS example data. `docs/source/`: Sphinx documentation.

## Commands
```bash
pip install -e . pytest flake8   # as in CI (or: poetry install)
pytest
flake8 . --select=E9,F63,F7,F82
```
Python >= 3.8 is declared, CI tests 3.8 to 3.12. The README asks for CUDA 11.4+ and a GPU with at least 6 GB of VRAM for inference. The tests include a CPU test, and tests that need CUDA are skipped when it is not available. Versions come from git tags (poetry-dynamic-versioning).

## Project-specific review points
- The models expect specific input sequences and a fixed preprocessing (see README). Check that a change does not alter the order of the input channels or the intensity scaling.
- Clinical data: never open or quote scans of patients, only the four BraTS example files in `example/data`.

## Rules for reviews and answers

- This repository is public, so everything you write here is public. Never quote patient data, credentials or private information about people.
- Claude pushes only when a user with write access asks for it with `@claude`. It never pushes to the default branch and never force-pushes. It works on the branch of the pull request, or on a new branch. For a pull request from a fork it pushes to a branch `pr-N` of this repository, not to the fork. A review that nobody asked to fix does not push.
- Report problems that a change introduces and that you checked, with the file and line. Do not comment on formatting: the lint workflow checks it with black, and a separate autoformat workflow fixes it. Never write a slash command (a word that starts with `/`) in a comment, because comments can trigger that workflow.
- Check the numerics of image code: array axes and orientation, voxel spacing, dtype and value range, and whether label maps stay integer-valued.
- Check that a change keeps the public API and the documented behavior (README and the Sphinx documentation in `docs/source`, where the repository has one) consistent, and that new behavior has a test.
