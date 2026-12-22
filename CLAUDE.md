# AURORA

Python package `brainles_aurora` (Poetry): deep learning models for brain metastasis segmentation (Buchner et al. 2023, Radiotherapy and Oncology, and the AURORA multicenter study).

## Layout
- `brainles_aurora/`: package with the subpackages `inferer` and `utils`. `tests/`: pytest suite. `example/`: example data. `docs/source/`: Sphinx documentation.

## Commands
```bash
poetry install --with dev
poetry run pytest
```
Python >= 3.8 is declared, CI tests 3.8 to 3.12. CUDA 11.4+ is recommended for inference but the tests do not need a GPU. Versions come from git tags (poetry-dynamic-versioning).

## Project-specific review points
- The models expect specific input sequences and a fixed preprocessing (see README). Check that a change does not alter the order of the input channels or the intensity scaling.
- Clinical data: never open or quote scans of patients, only the example data in `example/data`.

## Rules for reviews and answers

- This repository is public, so everything you write here is public. Never quote patient data, credentials or private information about people.
- Claude only reviews and answers in this repository, it does not push to branches.
- Report problems that a change introduces and that you checked, with the file and line. Do not comment on formatting: it is done automatically by black (a maintainer comments `/format` on the pull request).
- Check the numerics of image code: array axes and orientation, voxel spacing, dtype and value range, and whether label maps stay integer-valued.
- Check that a change keeps the public API and the documented behavior (README, `docs/`) consistent, and that new behavior has a test.
