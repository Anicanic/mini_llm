# GitHub Release Checklist

Use this checklist before creating or pushing a public `mini_llm` repository.

## Repository Scope

- [ ] Keep source code, configs, tests, tiny/synthetic examples, and reports.
- [ ] Do not commit local checkpoints, training runs, packed corpora, tokenizer artifacts, or virtual environments.
- [ ] Decide whether this repository is a teaching project, a research prototype, or a model release. The current state is best described as a teaching-grade trainable prototype.

## Required Before Public Release

- [ ] Choose and add a `LICENSE` file.
- [ ] Run `pytest -q`.
- [ ] Confirm `git status --short` contains only intended source/docs/config changes.
- [ ] Review `README.md` for accurate setup and training commands.
- [ ] Confirm large files are ignored: `checkpoints/`, `runs/`, `artifacts/`, `data/processed/`, `data/packed_v2/`, `*.safetensors`, `*.pt`.
- [ ] Make sure no private data, API keys, local paths, crash dumps, or unpublished corpora are included.

## Optional Before Public Release

- [ ] Add screenshots or short examples of training logs.
- [ ] Add a small CPU-friendly demo config if the debug 30M run is too heavy for common laptops.
- [ ] Publish trained weights separately through GitHub Releases, Git LFS, or a model hub if needed.
- [ ] Add a short model card if weights are shared.

## Current Local Notes

- Debug 30M training has been validated on tiny data.
- 120M smoke training has been validated on synthetic data.
- Real 100M-token pilot is blocked until licensed real corpus data is available.
- The synthetic tokenizer currently has an actual vocab of 1840 because the corpus is tiny.
