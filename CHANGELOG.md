# Changelog

## 0.1.0

The first version that others can use on their own models.

### Added

- The `weightwright` command: `compare`, `evaluate`, `probe`, `search`, `propose`, `apply`, `verify` and `demo`. It works with
  any compatible pair of models and with your own tasks, on CUDA, Apple GPUs and CPUs.
- The same functions as a Python API.
- An example with a real pair of small models, guides for every command, a task format and a recipe format.
- `apply` writes a model card and `weightwright.json`, a record without local paths. It can rebuild a model from such a record
  or from the published `recipe.json`.

### Changed

- `torch`, `transformers` and `safetensors` are now installed by default.
- Merging no longer copies weights in other formats (`.bin`, `.gguf`, …) or training logs from the base model.
- `ww --help` lists only commands that exist. The research command `ww` is otherwise unchanged.

### Fixed

- The probe handles tied output layers that are stored twice, models that scale their output scores, and Apple GPUs.

## 0.0.1.dev0

The research code, the pre-registrations and the records of the experiments.
