# Contributing

Bug reports and small, focused changes are welcome. Please open an issue before larger ones.

```bash
git clone https://github.com/GokhanCalkap/weightwright
cd weightwright
uv sync
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

The tests need no GPU, no network and no API key.

- **Bugs:** give the command, the full output, both model ids and your versions of Python, `torch` and `transformers`.
- **New architectures:** add the model type to `ARCHITECTURES` in `tests/tool_models.py`. If the tests pass, list it in the README.
- **Results on other pairs** are very useful, also when an edit does not help. Say which tasks chose the edit and which
  measured it.
- **Do not change** files in `prereg/`, `proof/` and `release/`. They are evidence and are checked by hash.

Contributions are licensed under Apache-2.0.
