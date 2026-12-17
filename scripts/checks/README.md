Standalone checks and helper scripts moved out of `tests/` (they are not pytest tests: they need a
specific engine, binary or machine path, or have no assertions). Run them directly with `python`.
Some contain paths from the original development cluster that must be adapted before use.
