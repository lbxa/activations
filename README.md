# Activations

Install development dependencies:

```sh
uv sync --dev
```

Lint Python files and Jupyter notebooks:

```sh
uv run ruff check .
```

Apply automatic lint fixes with `uv run ruff check . --fix`.

Type-check Python files and the notebook:

```sh
uv run ty check
```

Running the plotting cells in `activations.ipynb` exports each figure to
`figures/` as a vector PDF and a 300 dpi PNG. Use the PDF for publication;
retain the authored figure size to keep labels readable. Learning-curve bands
show ±1 sample standard deviation across seeds, rather than confidence intervals.
