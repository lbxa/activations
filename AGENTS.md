# Repository Guidelines

## Project Structure

- `activations.ipynb` is the main experiment. It loads Fashion-MNIST, trains models with different activation functions, and analyzes learning curves, gradient propagation, saturation, and neuron dormancy.
- `theme.py` defines the shared Matplotlib style and figure export helper. `figures/` holds the exported vector PDFs and 300 dpi PNGs. `main.py` is a minimal entry point.
- `pyproject.toml` declares dependencies and `uv.lock` records resolved versions. The local Python version is pinned to 3.12 in `.python-version`.

## Development Commands

- `uv sync --dev` installs the experiment and development dependencies.
- `uv run jupyter notebook activations.ipynb` opens the experiment. Run the cells in order because later analyses use earlier training results. A fresh run may need to download Fashion-MNIST, and the TikZ diagram cell requires a working LaTeX installation.
- `uv run ruff check .` lints Python files and notebooks. Use `uv run ruff check . --fix` to apply automatic lint fixes, then review the diff.
- `uv run ty check` checks types in the Python files and notebook.

## Coding Style

Keep experiment logic, data preparation, metric calculations, and experiment types in the Jupyter notebook beside their results so they can be inspected and diagnosed inline. Use `analysis.py` only for plotting helpers that take prepared results.

Use four-space indentation, `snake_case` for Python functions and variables, and uppercase names for constants. Keep explanations, methodology, and conclusions in notebook Markdown cells. Reuse the shared plotting style and `save_figure` helper, and give new figures descriptive kebab-case names such as `gradient-propagation`.

## Figure Presentation

Keep axis gridlines off in every plot, including on logarithmic axes.

Keep figure text to what readers need to read the graphic, such as axis labels, units, and essential keys. Put optional subtitles, explanatory text, and interpretation in the caption or surrounding prose.

## Validation

The project has no configured automated test suite or coverage threshold. Run Ruff and ty, then rerun the changed notebook cells and their prerequisites. For changes to experiment setup or training, restart the kernel and run the notebook from the top. For plot changes, inspect both exported formats and check that labels remain readable at the authored size.

## Commits and Pull Requests

Use short, imperative commit subjects. In pull requests, describe what changed, list the checks you ran, and link any relevant issue. For changes that affect reported results, summarize the effect and include the updated figures.
