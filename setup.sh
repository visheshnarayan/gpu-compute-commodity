#!/usr/bin/env bash
set -euo pipefail

echo "==> GPU Compute Commodity — environment setup"

# Check for uv
if ! command -v uv &>/dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "uv $(uv --version)"

# Create venv and install dependencies
uv venv .venv
echo "Virtual environment created at .venv"

uv pip install -e ".[dev]" --python .venv/bin/python 2>/dev/null || \
uv pip install -r <(uv pip compile pyproject.toml) --python .venv/bin/python

echo ""
echo "==> Setup complete. To activate:"
echo "    source .venv/bin/activate"
echo ""
echo "==> To generate all figures:"
echo "    python generate_figures.py"
echo ""
echo "==> To launch notebooks:"
echo "    jupyter notebook notebooks/"
echo ""
echo "==> To compile the white paper (requires LaTeX):"
echo "    cd paper && pdflatex gpu_whitepaper.tex && pdflatex gpu_whitepaper.tex"
