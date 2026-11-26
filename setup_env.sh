#!/usr/bin/env bash
# =============================================================================
# Stage 0 — environment setup
# Project: Learning Probability Flows with Neural Networks
#
# What it does (safe to re-run):
#   1. finds a suitable Python (>= 3.10)
#   2. creates a virtual environment in ./.venv
#   3. installs CPU-only PyTorch + requirements.txt
#   4. registers the Jupyter kernel "Python (rf2d)"
#   5. runs a self-check (imports, seeding, a tiny training benchmark)
#
# If PyTorch has no wheel for the system Python, the script falls back to
# `uv` and builds the environment on Python 3.12 instead.
#
# Usage:   bash setup_env.sh
# Output is also written to setup_env.log in the project folder.
# =============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

VENV_DIR="$PROJECT_DIR/.venv"
VENV_PY="$VENV_DIR/bin/python"
KERNEL_NAME="rf2d"
KERNEL_DISPLAY="Python (rf2d)"
TORCH_INDEX="https://download.pytorch.org/whl/cpu"
FALLBACK_PY="3.12"
LOG_FILE="$PROJECT_DIR/setup_env.log"

exec > >(tee "$LOG_FILE") 2>&1

step() { printf '\n==> %s\n' "$*"; }
info() { printf '    %s\n' "$*"; }
fail() { printf '\n[ERROR] %s\n' "$*"; exit 1; }

step "Project folder: $PROJECT_DIR"
info "$(date '+%Y-%m-%d %H:%M:%S')  |  $(uname -sr)"

# -----------------------------------------------------------------------------
# 1. Python
# -----------------------------------------------------------------------------
step "1/5  Looking for Python >= 3.10"
SYS_PY=""
for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1 &&
       "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        SYS_PY="$(command -v "$cand")"
        break
    fi
done
[[ -n "$SYS_PY" ]] || fail "Python >= 3.10 not found. Install it with:  sudo pacman -S python"
info "found: $SYS_PY ($("$SYS_PY" --version 2>&1))"

# -----------------------------------------------------------------------------
# 2-3. Virtual environment + packages
# -----------------------------------------------------------------------------
install_packages() {
    "$VENV_PY" -m pip install --upgrade pip --quiet &&
    "$VENV_PY" -m pip install torch --index-url "$TORCH_INDEX" &&
    "$VENV_PY" -m pip install -r "$PROJECT_DIR/requirements.txt"
}

step "2/5  Virtual environment: $VENV_DIR"
if [[ -x "$VENV_PY" ]] && "$VENV_PY" -c 'import sys' 2>/dev/null; then
    info "already exists, reusing it ($("$VENV_PY" --version 2>&1))"
else
    rm -rf "$VENV_DIR"
    "$SYS_PY" -m venv "$VENV_DIR" || fail "could not create venv with $SYS_PY"
    info "created with $("$VENV_PY" --version 2>&1)"
fi

step "3/5  Installing packages (CPU-only PyTorch, then requirements.txt)"
if ! install_packages; then
    printf '\n[WARN] Installation failed with %s.\n' "$("$VENV_PY" --version 2>&1)"
    info "Either there is no internet connection, or PyTorch has no wheel for this Python version yet."
    if command -v uv >/dev/null 2>&1; then
        info "Falling back to uv + Python $FALLBACK_PY ..."
        rm -rf "$VENV_DIR"
        uv venv --seed --python "$FALLBACK_PY" "$VENV_DIR" ||
            fail "uv could not create a Python $FALLBACK_PY environment"
        install_packages || fail "installation failed on Python $FALLBACK_PY too, see the messages above"
    else
        fail "Install uv and run this script again:  sudo pacman -S uv  &&  bash setup_env.sh"
    fi
fi

# -----------------------------------------------------------------------------
# 4. Jupyter kernel
# -----------------------------------------------------------------------------
step "4/5  Registering Jupyter kernel \"$KERNEL_DISPLAY\""
"$VENV_PY" -m ipykernel install --user --name "$KERNEL_NAME" --display-name "$KERNEL_DISPLAY"
"$VENV_PY" -m jupyter kernelspec list

# -----------------------------------------------------------------------------
# 5. Self-check
# -----------------------------------------------------------------------------
step "5/5  Self-check"
MPLBACKEND=Agg "$VENV_PY" - <<'PY'
import sys
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import tqdm

print(f"    python      {sys.version.split()[0]}  ({sys.executable})")
print(f"    torch       {torch.__version__}  (CUDA: {torch.cuda.is_available()}, CPU threads: {torch.get_num_threads()})")
print(f"    numpy       {np.__version__}")
print(f"    matplotlib  {matplotlib.__version__}")
print(f"    tqdm        {tqdm.__version__}")

# Reproducibility: the same seed must give the same numbers.
torch.manual_seed(42); a = torch.randn(5)
torch.manual_seed(42); b = torch.randn(5)
np.random.seed(42); c = np.random.randn(5)
np.random.seed(42); d = np.random.randn(5)
assert torch.equal(a, b) and np.array_equal(c, d), "seeding is not reproducible"
print("    seeding     reproducible")

# Plotting works headless.
fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1])
plt.close(fig)
print("    matplotlib  figure OK")

# Benchmark: one Adam step of the planned MLP (3 -> 256 -> 256 -> 256 -> 2, SiLU), batch 1024.
torch.manual_seed(0)
net = torch.nn.Sequential(
    torch.nn.Linear(3, 256), torch.nn.SiLU(),
    torch.nn.Linear(256, 256), torch.nn.SiLU(),
    torch.nn.Linear(256, 256), torch.nn.SiLU(),
    torch.nn.Linear(256, 2),
)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
x, y = torch.randn(1024, 3), torch.randn(1024, 2)
for _ in range(5):  # warm-up
    loss = ((net(x) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
n_steps = 100
t0 = time.perf_counter()
for _ in range(n_steps):
    loss = ((net(x) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
ms = (time.perf_counter() - t0) / n_steps * 1e3
n_params = sum(p.numel() for p in net.parameters())
print(f"    benchmark   {n_params:,} params, {ms:.1f} ms / step  ->  20k steps ~ {ms * 2e4 / 6e4:.1f} min")
print("\n    SELF-CHECK OK")
PY

step "Done. Start working with:"
info "cd \"$PROJECT_DIR\""
info "source .venv/bin/activate"
info "jupyter lab notebooks/01_rectified_flow_2d.ipynb"
info "and choose the kernel \"$KERNEL_DISPLAY\"."
