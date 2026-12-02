"""Shared constants, paths, storage and plotting style of the experiments."""

import json
from pathlib import Path

import numpy as np

# --- conventions of the experiments ---------------------------------------------
DT = 1e-3  # time step (s)
G0 = 9.81  # gravity (m/s^2)
EPS = 1e-6  # stopping threshold of the solvers
MAX_ITER = 10_000  # maximum number of solver iterations

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "poster" / "figures"

# --- one color and label per solver, the same in every figure --------------------
LABELS = {
    "ncp.pgs": "NCP/PGS",
    "ncp.staggered": "NCP/staggered",
    "ccp.pgs": "CCP/PGS",
    "ccp.admm": "CCP/ADMM",
    "raisim.bisection": "RaiSim",
    "lcp.pgs": "LCP/PGS (4 facets)",
    "lcp.pgs8": "LCP/PGS (8 facets)",
}
COLORS = {
    "ncp.pgs": "#E69F00",
    "ncp.staggered": "#CC79A7",
    "ccp.pgs": "#56B4E9",
    "ccp.admm": "#0072B2",
    "raisim.bisection": "#009E73",
    "lcp.pgs": "#D55E00",
    "lcp.pgs8": "#F0A07A",
}
ANALYTIC_STYLE = dict(color="black", linestyle="--", linewidth=1.2)


# --- storage ---------------------------------------------------------------------


def save(name: str, data: dict, params: dict) -> Path:
    """Save ``data`` (nested dict of arrays, e.g. ``{solver: {field: array}}``)
    and ``params`` (JSON-serializable) to ``results/<name>.npz``."""
    RESULTS_DIR.mkdir(exist_ok=True)
    flat = {}

    def flatten(prefix, value):
        if isinstance(value, dict):
            for key, sub in value.items():
                flatten(f"{prefix}/{key}" if prefix else key, sub)
        else:
            flat[prefix] = np.asarray(value)

    flatten("", data)
    path = RESULTS_DIR / f"{name}.npz"
    np.savez(path, __params__=json.dumps(params), **flat)
    return path


def load(name: str) -> tuple[dict, dict]:
    """Inverse of :func:`save`: ``(data, params)``."""
    with np.load(RESULTS_DIR / f"{name}.npz") as archive:
        params = json.loads(str(archive["__params__"]))
        data: dict = {}
        for key in archive.files:
            if key == "__params__":
                continue
            node = data
            *parents, leaf = key.split("/")
            for parent in parents:
                node = node.setdefault(parent, {})
            node[leaf] = archive[key]
    return data, params
