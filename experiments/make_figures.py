"""Figures of experiments E1-E4.

Every ``plot_*`` function takes the data returned by the experiment's ``run``
(or loaded from ``results/``) and returns a matplotlib figure; notebooks call
them directly. ``python -m experiments.make_figures`` draws all of them from
``results/`` into ``poster/figures/*.svg``.
"""

from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import ANALYTIC_STYLE, COLORS, EPS, FIGURES_DIR, LABELS, load

# Figures are drawn at their printed size: a poster column is ~10 in wide, so a
# font size of 15 pt in matplotlib is ~15 pt on the poster (body text: 16 pt).
FULL_WIDTH = 10.0  # in, one poster column
HALF_WIDTH = 4.9  # in, half a column

POSTER_RC = {
    "font.size": 15,
    "axes.titlesize": 15,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12.5,
    "legend.frameon": False,
    "lines.linewidth": 2.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",  # keep text as text in the SVG
    "figure.facecolor": "none",  # transparent: the poster panels are tinted
    "axes.facecolor": "none",
    "savefig.facecolor": "none",
    # match the poster serif (Libertinus is a fork of Linux Libertine)
    "font.family": "serif",
    "font.serif": ["Linux Libertine O", "DejaVu Serif"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Linux Libertine O",
    "mathtext.it": "Linux Libertine O:italic",
    "mathtext.bf": "Linux Libertine O:bold",
}


@contextmanager
def poster_style():
    with plt.rc_context(POSTER_RC):
        yield


def _solvers(data):
    return [key for key in data if key in LABELS]


# --- E1 ----------------------------------------------------------------------------


def plot_e1_height_energy(data):
    """(a) height and (b) mechanical energy over time, against the analytical solution."""
    with poster_style():
        fig, (ax_z, ax_e) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 3.2))
        for name in _solvers(data):
            d = data[name]
            ax_z.plot(d["t"], 1e3 * d["z"], color=COLORS[name], label=LABELS[name])
            ax_e.plot(d["t"], d["energy"], color=COLORS[name], label=LABELS[name])
        ana = data["analytic"]
        ax_e.plot(ana["t"], ana["energy"], label="analytical", **ANALYTIC_STYLE)
        for ax in (ax_z, ax_e):
            ax.axvline(float(ana["t_stop"]), color="grey", lw=0.8, ls=":")
        ax_z.set(xlabel="time (s)", ylabel="height z (mm)", title="(a) height of the sliding mass")
        ax_e.set(xlabel="time (s)", ylabel="mechanical energy (J)", title="(b) energy")
        ax_z.legend()
        ax_e.legend()
        fig.tight_layout()
    return fig


def plot_e1_levitation_law(data):
    """(a) separation per contact step against dt mu ||c_T|| (Anitescu), (b) mean height."""
    with poster_style():
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 3.4))
        dts, v0s, mu = data["dts"], data["v0s"], float(data["mu"])
        cmap = plt.get_cmap("viridis", len(v0s))
        for j, v0 in enumerate(v0s):
            color = cmap(j)
            ax_a.loglog(1e3 * data["predicted"][:, j], 1e3 * data["separation"][:, j], "o",
                        color=color, label=f"$v_0$ = {v0:g} m/s")
            ax_b.loglog(1e3 * dts, 1e3 * data["mean_height"][:, j], "o-",
                        color=color, label=f"$v_0$ = {v0:g} m/s")
        lims = np.array([1e3 * data["predicted"].min() / 2, 1e3 * data["predicted"].max() * 2])
        ax_a.loglog(lims, lims, label="slope 1", **ANALYTIC_STYLE)
        ax_a.set(xlabel=r"$\Delta t\,\mu\,\|c_T\|$ (mm)", ylabel=r"$\Delta t\,c_N$ per contact step (mm)",
                 title="(a) separation per contact step")
        ax_b.set(xlabel=r"time step $\Delta t$ (ms)", ylabel="mean height while sliding (mm)",
                 title="(b) mean height: independent of $\\Delta t$")
        ax_a.legend()
        # direct labels instead of a legend (the lines span the whole axis)
        for j, v0 in enumerate(v0s):
            ax_b.annotate(f"$v_0$ = {v0:g} m/s", (1e3 * dts[-1], 1e3 * data["mean_height"][-1, j]),
                          xytext=(6, 0), textcoords="offset points", va="center",
                          color=cmap(j), fontsize=12.5)
        ax_b.set_xticks(1e3 * dts, [f"{1e3 * dt:g}" for dt in dts])
        ax_b.xaxis.set_minor_locator(plt.NullLocator())
        ax_b.set_xlim(1e3 * dts[0] / 1.3, 1e3 * dts[-1] * 4)
        fig.tight_layout()
    return fig


# --- E2 ----------------------------------------------------------------------------


def plot_e2_trajectories(data):
    """(a) planar trajectories, (b) angle between friction and -c_T."""
    with poster_style():
        fig, (ax_xy, ax_angle) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
        reach = 0.0
        for name in _solvers(data):
            d = data[name]
            ax_xy.plot(d["x"], d["y"], color=COLORS[name], label=LABELS[name])
            ax_angle.plot(d["t"], d["angle"], color=COLORS[name], label=LABELS[name])
            reach = max(reach, np.hypot(d["x"][-1], d["y"][-1]))
        u = data["initial_direction"]
        ax_xy.plot([0, 1.1 * reach * u[0]], [0, 1.1 * reach * u[1]], label="initial direction", **ANALYTIC_STYLE)
        ax_xy.set(xlabel="x (m)", ylabel="y (m)", aspect="equal", title="(a) trajectory of the sliding mass")
        ax_angle.set(xlabel="time (s)", ylabel=r"angle($\lambda_T$, $-c_T$) (deg)",
                     title="(b) deviation of friction from the MDP")
        ax_xy.legend(loc="upper left")
        fig.tight_layout()
    return fig


# --- E3 ----------------------------------------------------------------------------


def plot_e3_internal_forces(data, t_max=0.25, solvers=("ccp.pgs", "raisim.bisection", "ccp.admm")):
    """y impulse of the 4 corners against time, one panel per solver.

    ``t_max`` restricts the plot to stiction and the start of sliding: later,
    the CCP makes the cube bounce and the impacts dwarf the internal forces.
    """
    solvers = [name for name in (solvers or _solvers(data)) if name in data]
    with poster_style():
        ncols = len(solvers)
        nrows = -(-len(solvers) // ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(FULL_WIDTH, 2.7 * nrows), sharex=True, sharey=True)
        axes = np.atleast_1d(axes).ravel()
        onset = float(data["sliding_onset"])
        for ax, name in zip(axes, solvers):
            d = data[name]
            keep = slice(None) if t_max is None else d["t"] <= t_max
            for i in range(4):
                ax.plot(d["t"][keep], 1e3 * d["lam_y"][keep, i], lw=1.4, label=f"corner {i + 1}")
            ax.axvline(onset, color="grey", lw=0.8, ls=":")
            ax.set_title(LABELS[name], pad=4)
        for ax in axes[-ncols:]:
            ax.set_xlabel("time (s)")
        for ax in axes[::ncols]:
            ax.set_ylabel(r"$\lambda_y^{(i)}$ (mN s)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.12))
        fig.tight_layout()
    return fig


# --- E4 ----------------------------------------------------------------------------


def plot_e4_convergence(data):
    """Residual against iterations for the heavy-on-light stack."""
    with poster_style():
        fig, ax = plt.subplots(figsize=(HALF_WIDTH, 3.4))
        for name in _solvers(data):
            r = data[name]["residual"]
            style = dict(marker="o", ms=5) if len(r) <= 20 else {}
            if name == "ncp.pgs":  # identical to CCP/PGS here (nothing slides)
                style["ls"] = "--"
            ax.semilogy(np.arange(1, len(r) + 1), r, color=COLORS[name], label=LABELS[name], **style)
        ax.axhline(EPS, color="grey", lw=0.8, ls=":")
        ax.set(xscale="log", xlabel="iteration", ylabel=r"residual $\epsilon_{abs}$",
               title=f"cond(G) = {float(data['condition_number']):.0e}")
        ax.legend(fontsize=11.5)
        fig.tight_layout()
    return fig


def plot_e4_mass_ratio(data):
    """Final NCP criterion against the mass ratio."""
    with poster_style():
        fig, ax = plt.subplots(figsize=(HALF_WIDTH, 3.4))
        for name in _solvers(data):
            ax.loglog(data["ratios"], np.maximum(data[name]["final_residual"], 1e-16), marker="o",
                      color=COLORS[name], label=LABELS[name], ls="--" if name == "ncp.pgs" else "-")
        ax.axhline(EPS, color="grey", lw=0.8, ls=":")
        ax.set(xlabel=r"mass ratio $m_2 / m_1$", ylabel="final NCP criterion",
               title="after at most $10^4$ iterations")
        fig.tight_layout()
    return fig


# --- all figures -------------------------------------------------------------------

FIGURES = {
    "e1_height_energy": ("e1_sliding", plot_e1_height_energy),
    "e1_levitation_law": ("e1_levitation_law", plot_e1_levitation_law),
    "e2_trajectories": ("e2_diagonal", plot_e2_trajectories),
    "e3_internal_forces": ("e3_internal_forces", plot_e3_internal_forces),
    "e4_convergence": ("e4_conditioning", plot_e4_convergence),
    "e4_mass_ratio": ("e4_mass_ratio", plot_e4_mass_ratio),
}


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for figure, (result, plot) in FIGURES.items():
        try:
            data, _ = load(result)
        except FileNotFoundError:
            print(f"skip {figure}: results/{result}.npz missing (run the experiment first)")
            continue
        path = FIGURES_DIR / f"{figure}.svg"
        with poster_style():  # fonts and svg.fonttype are resolved at save time
            fig = plot(data)
            fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    main()
