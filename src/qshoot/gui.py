import tkinter as tk
from tkinter import ttk

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from .solvers import (
    PROBLEM_FACTORIES, PROBLEM_LABELS, solve_problem,
    make_harmonic_config, make_finite_well_config, make_double_well_config,
)

COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
          '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']


class QShootApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("qshoot — Quantum Eigenstate Solver")
        self.root.geometry("1100x750")
        self.root.minsize(900, 600)

        self._build_controls()
        self._build_plot()
        self._build_status()

    def _build_controls(self):
        ctrl = ttk.Frame(self.root, padding=8)
        ctrl.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(ctrl, text="Potential:", font=("", 10, "bold")).pack(
            anchor=tk.W, pady=(0, 4))
        self.problem_var = tk.StringVar(value="harmonic")
        for key, label in PROBLEM_LABELS.items():
            ttk.Radiobutton(ctrl, text=label, variable=self.problem_var,
                            value=key, command=self._on_problem_change).pack(
                anchor=tk.W, padx=8)

        ttk.Separator(ctrl, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        self._param_frame = ttk.LabelFrame(ctrl, text="Parameters", padding=6)
        self._param_frame.pack(fill=tk.X)

        self.param_entries: dict[str, ttk.Entry] = {}
        self._add_param(self._param_frame, "n_levels", "Levels:", "4")

        self._extra_frame = ttk.LabelFrame(
            ctrl, text="Problem Params", padding=6)
        self._extra_frame.pack(fill=tk.X, pady=(6, 0))
        self._extra_entries: dict[str, ttk.Entry] = {}
        self._rebuild_extra_params()

        ttk.Separator(ctrl, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        self.solve_btn = ttk.Button(ctrl, text="Solve", command=self._solve)
        self.solve_btn.pack(fill=tk.X, pady=2)
        self.export_btn = ttk.Button(ctrl, text="Export PNG...",
                                     command=self._export)
        self.export_btn.pack(fill=tk.X, pady=2)

    def _add_param(self, parent, key, label, default):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=label, width=12).pack(side=tk.LEFT)
        var = tk.StringVar(value=default)
        entry = ttk.Entry(row, textvariable=var, width=10)
        entry.pack(side=tk.RIGHT)
        self.param_entries[key] = var

    def _rebuild_extra_params(self):
        for w in self._extra_frame.winfo_children():
            w.destroy()
        self._extra_entries.clear()

        key = self.problem_var.get()
        if key == "finite_well":
            self._add_extra("V0", "V₀:", "50")
        elif key == "double_well":
            self._add_extra("lam", "λ:", "20")
        elif key == "harmonic":
            self._add_extra("xi_max", "ξ_max:", "10")
        elif key == "infinite_well":
            pass

    def _add_extra(self, key, label, default):
        row = ttk.Frame(self._extra_frame)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=label, width=12).pack(side=tk.LEFT)
        var = tk.StringVar(value=default)
        ttk.Entry(row, textvariable=var, width=10).pack(side=tk.RIGHT)
        self._extra_entries[key] = var

    def _on_problem_change(self):
        self._rebuild_extra_params()

    def _get_float(self, var, fallback):
        try:
            return float(var.get())
        except (ValueError, tk.TclError):
            return fallback

    def _get_int(self, var, fallback):
        try:
            return int(var.get())
        except (ValueError, tk.TclError):
            return fallback

    def _build_plot(self):
        plot_frame = ttk.Frame(self.root)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(8, 5.5), dpi=100)
        self.ax1 = self.fig.add_subplot(111)
        self.ax2 = None
        self.ax1.set_xlabel(r"$\xi$", fontsize=13)
        self.ax1.set_ylabel(r"$\psi(\xi)$", fontsize=13)
        self.ax1.set_title("qshoot — select a potential and click Solve",
                           fontsize=13)
        self.ax1.grid(True, alpha=0.3)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.draw()

        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar.update()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _build_status(self):
        self.status_var = tk.StringVar(value="Ready")
        status = ttk.Label(self.root, textvariable=self.status_var,
                           relief=tk.SUNKEN, anchor=tk.W, padding=(4, 2))
        status.pack(side=tk.BOTTOM, fill=tk.X)

    def _solve(self):
        key = self.problem_var.get()
        n_levels = self._get_int(self.param_entries["n_levels"], 4)

        self.status_var.set("Solving...")
        self.root.update_idletasks()

        try:
            config = self._make_config(key, n_levels)
            states = solve_problem(config)

            self._plot_results(config, states)

            info = "  |  ".join(
                f"n={s.index}({s.parity[0]}): E={s.energy:.6f}"
                for s in states)
            self.status_var.set(f"Found {len(states)} states — {info}")
        except Exception as exc:
            self.status_var.set(f"Error: {exc}")

    def _make_config(self, key, n_levels):
        if key == "harmonic":
            xm = self._get_float(
                self._extra_entries.get("xi_max", tk.StringVar(value="10")),
                10)
            return make_harmonic_config(xi_max=xm, n_levels=n_levels)
        elif key == "infinite_well":
            from .solvers import make_infinite_well_config
            return make_infinite_well_config(n_levels=n_levels)
        elif key == "finite_well":
            V0 = self._get_float(
                self._extra_entries.get("V0", tk.StringVar(value="50")), 50)
            return make_finite_well_config(V0=V0, n_levels=n_levels)
        elif key == "double_well":
            lam = self._get_float(
                self._extra_entries.get("lam", tk.StringVar(value="20")), 20)
            return make_double_well_config(lam=lam, n_levels=n_levels)
        raise ValueError(f"Unknown problem: {key}")

    def _plot_results(self, config, states):
        self.fig.clear()
        self.ax1 = self.fig.add_subplot(111)
        self.ax2 = None

        for i, state in enumerate(states):
            c = COLORS[i % len(COLORS)]
            lbl = f"n={state.index}({state.parity[0]}), E={state.energy:.4f}"
            self.ax1.plot(state.xi, state.psi, color=c, lw=1.5, label=lbl)

        self.ax1.axhline(0, color='k', lw=0.3)

        if config.potential_func is not None:
            self.ax2 = self.ax1.twinx()
            xlo, xhi = config.plot_xlim
            xi_v = np.linspace(xlo, xhi, 2000)
            V = config.potential_func(xi_v)
            self.ax2.plot(xi_v, V, 'k--', lw=1.5, alpha=0.5,
                          label=config.potential_label)
            self.ax2.set_ylabel(config.potential_label, fontsize=12,
                                color='gray')
            self.ax2.tick_params(axis='y', labelcolor='gray')

        if config.name == "infinite_well":
            self.ax1.axvline(0, color='k', lw=2.5)
            self.ax1.axvline(1, color='k', lw=2.5)
            self.ax1.fill_between([-0.05, 0], -1.5, 1.5, color='gray',
                                  alpha=0.15)
            self.ax1.fill_between([1, 1.05], -1.5, 1.5, color='gray',
                                  alpha=0.15)
        elif config.name == "finite_well":
            xm = config.xi_max
            self.ax1.axvline(-1, color='gray', ls='--', lw=0.8, alpha=0.6)
            self.ax1.axvline(1, color='gray', ls='--', lw=0.8, alpha=0.6)
            self.ax1.fill_between([-xm, -1], -1.6, 1.6, alpha=0.06,
                                  color='gray')
            self.ax1.fill_between([1, xm], -1.6, 1.6, alpha=0.06,
                                  color='gray')

        self.ax1.set_xlabel(r"$\xi$", fontsize=13)
        self.ax1.set_ylabel(r"$\psi(\xi)$", fontsize=13)
        self.ax1.set_title(config.title, fontsize=13, fontweight='bold')
        self.ax1.legend(fontsize=9, loc='upper right')
        self.ax1.set_xlim(config.plot_xlim)
        self.ax1.set_ylim(config.plot_ylim)
        self.ax1.grid(True, alpha=0.3)

        self.fig.tight_layout()
        self.canvas.draw()

    def _export(self):
        from tkinter import filedialog
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("SVG", "*.svg"), ("PDF", "*.pdf")],
            title="Export plot")
        if path:
            self.fig.savefig(path, dpi=150, bbox_inches='tight')
            self.status_var.set(f"Exported to {path}")


def main():
    root = tk.Tk()
    QShootApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
