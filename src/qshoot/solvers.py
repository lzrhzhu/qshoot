from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .shooting import (find_intervals, bisect, wavefunction, normalize_full)


@dataclass
class Eigenstate:
    index: int
    parity: str
    energy: float
    xi: np.ndarray
    psi: np.ndarray


@dataclass
class ProblemConfig:
    name: str
    title: str
    g_func: Callable
    xi_match_func: Callable
    bc_func: Optional[Callable]
    xi_max: float
    h: float
    E_lo: float
    E_hi: float
    dE: float
    n_levels: int
    plot_xlim: tuple
    plot_ylim: tuple
    potential_func: Optional[Callable] = None
    potential_label: str = r"$V(\\xi)$"


def solve(config: ProblemConfig) -> list[Eigenstate]:
    g = config.g_func
    xm = config.xi_match_func
    bc = config.bc_func

    even_iv = find_intervals(config.E_lo, config.E_hi, 'even', g, xm,
                             config.xi_max, config.dE, config.h, bc)
    odd_iv = find_intervals(config.E_lo, config.E_hi, 'odd', g, xm,
                            config.xi_max, config.dE, config.h, bc)

    eigenvalues = []
    for iv in even_iv:
        eigenvalues.append(('even', bisect(iv[0], iv[1], 'even', g, xm,
                                           config.xi_max, config.h, bc)))
    for iv in odd_iv:
        eigenvalues.append(('odd', bisect(iv[0], iv[1], 'odd', g, xm,
                                          config.xi_max, config.h, bc)))
    eigenvalues.sort(key=lambda x: x[1])

    states = []
    for i, (par, E_val) in enumerate(eigenvalues[:config.n_levels]):
        xi, psi = wavefunction(E_val, par, g, xm, config.xi_max, config.h, bc)
        xf, pf = normalize_full(xi, psi, par)
        states.append(Eigenstate(index=i, parity=par, energy=E_val,
                                 xi=xf, psi=pf))
    return states


def make_harmonic_config(xi_max=10.0, h=0.001, n_levels=4) -> ProblemConfig:
    def g(xi, E):
        return xi ** 2 - E

    def xi_match(E):
        return np.sqrt(max(E, 0.01))

    def bc(xm, E):
        psi = np.exp(-xm ** 2 / 2)
        dpsi = -xm * psi
        return psi, dpsi

    return ProblemConfig(
        name="harmonic",
        title=r"1D Harmonic Oscillator  $\psi''=(\xi^2-E)\psi$",
        g_func=g, xi_match_func=xi_match, bc_func=bc,
        xi_max=xi_max, h=h,
        E_lo=0.5, E_hi=2 * n_levels + 0.5, dE=0.5,
        n_levels=n_levels,
        plot_xlim=(-8, 8), plot_ylim=(-0.9, 0.9),
        potential_func=lambda xi: xi ** 2,
        potential_label=r"$V(\xi)=\xi^2$",
    )


def make_infinite_well_config(xi_max=1.0, h=0.001, n_levels=4) -> ProblemConfig:
    def shoot(E, h_step=None):
        hs = h_step or h
        N = int(round(1.0 / hs))
        psi, dpsi = 0.0, 1.0
        xi = 0.0
        g_v = -E
        for _ in range(N):
            k1y = dpsi;            k1v = g_v * psi
            k2y = dpsi+0.5*hs*k1v; k2v = g_v*(psi+0.5*hs*k1y)
            k3y = dpsi+0.5*hs*k2v; k3v = g_v*(psi+0.5*hs*k2y)
            k4y = dpsi+hs*k3v;     k4v = g_v*(psi+hs*k3y)
            psi  += (hs/6)*(k1y+2*k2y+2*k3y+k4y)
            dpsi += (hs/6)*(k1v+2*k2v+2*k3v+k4v)
        return psi

    def g(xi, E):
        return -E

    def xi_match(E):
        return 1.0

    config = ProblemConfig(
        name="infinite_well",
        title=r"Infinite Square Well  $\psi''=-\tilde{E}\psi$",
        g_func=g, xi_match_func=xi_match, bc_func=None,
        xi_max=1.0, h=h,
        E_lo=0.5, E_hi=200.0, dE=0.5,
        n_levels=n_levels,
        plot_xlim=(-0.05, 1.05), plot_ylim=(-1.5, 1.5),
    )

    config._shoot_func = shoot
    return config


def solve_infinite_well(config: ProblemConfig) -> list[Eigenstate]:
    shoot = config._shoot_func
    hs = config.h
    intervals = []
    E_prev = config.E_lo
    f_prev = shoot(E_prev)
    E = config.E_lo + config.dE
    while E < config.E_hi:
        f_curr = shoot(E)
        if f_prev * f_curr < 0:
            intervals.append((E_prev, E))
        E_prev = E
        f_prev = f_curr
        E += config.dE

    eigenvalues = []
    for E_lo, E_hi in intervals:
        flo = shoot(E_lo)
        for _ in range(300):
            Em = 0.5 * (E_lo + E_hi)
            fm = shoot(Em)
            if abs(fm) < 1e-15 or (E_hi - E_lo) < 1e-12:
                break
            if flo * fm < 0:
                E_hi = Em
            else:
                E_lo = Em
                flo = fm
        eigenvalues.append(0.5 * (E_lo + E_hi))

    states = []
    N = int(round(1.0 / hs))
    xi = np.linspace(0, 1, N + 1)
    for i, E_val in enumerate(eigenvalues[:config.n_levels]):
        psi_arr = np.zeros(N + 1)
        psi, dpsi = 0.0, 1.0
        psi_arr[0] = psi
        g_v = -E_val
        for j in range(N):
            k1y = dpsi;            k1v = g_v * psi
            k2y = dpsi+0.5*hs*k1v; k2v = g_v*(psi+0.5*hs*k1y)
            k3y = dpsi+0.5*hs*k2v; k3v = g_v*(psi+0.5*hs*k2y)
            k4y = dpsi+hs*k3v;     k4v = g_v*(psi+hs*k3y)
            psi  += (hs/6)*(k1y+2*k2y+2*k3y+k4y)
            dpsi += (hs/6)*(k1v+2*k2v+2*k3v+k4v)
            psi_arr[j+1] = psi
        norm = np.sqrt(np.trapz(psi_arr ** 2, xi))
        psi_n = psi_arr / max(norm, 1e-30)
        states.append(Eigenstate(index=i, parity='even', energy=E_val,
                                 xi=xi, psi=psi_n))
    return states


def make_finite_well_config(V0=50.0, xi_max=5.0, h=0.001,
                            n_levels=4) -> ProblemConfig:
    def g(xi, E):
        V = -V0 if abs(xi) < 1.0 else 0.0
        return V - E

    def xi_match(E):
        return 1.0

    return ProblemConfig(
        name="finite_well",
        title=rf"Finite Square Well ($\tilde{{V}}_0={V0:.0f}$)  "
              r"$\psi''=(V(\xi)-E)\psi$",
        g_func=g, xi_match_func=xi_match, bc_func=None,
        xi_max=xi_max, h=h,
        E_lo=-V0 + 0.001, E_hi=-0.001, dE=0.5,
        n_levels=n_levels,
        plot_xlim=(-xi_max, xi_max), plot_ylim=(-1.6, 1.6),
        potential_func=lambda xi, _V0=V0: (
            np.where(np.abs(xi) < 1.0, -_V0, 0.0)),
        potential_label=rf"$V(\xi)$, $V_0={V0:.0f}$",
    )


def make_double_well_config(lam=20.0, xi_max=4.0, h=0.001,
                            n_levels=4) -> ProblemConfig:
    def g(xi, E):
        return lam * ((xi ** 2 - 1.0) ** 2 - E)

    def xi_match(E):
        return np.sqrt(max(1.0 + np.sqrt(max(E / lam, 0.0)), 0.5))

    return ProblemConfig(
        name="double_well",
        title=rf"Double-Well Potential ($\lambda={lam}$)  "
              r"$\psi''=\lambda[(\xi^2-1)^2-E]\psi$",
        g_func=g, xi_match_func=xi_match, bc_func=None,
        xi_max=xi_max, h=h,
        E_lo=0.001, E_hi=min(lam * 0.99, 5.0), dE=0.01,
        n_levels=n_levels,
        plot_xlim=(-xi_max, xi_max), plot_ylim=(-0.9, 0.9),
        potential_func=lambda xi, _lam=lam: _lam * (xi ** 2 - 1) ** 2,
        potential_label=rf"$V(\xi)=\lambda(\xi^2-1)^2$, $\lambda={lam}$",
    )


PROBLEM_FACTORIES = {
    "harmonic": make_harmonic_config,
    "infinite_well": make_infinite_well_config,
    "finite_well": make_finite_well_config,
    "double_well": make_double_well_config,
}

PROBLEM_LABELS = {
    "harmonic": "Harmonic Oscillator",
    "infinite_well": "Infinite Square Well",
    "finite_well": "Finite Square Well",
    "double_well": "Double-Well Potential",
}


def solve_problem(config: ProblemConfig) -> list[Eigenstate]:
    if config.name == "infinite_well":
        return solve_infinite_well(config)
    return solve(config)
