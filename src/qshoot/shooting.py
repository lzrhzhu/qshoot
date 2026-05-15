import numpy as np


def rk4_fwd(psi, dpsi, xi, E, g_func, h):
    g0 = g_func(xi, E)
    g1 = g_func(xi + 0.5 * h, E)
    g2 = g_func(xi + h, E)
    k1y = dpsi;                k1v = g0 * psi
    k2y = dpsi + 0.5*h*k1v;   k2v = g1 * (psi + 0.5*h*k1y)
    k3y = dpsi + 0.5*h*k2v;   k3v = g1 * (psi + 0.5*h*k2y)
    k4y = dpsi + h*k3v;       k4v = g2 * (psi + h*k3y)
    return (psi + (h/6)*(k1y + 2*k2y + 2*k3y + k4y),
            dpsi + (h/6)*(k1v + 2*k2v + 2*k3v + k4v))


def rk4_bwd(psi, dpsi, xi, E, g_func, h):
    g0 = g_func(xi, E)
    g1 = g_func(xi - 0.5 * h, E)
    g2 = g_func(xi - h, E)
    k1y = dpsi;                k1v = g0 * psi
    k2y = dpsi - 0.5*h*k1v;   k2v = g1 * (psi - 0.5*h*k1y)
    k3y = dpsi - 0.5*h*k2v;   k3v = g1 * (psi - 0.5*h*k2y)
    k4y = dpsi - h*k3v;       k4v = g2 * (psi - h*k3y)
    return (psi - (h/6)*(k1y + 2*k2y + 2*k3y + k4y),
            dpsi - (h/6)*(k1v + 2*k2v + 2*k3v + k4v))


def integrate_outward(E, parity, g_func, xi_match, h):
    if parity == 'even':
        psi, dpsi = 1.0, 0.0
    else:
        psi, dpsi = 0.0, 1.0
    N = max(int(round(xi_match / h)), 1)
    xi = 0.0
    for _ in range(N):
        psi, dpsi = rk4_fwd(psi, dpsi, xi, E, g_func, h)
        xi += h
        if abs(psi) > 1e100:
            s = abs(psi); psi /= s; dpsi /= s
    return psi, dpsi


def integrate_inward(E, g_func, xi_max, xi_match, h, bc_func=None):
    if bc_func is not None:
        psi, dpsi = bc_func(xi_max, E)
    else:
        gm = g_func(xi_max, E)
        if gm <= 0:
            return 0.0, 0.0
        psi = 1.0
        dpsi = -np.sqrt(gm) * psi
    N = max(int(round((xi_max - xi_match) / h)), 1)
    xi = xi_max
    for _ in range(N):
        psi, dpsi = rk4_bwd(psi, dpsi, xi, E, g_func, h)
        xi -= h
        if abs(psi) > 1e100:
            s = abs(psi); psi /= s; dpsi /= s
    return psi, dpsi


def residual(E, parity, g_func, xi_match_func, xi_max, h, bc_func=None):
    xi_match = xi_match_func(E)
    po, dpo = integrate_outward(E, parity, g_func, xi_match, h)
    pi, dpi = integrate_inward(E, g_func, xi_max, xi_match, h, bc_func)
    return dpo * pi - po * dpi


def find_intervals(E_lo, E_hi, parity, g_func, xi_match_func, xi_max, dE, h,
                   bc_func=None):
    intervals = []
    E_prev = E_lo
    f_prev = residual(E_prev, parity, g_func, xi_match_func, xi_max, h, bc_func)
    E = E_lo + dE
    while E < E_hi:
        f_curr = residual(E, parity, g_func, xi_match_func, xi_max, h, bc_func)
        if f_prev * f_curr < 0:
            intervals.append((E_prev, E))
        E_prev = E
        f_prev = f_curr
        E += dE
    return intervals


def bisect(E_lo, E_hi, parity, g_func, xi_match_func, xi_max, h,
           bc_func=None, tol=1e-12):
    f_lo = residual(E_lo, parity, g_func, xi_match_func, xi_max, h, bc_func)
    for _ in range(300):
        E_mid = 0.5 * (E_lo + E_hi)
        f_mid = residual(E_mid, parity, g_func, xi_match_func, xi_max, h, bc_func)
        if abs(f_mid) < 1e-15 or (E_hi - E_lo) < tol:
            return E_mid
        if f_lo * f_mid < 0:
            E_hi = E_mid
        else:
            E_lo = E_mid
            f_lo = f_mid
    return 0.5 * (E_lo + E_hi)


def wavefunction(E, parity, g_func, xi_match_func, xi_max, h, bc_func=None):
    xi_match = xi_match_func(E)
    N_out = max(int(round(xi_match / h)), 1)
    actual_match = N_out * h
    N_in = max(int(round((xi_max - actual_match) / h)), 1)
    actual_xi_max = actual_match + N_in * h

    if parity == 'even':
        psi, dpsi = 1.0, 0.0
    else:
        psi, dpsi = 0.0, 1.0
    xi_out = np.linspace(0, actual_match, N_out + 1)
    psi_out = np.zeros(N_out + 1)
    psi_out[0] = psi
    xi = 0.0
    for i in range(N_out):
        psi, dpsi = rk4_fwd(psi, dpsi, xi, E, g_func, h)
        xi += h
        if abs(psi) > 1e100:
            s = abs(psi); psi /= s; dpsi /= s
        psi_out[i + 1] = psi

    if bc_func is not None:
        psi_b, dpsi_b = bc_func(actual_xi_max, E)
    else:
        gm = g_func(actual_xi_max, E)
        psi_b = 1.0
        dpsi_b = -np.sqrt(max(gm, 1e-30)) * psi_b
    xi_in = np.linspace(actual_xi_max, actual_match, N_in + 1)
    psi_in = np.zeros(N_in + 1)
    psi_in[0] = psi_b
    xi = actual_xi_max
    for i in range(N_in):
        psi_b, dpsi_b = rk4_bwd(psi_b, dpsi_b, xi, E, g_func, h)
        xi -= h
        if abs(psi_b) > 1e100:
            s = abs(psi_b); psi_b /= s; dpsi_b /= s
        psi_in[i + 1] = psi_b
    psi_in = psi_in[::-1]
    xi_in = xi_in[::-1]

    scale = psi_out[-1] / psi_in[0] if abs(psi_in[0]) > 1e-30 else 1.0
    psi_in *= scale

    xi_half = np.concatenate([xi_out, xi_in[1:]])
    psi_half = np.concatenate([psi_out, psi_in[1:]])
    return xi_half, psi_half


def normalize_full(xi_arr, psi_arr, parity):
    xf = np.concatenate([-xi_arr[::-1], xi_arr[1:]])
    if parity == 'even':
        pf = np.concatenate([psi_arr[::-1], psi_arr[1:]])
    else:
        pf = np.concatenate([-psi_arr[::-1], psi_arr[1:]])
    norm = np.sqrt(np.trapz(pf ** 2, xf))
    return xf, pf / max(norm, 1e-30)
