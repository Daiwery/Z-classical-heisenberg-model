"""
Numerical objects for calculating the two-particle partition function.
"""
from numba import njit
import numpy as np
from scipy.special import dawsn

import Z2_backend


@njit
def cE_norm(hi, hj, l, is_s1, is_s2):
    """cE*exp(-hi-hj-l)"""
    result = 0.
    for s1 in [-1, 1]:
        for s2 in [-1, 1]:
            factor = 1
            factor *= s1 if is_s1 else 1
            factor *= s2 if is_s2 else 1
            result += factor * np.exp((s1-1)*hi+(s2-1)*hj+(s1*s2-1)*l)
    return result


@njit
def cE(hi, hj, l, is_s1, is_s2):
    return cE_norm(hi, hj, l, is_s1, is_s2)*np.exp(hi+hj+l)


def cF_norm(hi, hj, l, is_s1, is_s2):
    """cF*exp(-hi-hj-l)"""
    result = 0.
    for s1 in [-1, 1]:
        for s2 in [-1, 1]:
            factor = 1
            factor *= s1 if is_s1 else 1
            factor *= s2 if is_s2 else 1
            result += factor * np.exp((s1-1)*hi+(s2-1)*hj+(s1*s2-1)*l) * dawsn((hj+s1*l+s2*l*hj/hi)/np.sqrt(2*l*hj/hi))
    return result


def cF(hi, hj, l, is_s1, is_s2):
    return cF_norm(hi, hj, l, is_s1, is_s2)*np.exp(hi+hj+l)


# ===========================================================================================


@njit
def exp_minus_arsinh(x):
    """exp(-asinh(x))"""
    return 1.0 / (np.sqrt(1.0 + x*x) + x)


@njit
def tanh_arsinh(x):
    """tanh(asinh(x))"""
    return x / np.sqrt(1.0 + x*x)


@njit
def segura_bounds(x, n):
    """Bounds for r_n(x) from Segura paper."""
    lower = exp_minus_arsinh((n + 1 + 0.5 * tanh_arsinh((n + 2) / x)) / x)
    upper = exp_minus_arsinh((n + 1 + 0.5 * tanh_arsinh((n + 1) / x)) / x)
    return lower, upper


@njit
def calc_N(hi, hj, l):
    """N(u|eps=1e-6)"""
    u = max(abs(hi), abs(hj), abs(l))
    return int(np.round(np.sqrt(1/4 + 2*u/3*(np.log(2*u/3)+6*np.log(10)))))


@njit
def calc_M(N):
    """M_abc(hi,hj,l|eps=1e-6)"""
    return N


@njit
def recurrence_step(x, n, r_n):
    """One step of the backward recurrence: r_n -> r_{n-1}"""
    return x / (2*n + 1 + x*r_n)


@njit
def get_r_N(x, M, N):
    """Value of r_N(x) for a given M."""
    if x == 0:
        return 0
    lower, upper = segura_bounds(abs(x), M)
    r_M = .5 * (lower + upper)
    if x < 0: r_M = -r_M
    # r_M -> r_N
    r_N = r_M
    for n in range(M, N, -1):
        r_N = recurrence_step(x, n, r_N)
    return r_N


@njit
def F_000(hi, hj, l):
    if hi < 0 or hj < 0 or l < 0:
        return np.nan

    N = calc_N(hi, hj, l)

    F = 2*N + 1
    r_hi, r_hj, r_l = get_r_N(hi, calc_M(N), N), get_r_N(hj, calc_M(N), N), get_r_N(l, calc_M(N), N)
    for n in range(N, 0, -1):
        r_hi = recurrence_step(hi, n, r_hi)
        r_hj = recurrence_step(hj, n, r_hj)
        r_l = recurrence_step(l, n, r_l)
        F = (2*n - 1) + r_hi * r_hj * r_l * F
    return F


@njit
def F_100(hi, hj, l):
    if hi < 0 or hj < 0 or l < 0:
        return np.nan

    N = calc_N(hi, hj, l)

    F = 0.0
    r_hi, r_hj, r_l = get_r_N(hi, calc_M(N), N), get_r_N(hj, calc_M(N), N), get_r_N(l, calc_M(N), N)
    for n in range(N, 0, -1):
        p_hi = recurrence_step(hi, n, r_hi)
        p_hj = recurrence_step(hj, n, r_hj)
        p_l = recurrence_step(l, n, r_l)

        F = (n + (n+1)*p_hi*r_hi) + p_hi*r_hj*r_l*F

        r_hi, r_hj, r_l = p_hi, p_hj, p_l

    return r_hi + r_hj*r_l*F


@njit
def F_110(hi, hj, l):
    if hi < 0 or hj < 0 or l < 0:
        return np.nan
    
    N = calc_N(hi, hj, l)

    F = 0.0
    r_hi, r_hj, r_l = get_r_N(hi, calc_M(N), N), get_r_N(hj, calc_M(N), N), get_r_N(l, calc_M(N), N)
    for n in range(N, 0, -1):
        p_hi = recurrence_step(hi, n, r_hi)
        p_hj = recurrence_step(hj, n, r_hj)
        p_l = recurrence_step(l, n, r_l)

        a_hi = n + (n+1)*p_hi*r_hi
        a_hj = n + (n+1)*p_hj*r_hj

        F = a_hi*a_hj/(2*n+1) + p_hi*p_hj*r_l*F

        r_hi, r_hj, r_l = p_hi, p_hj, p_l

    return r_hi*r_hj + r_l*F


# ===========================================================================================


@njit
def zeta(mi, mj, eta):
    return (eta-mi*mj)/np.sqrt(1-mi*mi)/np.sqrt(1-mj*mj)


mi_mj = Z2_backend.mi_mj