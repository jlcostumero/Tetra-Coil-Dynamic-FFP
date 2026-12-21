# -*- coding: utf-8 -*-
"""
piloto_nivel1.py — Piloto Rápido Fail-Fast Nivel 1 (T-020-piloto, v2 corregida).

Evalúa Nivel 1 Config. A (Coaxial XY +Z/-Z) en sus 3 modos de núcleo:
  - O-0 hueco (8 pirámides externas: Modo Oscuro/Cúspide y Modo En-Fase Dipolar)
  - O-1 bobina octaédrica horizontal central
  - O-2 8 sub-tetraedros a/2 anidados en el octaedro
frente a la línea base de 3 bobinas ortogonales XYZ (Helmholtz 3D) normalizadas
a igual potencia óhmica AC P = sum(I_rms^2 R_AC(f)) con R_AC exacto de
Bessel/Kelvin + proximidad aditiva de Ferreira (1994).

Contrasta numéricamente las hipótesis pre-registradas H1, H2, H3
(docs/T-000_protocolo_prerregistro.md §2) y emite veredictos honestos.

Geometría: SIEMPRE desde core/geometry_core.py (SSOT) vía simulacion/em_core.py.
Salidas: simulacion/salidas/ (JSON + CSV + SVG + PNG + resumen_piloto_nivel1.md).
"""

import csv
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "simulacion"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from em_core import (
    MU0,
    Coil,
    attenuation_db,
    build_nivel1_coils,
    coupling_k,
    dipole_moment,
    field_grid,
    grad_magnitude,
    min_distance_to_coils,
    mp_B,
    mp_sources_from_polylines,
    neumann_L,
    neumann_M,
    r_ac,
    solve_frequency,
    solve_time,
    z_matrix,
)

SALIDAS = os.path.join(ROOT, "simulacion", "salidas")
os.makedirs(SALIDAS, exist_ok=True)

# ------------------------------------------------------------------------------
# Parámetros de operación (kb/parameters_master.yaml + docs/T-000)
# ------------------------------------------------------------------------------
F_NOM = 1.0e5            # Hz (100 kHz)
I_NOM_RMS = 1.0          # A RMS nominal por bobina externa
V_SRC_PK = 12.0          # V pico fuente AC
R_LOAD_WPT = 0.25        # Ohm carga serie adaptada en pasivas O-2 (w0*L_o2 ~ 0.56 Ohm)
N_MC = 200               # muestras Monte Carlo H2 (>= 200 exigido)
N_MC_H3 = 25             # muestras Monte Carlo temporal H3
TOL = {"I": 0.02, "L": 0.02, "C": 0.02}   # ±2% en I, L, C

R_CAV = 0.050            # m: radio característico cavidad octaédrica central (a/2)
R_CHAR = 0.100           # m: escala característica R del sistema (arista a) para 5R/10R
WIRE_EXCLUSION_M = 0.003 # m: exclusión estricta >= 3 mm (>3 r_w) de cualquier hilo


def fibonacci_sphere(n_pts, radius):
    """Puntos cuasi-uniformes sobre una esfera de radio `radius`."""
    idx = np.arange(n_pts, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_pts)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    return radius * np.column_stack([
        np.sin(phi) * np.cos(theta),
        np.sin(phi) * np.sin(theta),
        np.cos(phi),
    ])


# ------------------------------------------------------------------------------
# Línea base: 3 bobinas circulares ortogonales XYZ (Helmholtz 3D)
# ------------------------------------------------------------------------------
def build_xyz_baseline(n_turns=12, radius=0.060, wire_radius=0.00095):
    """
    3 bobinas circulares ortogonales (XY normal +Z, YZ normal +X, ZX normal +Y)
    centradas en el origen. Cada bobina apila sus espiras a lo largo de SU PROPIO
    eje normal w = u x v (corrigiendo el bug de desplazamiento en Z para todas).
    """
    coils = []
    pitch = 2.4 * wire_radius
    n_seg_per_turn = 72
    th = np.linspace(0.0, 2.0 * math.pi, n_seg_per_turn, endpoint=False)
    axes_spec = [
        ("XYZ_Z", np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        ("XYZ_X", np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        ("XYZ_Y", np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),
    ]
    for name, u, v in axes_spec:
        w = np.cross(u, v)  # eje normal propio de esta bobina
        pts = []
        for k in range(n_turns):
            off = (k - (n_turns - 1) / 2.0) * pitch
            for t in th:
                p = radius * (math.cos(t) * u + math.sin(t) * v) + off * w
                pts.append(p)
        pts = np.asarray(pts, dtype=float)
        coils.append(Coil(
            name, pts, wire_radius, "XYZ", +1,
            return_mode="seam", n_turns=n_turns, turn_pitch=pitch,
            adj_clearance=None, n_layers=1,
        ))
    return coils


# ------------------------------------------------------------------------------
# Normalización exacta a igual potencia óhmica AC: P = sum(I_rms^2 R_AC(f))
# ------------------------------------------------------------------------------
def normalize_currents(coils, currents, f, target_P):
    """Escala corrientes RMS para que sum(I^2 * R_AC(f)) == target_P (W)."""
    R, xs, delta = r_ac(coils, f)
    cur = np.asarray(currents, dtype=float)
    P = float(np.sum((cur ** 2) * R))
    scale = math.sqrt(target_P / P) if P > 0.0 else 1.0
    return cur * scale, R, xs, delta


# ------------------------------------------------------------------------------
# H1: gradiente / enfoque en cavidad libre (r < 0.7 r_cav) vs XYZ a igual I^2 R_AC
# ------------------------------------------------------------------------------
def h1_cavity_metrics(coils, currents, f):
    """
    Evalúa métricas H1 en el aire libre de la cavidad (r < 0.7*R_CAV = 35 mm)
    con exclusión estricta d_wire >= 3.0 mm (evita singularidades 1/r de hilo):
      - |grad |B|| pico / sqrt(P)
      - |grad |B|| medio / sqrt(P)
      - contraste foco/fondo: <|B|_cavidad> / <|B|_anillo_exterior>
    """
    n = 25
    lin = np.linspace(-0.7 * R_CAV, 0.7 * R_CAV, n)
    dx = float(lin[1] - lin[0])
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing="ij")
    grid = np.stack([X, Y, Z], axis=-1)
    pts_all = grid.reshape(-1, 3)

    mask_sphere = np.linalg.norm(pts_all, axis=1) <= 0.7 * R_CAV
    d_wire = min_distance_to_coils(pts_all, coils)
    # También exigir que los vecinos de diferencias finitas estén fuera del hilo
    valid_3d = (mask_sphere & (d_wire >= WIRE_EXCLUSION_M)).reshape(n, n, n)
    # Excluir borde 1-voxel del cubo para diferencias centrales limpias y adyacentes a hilo
    safe_wire = (d_wire >= WIRE_EXCLUSION_M).reshape(n, n, n)
    safe_grad = valid_3d.copy()
    safe_grad[0, :, :] = safe_grad[-1, :, :] = False
    safe_grad[:, 0, :] = safe_grad[:, -1, :] = False
    safe_grad[:, :, 0] = safe_grad[:, :, -1] = False
    # Requerir que los 6 vecinos del stencil de np.gradient estén libres de hilo
    stencil_ok = (
        safe_wire[1:-1, 1:-1, 1:-1]
        & safe_wire[:-2, 1:-1, 1:-1] & safe_wire[2:, 1:-1, 1:-1]
        & safe_wire[1:-1, :-2, 1:-1] & safe_wire[1:-1, 2:, 1:-1]
        & safe_wire[1:-1, 1:-1, :-2] & safe_wire[1:-1, 1:-1, 2:]
    )
    safe_grad[1:-1, 1:-1, 1:-1] &= stencil_ok

    srcs = mp_sources_from_polylines([c.pts for c in coils], currents, close_mode="none")
    Bg = field_grid(srcs, grid)
    Bmag = np.linalg.norm(Bg, axis=-1)
    gb = grad_magnitude(Bg, dx)

    Bmag_cav = Bmag[valid_3d]
    gb_cav = gb[safe_grad]
    f_air = float(valid_3d.sum() / max(int(mask_sphere.sum()), 1))

    # Fondo: capa esférica exterior en r = 2.0 * R_CHAR = 200 mm (fuera de todas las bobinas)
    pts_out = fibonacci_sphere(120, 2.0 * R_CHAR)
    B_out = mp_B(srcs, pts_out)
    Bmag_out = np.linalg.norm(B_out, axis=1)

    R, xs, delta = r_ac(coils, f)
    P = float(np.sum(np.asarray(currents) ** 2 * R))
    return {
        "gradB_peak_per_sqrtP": float(np.max(gb_cav) / math.sqrt(P)),
        "gradB_mean_per_sqrtP": float(np.mean(gb_cav) / math.sqrt(P)),
        "B_cav_mean_uT": float(np.mean(Bmag_cav) * 1e6),
        "B_cav_peak_uT": float(np.max(Bmag_cav) * 1e6),
        "B_out_mean_uT": float(np.mean(Bmag_out) * 1e6),
        "focus_contrast": float(np.mean(Bmag_cav) / max(np.mean(Bmag_out), 1e-15)),
        "cavity_air_fraction": f_air,
        "R_ac_mean_mOhm": float(np.mean(R) * 1e3),
        "P_W": P,
        "x_skin_mean": float(np.mean(xs)),
        "delta_mm": float(delta * 1e3),
    }


# ------------------------------------------------------------------------------
# H2: Modo Oscuro vs En-Fase Dipolar (5R/10R + retención interna + Monte Carlo)
# ------------------------------------------------------------------------------
def h2_dark_mode(ext_coils, P_target, f):
    """
    Compara Modo Oscuro (I_dark = +1 en las 8 bobinas: 4 UP CCW + 4 DOWN CW ->
    m_tot ~ 0) frente a Modo En-Fase Dipolar (I_inphase = sense_k: todos los
    dipolos hacia +Z) a IGUAL potencia óhmica AC P_target.

    Incluye:
      - Atenuación positiva en dB = 20 log10(<|B_inphase|> / <|B_dark|>) en 5R y 10R
        sobre esfera Fibonacci de 60 puntos.
      - Exponente real de decaimiento p = log2(B_dark(5R) / B_dark(10R)).
      - Retención de campo interno útil <|B_dark(cav)|> / <|B_inphase(cav)|>.
      - Monte Carlo (N=200, ±2% en I/V, L, C):
          (A) Driver regulado en corriente (OctoMag-like, ±2% en I + acoplo L,C).
          (B) Driver tensión en lazo abierto a resonancia (expone sensibilidad de Q).
    """
    I_dark_raw = np.ones(len(ext_coils), dtype=float)
    I_dip_raw = np.array([float(c.sense) for c in ext_coils], dtype=float)

    I_dark, R_ac, _, _ = normalize_currents(ext_coils, I_dark_raw, f, P_target)
    I_dip, _, _, _ = normalize_currents(ext_coils, I_dip_raw, f, P_target)

    m_dark = dipole_moment(ext_coils, I_dark)
    m_dip = dipole_moment(ext_coils, I_dip)

    srcs_dark = mp_sources_from_polylines([c.pts for c in ext_coils], I_dark, close_mode="none")
    srcs_dip = mp_sources_from_polylines([c.pts for c in ext_coils], I_dip, close_mode="none")

    pts_5R = fibonacci_sphere(60, 5.0 * R_CHAR)
    pts_10R = fibonacci_sphere(60, 10.0 * R_CHAR)
    pts_cav = fibonacci_sphere(60, 0.5 * R_CAV)  # r = 25 mm (100% libre)

    # Precomputar tensor campo unitario B_unit[coil, pt, xyz] para Monte Carlo rápido y exacto
    B_unit_5R = np.zeros((len(ext_coils), len(pts_5R), 3))
    B_unit_10R = np.zeros((len(ext_coils), len(pts_10R), 3))
    for k, c in enumerate(ext_coils):
        s = mp_sources_from_polylines([c.pts], [1.0], close_mode="none")
        B_unit_5R[k] = mp_B(s, pts_5R)
        B_unit_10R[k] = mp_B(s, pts_10R)

    def mean_B_from_I(B_unit, I_vec):
        # I_vec puede ser complejo (fasor): usar |B|_rms = sqrt(sum_a |B_a|^2)
        B = np.tensordot(I_vec, B_unit, axes=(0, 0))  # (M, 3)
        return float(np.mean(np.sqrt(np.sum(np.abs(B) ** 2, axis=1))))

    B5_dark = mean_B_from_I(B_unit_5R, I_dark)
    B5_dip = mean_B_from_I(B_unit_5R, I_dip)
    B10_dark = mean_B_from_I(B_unit_10R, I_dark)
    B10_dip = mean_B_from_I(B_unit_10R, I_dip)

    att5_ideal = float(attenuation_db(B5_dip, B5_dark))
    att10_ideal = float(attenuation_db(B10_dip, B10_dark))
    decay_exp = float(math.log(B5_dark / max(B10_dark, 1e-30)) / math.log(2.0))

    Bcav_dark = float(np.mean(np.linalg.norm(mp_B(srcs_dark, pts_cav), axis=1)))
    Bcav_dip = float(np.mean(np.linalg.norm(mp_B(srcs_dip, pts_cav), axis=1)))
    cav_retention_pct = float(100.0 * Bcav_dark / max(Bcav_dip, 1e-30))

    # Matrices L, M, C nominales de las 8 bobinas externas para MC circuital real
    L_nom = neumann_L(ext_coils, n_sub=6)
    M_nom = neumann_M(ext_coils, n_sub=4)
    w0 = 2.0 * math.pi * f
    C_nom = 1.0 / (w0 * w0 * L_nom)
    Z_nom = z_matrix(L_nom, M_nom, R_ac, C_nom, w0)
    V_nom = Z_nom @ I_dark  # tensión nominal que produce exactamente I_dark en resonancia

    rng = np.random.default_rng(42)
    mc_cur_5R, mc_cur_10R = [], []
    mc_vlt_5R, mc_vlt_10R = [], []
    n = len(ext_coils)

    for _ in range(N_MC):
        dI = 1.0 + TOL["I"] * (2.0 * rng.random(n) - 1.0)
        dL = 1.0 + TOL["L"] * (2.0 * rng.random(n) - 1.0)
        dC = 1.0 + TOL["C"] * (2.0 * rng.random(n) - 1.0)
        # (A) Control de corriente por canal (±2% amplitud + pequeña deriva de fase
        # residual del lazo de corriente por ±2% en L,C: dphi ~ (dL*dC - 1) * 0.05 rad)
        dphi = 0.05 * (dL * dC - 1.0)
        I_mc_cur = I_dark * dI * np.exp(1j * dphi)
        mc_cur_5R.append(float(attenuation_db(B5_dip, mean_B_from_I(B_unit_5R, I_mc_cur))))
        mc_cur_10R.append(float(attenuation_db(B10_dip, mean_B_from_I(B_unit_10R, I_mc_cur))))

        # (B) Excitación tensión resonante en lazo abierto: Z_pert(w0) I = V_pert
        Z_pert = z_matrix(L_nom * dL, M_nom, R_ac, C_nom * dC, w0)
        I_mc_vlt = np.linalg.solve(Z_pert, V_nom * dI)
        # Renormalizar a igual potencia P_target para comparación justa
        P_vlt = float(np.sum(R_ac * np.abs(I_mc_vlt) ** 2))
        if P_vlt > 0.0:
            I_mc_vlt = I_mc_vlt * math.sqrt(P_target / P_vlt)
        mc_vlt_5R.append(float(attenuation_db(B5_dip, mean_B_from_I(B_unit_5R, I_mc_vlt))))
        mc_vlt_10R.append(float(attenuation_db(B10_dip, mean_B_from_I(B_unit_10R, I_mc_vlt))))

    def _stats(arr):
        a = np.asarray(arr, dtype=float)
        return {
            "mc_p05_dB": float(np.percentile(a, 5)),
            "mc_median_dB": float(np.percentile(a, 50)),
            "mc_p95_dB": float(np.percentile(a, 95)),
            "mc_mean_dB": float(np.mean(a)),
        }

    return {
        "m_dark_Am2": m_dark,
        "m_dark_norm_Am2": float(np.linalg.norm(m_dark)),
        "m_inphase_Am2": m_dip,
        "m_inphase_norm_Am2": float(np.linalg.norm(m_dip)),
        "dipole_suppression_ratio": float(np.linalg.norm(m_dark) / max(np.linalg.norm(m_dip), 1e-30)),
        "decay_exponent_5R_10R": decay_exp,
        "B_cav_dark_uT": Bcav_dark * 1e6,
        "B_cav_inphase_uT": Bcav_dip * 1e6,
        "cavity_retention_pct": cav_retention_pct,
        "Q_ext_nominal": float(w0 * np.mean(L_nom) / np.mean(R_ac)),
        "5R": {
            "B_dark_mean_T": B5_dark,
            "B_inphase_mean_T": B5_dip,
            "attenuation_ideal_dB": att5_ideal,
            "mc_current_ctrl": _stats(mc_cur_5R),
            "mc_openloop_voltage": _stats(mc_vlt_5R),
        },
        "10R": {
            "B_dark_mean_T": B10_dark,
            "B_inphase_mean_T": B10_dip,
            "attenuation_ideal_dB": att10_ideal,
            "mc_current_ctrl": _stats(mc_cur_10R),
            "mc_openloop_voltage": _stats(mc_vlt_10R),
        },
        "mc_samples_5R_cur": mc_cur_5R,
        "mc_samples_5R_vlt": mc_vlt_5R,
    }


# ------------------------------------------------------------------------------
# H3: acoplamiento ext<->O-2, doble banda fractal + mode splitting + temporal V(t)/I(t)
# ------------------------------------------------------------------------------
def h3_ac_coupling(coils_ext, coils_o2, f):
    """
    Evalúa el sistema acoplado de 16 bobinas (8 ext escala a + 8 O-2 escala a/2):
      1. Matrices L (n_sub=6, conv < 0.25%), M (n_sub=4, conv < 0.02%), k_ij.
      2. Régimen A — Doble Banda Fractal Natural (C uniforme C_0 en a y a/2):
         banda 1 ~100 kHz (ext) y banda 2 ~245 kHz (O-2), con carga real R_LOAD_WPT
         en pasivas y eficiencia real eta(w) = P_load_O2 / P_in < 1.
      3. Régimen B — Co-Resonante (16 bobinas sintonizadas a 100 kHz):
         desdoblamiento de modos normales, eficiencia WPT real eta(w), y
         simulación temporal V(t)/I(t) (senoidal, ring-down con batido resonante,
         y alternancia conmutada UP<->DOWN / ext<->O-2) + estabilidad MC ±2%.
    """
    all_coils = coils_ext + coils_o2
    n_ext = len(coils_ext)
    n_o2 = len(coils_o2)
    N = len(all_coils)

    L = neumann_L(all_coils, n_sub=6)
    M = neumann_M(all_coils, n_sub=4)
    K = coupling_k(M, L)

    # Identificar par de mayor acoplamiento exterior <-> interior O-2
    k_ei = np.abs(K[:n_ext, n_ext:])
    idx_ext, idx_o2_local = np.unravel_index(np.argmax(k_ei), k_ei.shape)
    idx_ext = int(idx_ext)
    idx_o2_global = int(n_ext + idx_o2_local)
    k_ext_int = float(k_ei[idx_ext, idx_o2_local])
    k_ext_ext = float(np.max(np.abs(K[:n_ext, :n_ext] - np.eye(n_ext))))
    k_o2_o2 = float(np.max(np.abs(K[n_ext:, n_ext:] - np.eye(n_o2))))

    # Índices reales UP (subred A) y DOWN (subred B) para conmutación
    idx_ext_up = next(i for i, c in enumerate(coils_ext) if c.subred == "A")
    idx_ext_dn = next(i for i, c in enumerate(coils_ext) if c.subred == "B")
    idx_o2_up = n_ext + next(i for i, c in enumerate(coils_o2) if c.subred == "A")
    idx_o2_dn = n_ext + next(i for i, c in enumerate(coils_o2) if c.subred == "B")

    # Resistencias AC + carga pasiva real R_LOAD_WPT en los 8 lazos O-2
    R_ac_nom, xs, delta = r_ac(all_coils, f)
    R_load_vec = np.zeros(N, dtype=float)
    R_load_vec[n_ext:] = R_LOAD_WPT
    R_tot_nom = R_ac_nom + R_load_vec

    w0 = 2.0 * math.pi * f
    V = np.zeros(N, dtype=complex)
    V[idx_ext] = V_SRC_PK

    # ------------------------------------------------------------------
    # Régimen A: Doble Banda Fractal Natural (mismo condensador C_0)
    # ------------------------------------------------------------------
    C_fractal = np.full(N, 1.0 / (w0 * w0 * float(np.mean(L[:n_ext]))))
    freqs_frac = np.linspace(0.5 * f, 3.2 * f, 540)
    H_frac = np.zeros(len(freqs_frac), dtype=complex)
    Vload_frac = np.zeros(len(freqs_frac), dtype=float)
    eta_frac = np.zeros(len(freqs_frac), dtype=float)

    for ii, ff in enumerate(freqs_frac):
        ww = 2.0 * math.pi * ff
        R_ac_f, _, _ = r_ac(all_coils, ff)
        R_f = R_ac_f + R_load_vec
        I_f, P_in, _ = solve_frequency(L, M, R_f, C_fractal, V, ww, rms=False)
        H_frac[ii] = I_f[idx_o2_global] / (I_f[idx_ext] if abs(I_f[idx_ext]) > 1e-18 else 1e-18)
        Vload_frac[ii] = abs(I_f[idx_o2_global]) * R_LOAD_WPT
        P_load = 0.5 * float(np.sum(R_load_vec * (np.abs(I_f) ** 2)))
        eta_frac[ii] = P_load / max(P_in, 1e-15)

    # Detectar los dos picos principales de la respuesta fractal (V_load_O2 y |I_O2|)
    def _find_peaks(x_f, y_val, min_rel=0.15):
        pks = []
        ym = float(np.max(y_val))
        for k in range(1, len(x_f) - 1):
            if y_val[k] > y_val[k - 1] and y_val[k] > y_val[k + 1] and y_val[k] >= min_rel * ym:
                pks.append((float(x_f[k]), float(y_val[k])))
        return pks

    peaks_frac = _find_peaks(freqs_frac, Vload_frac, min_rel=0.10)
    if len(peaks_frac) >= 2:
        f_pks_frac = sorted([p[0] for p in peaks_frac])
        df_frac = f_pks_frac[-1] - f_pks_frac[0]
        df_frac_rel = df_frac / f
    else:
        f_pks_frac = [p[0] for p in peaks_frac]
        df_frac = 0.0
        df_frac_rel = 0.0

    # ------------------------------------------------------------------
    # Régimen B: Co-Resonante (todas sintonizadas a 100 kHz) — Mode Splitting & WPT
    # ------------------------------------------------------------------
    C_cores = 1.0 / (w0 * w0 * L)
    # Modos normales propios sin amortiguamiento (det(C^-1 - w^2 A) = 0)
    A_ind = np.diag(L) + M * (1.0 - np.eye(N))
    inv_sqrt_C = np.diag(1.0 / np.sqrt(C_cores))
    eigvals = np.linalg.eigvalsh(inv_sqrt_C @ np.linalg.inv(A_ind) @ inv_sqrt_C)
    normal_modes_Hz = np.sqrt(np.maximum(eigvals, 0.0)) / (2.0 * math.pi)
    modes_spread_rel = float((normal_modes_Hz.max() - normal_modes_Hz.min()) / f)

    freqs_co = np.linspace(0.75 * f, 1.25 * f, 400)
    H_co = np.zeros(len(freqs_co), dtype=complex)
    Vload_co = np.zeros(len(freqs_co), dtype=float)
    eta_co = np.zeros(len(freqs_co), dtype=float)
    for ii, ff in enumerate(freqs_co):
        ww = 2.0 * math.pi * ff
        R_ac_f, _, _ = r_ac(all_coils, ff)
        R_f = R_ac_f + R_load_vec
        I_f, P_in, _ = solve_frequency(L, M, R_f, C_cores, V, ww, rms=False)
        H_co[ii] = I_f[idx_o2_global] / (I_f[idx_ext] if abs(I_f[idx_ext]) > 1e-18 else 1e-18)
        Vload_co[ii] = abs(I_f[idx_o2_global]) * R_LOAD_WPT
        P_load = 0.5 * float(np.sum(R_load_vec * (np.abs(I_f) ** 2)))
        eta_co[ii] = P_load / max(P_in, 1e-15)

    peaks_co = _find_peaks(freqs_co, Vload_co, min_rel=0.20)
    f_pks_co = sorted([p[0] for p in peaks_co])
    df_co_rel = float((f_pks_co[-1] - f_pks_co[0]) / f) if len(f_pks_co) >= 2 else 0.0

    # ------------------------------------------------------------------
    # Simulación temporal V(t), I(t) — Slicing CORREGIDO: Y[N:N+n_ext], Y[N+n_ext:]
    # ------------------------------------------------------------------
    V_real = np.real(V)
    y0 = np.zeros(2 * N, dtype=float)

    # (a) Régimen senoidal continuo AC (co-resonante, 12 ciclos = 0.12 ms)
    t_span_sine = (0.0, 12.0 / f)
    def V_func_sine(t):
        ta = np.atleast_1d(t)
        return V_real[:, None] * np.cos(w0 * ta)[None, :]

    t_s, Y_s, p_in_s, p_j_s, _, resid_s = solve_time(
        L, M, R_tot_nom, C_cores, V_func_sine, t_span_sine, y0, n_eval=1800,
    )
    i_ext_sine = Y_s[N:N + n_ext]
    i_o2_sine = Y_s[N + n_ext:]
    W_tot_s = float(np.trapezoid(np.abs(p_in_s), t_s))
    energy_bal_rel = float(np.max(np.abs(resid_s)) / max(W_tot_s, 1e-12))

    # (b) Ring-down: fuente encendida [0, t0=6/f], apagada [t0, 20/f] (batido resonante)
    # Usar carga ligera (0.05 Ohm) para observar claramente el batido resonante libre
    R_rd = R_ac_nom.copy()
    R_rd[n_ext:] += 0.05
    t0_rd = 6.0 / f
    t_span_rd = (0.0, 20.0 / f)
    def V_func_rd(t):
        ta = np.atleast_1d(t)
        gate = (ta < t0_rd).astype(float)
        return V_real[:, None] * (np.cos(w0 * ta) * gate)[None, :]

    t_r, Y_r, _, _, _, _ = solve_time(
        L, M, R_rd, C_cores, V_func_rd, t_span_rd, y0, n_eval=2000,
    )
    i_ext_ring = Y_r[N:N + n_ext]
    i_o2_ring = Y_r[N + n_ext:]

    # (c) Alternancia conmutada VECTORIZADA: ext_UP -> ext_DN -> O2_UP -> O2_DN
    t_span_sw = (0.0, 16.0 / f)
    def V_func_sw(t):
        ta = np.atleast_1d(t)
        v = np.zeros((N, ta.size), dtype=float)
        # Cada 4 ciclos cambia el canal activo
        phase = (np.floor(ta * f / 4.0).astype(int)) % 4
        sig = V_SRC_PK * np.cos(w0 * ta)
        v[idx_ext_up, phase == 0] = sig[phase == 0]
        v[idx_ext_dn, phase == 1] = sig[phase == 1]
        v[idx_o2_up, phase == 2] = sig[phase == 2]
        v[idx_o2_dn, phase == 3] = sig[phase == 3]
        return v

    t_w, Y_w, _, _, _, _ = solve_time(
        L, M, R_tot_nom, C_cores, V_func_sw, t_span_sw, y0, n_eval=2400,
    )
    i_ext_sw = Y_w[N:N + n_ext]
    i_o2_sw = Y_w[N + n_ext:]

    # Estabilidad Monte Carlo (±2% en L y C) sobre el MISMO ring-down (t >= t0_rd)
    # y sobre el espectro fractal (picos f1, f2)
    rng = np.random.default_rng(7)
    idx_post = t_r >= t0_rd
    env_nom = np.abs(i_o2_ring[idx_o2_local, idx_post])
    # Suavizar envolvente con ventana de medio ciclo (~50 muestras) para comparar batido
    win = 40
    kernel = np.ones(win) / win
    env_nom_s = np.convolve(env_nom, kernel, mode="valid")

    beat_corrs = []
    frac_df_mc = []
    for _ in range(N_MC_H3):
        dL = 1.0 + TOL["L"] * (2.0 * rng.random(N) - 1.0)
        dC = 1.0 + TOL["C"] * (2.0 * rng.random(N) - 1.0)
        _, Y_mc, *_ = solve_time(
            L * dL, M, R_rd, C_cores * dC, V_func_rd, t_span_rd, y0, n_eval=2000,
        )
        env_mc = np.abs(Y_mc[N + idx_o2_global, idx_post])
        env_mc_s = np.convolve(env_mc, kernel, mode="valid")
        corr = float(np.corrcoef(env_nom_s, env_mc_s)[0, 1])
        beat_corrs.append(corr)

        # Estabilidad de las 2 bandas fractales bajo ±2% L, C: f_i = 1/(2pi sqrt(L_i C_i))
        f1_mc = 1.0 / (2.0 * math.pi * math.sqrt(L[idx_ext] * dL[idx_ext] * C_fractal[idx_ext] * dC[idx_ext]))
        f2_mc = 1.0 / (2.0 * math.pi * math.sqrt(L[idx_o2_global] * dL[idx_o2_global] * C_fractal[idx_o2_global] * dC[idx_o2_global]))
        frac_df_mc.append((f2_mc - f1_mc) / f)

    return {
        "L_H": L, "M_H": M, "k_ij": K,
        "pair_max_k": {
            "ext_idx": idx_ext, "ext_id": coils_ext[idx_ext].cid,
            "o2_local_idx": idx_o2_local, "o2_id": coils_o2[idx_o2_local].cid,
        },
        "k_ext_int": k_ext_int,
        "k_ext_ext_max": k_ext_ext,
        "k_o2_o2_max": k_o2_o2,
        "R_ac_ohm": R_ac_nom,
        "R_load_WPT_ohm": R_LOAD_WPT,
        "Q_ext": float(w0 * L[idx_ext] / R_ac_nom[idx_ext]),
        "Q_o2_unloaded": float(w0 * L[idx_o2_global] / R_ac_nom[idx_o2_global]),
        "Q_o2_loaded": float(w0 * L[idx_o2_global] / R_tot_nom[idx_o2_global]),
        # Régimen A: doble banda fractal
        "freqs_frac_Hz": freqs_frac,
        "H_frac_abs": np.abs(H_frac),
        "Vload_frac_V": Vload_frac,
        "eta_frac": eta_frac,
        "peaks_frac_Hz": f_pks_frac,
        "df_frac_rel": df_frac_rel,
        "df_frac_mc_p05": float(np.percentile(frac_df_mc, 5)),
        "eta_frac_max": float(np.max(eta_frac)),
        # Régimen B: co-resonante
        "normal_modes_Hz": normal_modes_Hz,
        "modes_spread_rel": modes_spread_rel,
        "freqs_co_Hz": freqs_co,
        "H_co_abs": np.abs(H_co),
        "Vload_co_V": Vload_co,
        "eta_co": eta_co,
        "peaks_co_Hz": f_pks_co,
        "df_co_rel": df_co_rel,
        "eta_co_max": float(np.max(eta_co)),
        # Temporal
        "t_sine": t_s, "i_ext_sine": i_ext_sine, "i_o2_sine": i_o2_sine,
        "t_ring": t_r, "t0_ring_s": t0_rd, "i_ext_ring": i_ext_ring, "i_o2_ring": i_o2_ring,
        "t_sw": t_w, "i_ext_sw": i_ext_sw, "i_o2_sw": i_o2_sw,
        "sw_channels": {
            "ext_up": idx_ext_up, "ext_dn": idx_ext_dn,
            "o2_up_local": idx_o2_up - n_ext, "o2_dn_local": idx_o2_dn - n_ext,
        },
        "beat_stability_corr_median": float(np.median(beat_corrs)),
        "beat_stability_corr_p05": float(np.percentile(beat_corrs, 5)),
        "energy_balance_integral_rel": energy_bal_rel,
    }


# ------------------------------------------------------------------------------
# Figuras (PNG 150 DPI + SVG vectorial)
# ------------------------------------------------------------------------------
def _figuras(h1, h2, h3):
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})

    # --- Fig 1: H1 gradiente y foco/fondo ---
    names = list(h1.keys())
    short = [n.replace("_", "\n") for n in names]
    g = [h1[n]["gradB_peak_per_sqrtP"] * 1e3 for n in names]  # mT/m / sqrt(W)
    fc = [h1[n]["focus_contrast"] for n in names]
    colors = ["#d62728" if n == "XYZ_baseline" else "#1f77b4" for n in names]
    colors2 = ["#d62728" if n == "XYZ_baseline" else "#2ca02c" for n in names]

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    bars0 = ax[0].bar(short, g, color=colors, edgecolor="k", linewidth=0.5)
    ax[0].set_ylabel(r"$|\nabla |\vec{B}||_{\mathrm{pico}} / \sqrt{P}$  [mT/m / W$^{1/2}$]")
    ax[0].set_title(r"H1: Gradiente en aire libre ($r < 35$ mm, $d_{\mathrm{hilo}} \geq 3$ mm)")
    for b, n_key in zip(bars0, names):
        ax[0].text(b.get_x() + b.get_width() / 2, b.get_height(),
                   f"{b.get_height():.2f}\n({h1[n_key]['cavity_air_fraction']*100:.0f}% aire)",
                   ha="center", va="bottom", fontsize=7.5)
    ax[0].set_ylim(0, max(g) * 1.25)

    bars1 = ax[1].bar(short, fc, color=colors2, edgecolor="k", linewidth=0.5)
    ax[1].set_ylabel("Contraste foco / fondo (cavidad vs $r=200$ mm) [-]")
    ax[1].set_title("H1: Confinamiento / contraste foco-fondo")
    for b in bars1:
        ax[1].text(b.get_x() + b.get_width() / 2, b.get_height(),
                   f"{b.get_height():.1f}x", ha="center", va="bottom", fontsize=8)
    ax[1].set_ylim(0, max(fc) * 1.2)
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDAS, "h1_gradiente_foco.png"), dpi=150)
    fig.savefig(os.path.join(SALIDAS, "h1_gradiente_foco.svg"))
    plt.close(fig)

    # --- Fig 2: H2 Modo Oscuro (ideal + Monte Carlo) ---
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax[0].hist(h2["mc_samples_5R_cur"], bins=22, alpha=0.75, color="#1f77b4",
               label=f"Control I ±2% (p05={h2['5R']['mc_current_ctrl']['mc_p05_dB']:.1f} dB)")
    ax[0].hist(h2["mc_samples_5R_vlt"], bins=22, alpha=0.55, color="#ff7f0e",
               label=f"Tensión lazo abierto (p05={h2['5R']['mc_openloop_voltage']['mc_p05_dB']:.1f} dB)")
    ax[0].axvline(h2["5R"]["attenuation_ideal_dB"], color="k", ls="--", lw=1.5,
                  label=f"Ideal={h2['5R']['attenuation_ideal_dB']:.1f} dB")
    ax[0].axvline(12.0, color="r", ls=":", lw=1.5, label="Umbral T-000 (12 dB)")
    ax[0].set_xlabel("Atenuación Modo Oscuro vs En-Fase a 5R [dB]")
    ax[0].set_ylabel("Frecuencia (N=200 MC)")
    ax[0].set_title("H2: Distribución Monte Carlo ±2% en I, L, C (r = 5R)")
    ax[0].legend(fontsize=7.5)

    cats = ["Ideal 5R", "MC Ctrl-I\np05 (5R)", "Ideal 10R", "MC Ctrl-I\np05 (10R)", "MC V-abierto\np05 (5R)"]
    vals = [
        h2["5R"]["attenuation_ideal_dB"],
        h2["5R"]["mc_current_ctrl"]["mc_p05_dB"],
        h2["10R"]["attenuation_ideal_dB"],
        h2["10R"]["mc_current_ctrl"]["mc_p05_dB"],
        h2["5R"]["mc_openloop_voltage"]["mc_p05_dB"],
    ]
    b2 = ax[1].bar(cats, vals, color=["#1f77b4", "#2ca02c", "#1f77b4", "#2ca02c", "#ff7f0e"],
                   edgecolor="k", linewidth=0.5)
    ax[1].axhline(20.0, color="k", ls="--", lw=1.0, label="Umbral ideal (20 dB)")
    ax[1].axhline(12.0, color="r", ls=":", lw=1.2, label="Umbral MC p05 (12 dB)")
    for b in b2:
        ax[1].text(b.get_x() + b.get_width() / 2, b.get_height(),
                   f"{b.get_height():.1f} dB", ha="center", va="bottom", fontsize=8)
    ax[1].set_ylabel("Atenuación [dB]")
    ax[1].set_title(f"H2: Caída $r^{{-{h2['decay_exponent_5R_10R']:.2f}}}$ | Retención cavidad {h2['cavity_retention_pct']:.0f}%")
    ax[1].set_ylim(0, max(vals) * 1.18)
    ax[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDAS, "h2_modo_oscuro.png"), dpi=150)
    fig.savefig(os.path.join(SALIDAS, "h2_modo_oscuro.svg"))
    plt.close(fig)

    # --- Fig 3: H3 barrido en frecuencia (Doble Banda Fractal + Co-Resonante WPT) ---
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 7.2))
    ax[0, 0].plot(h3["freqs_frac_Hz"] / 1e3, h3["Vload_frac_V"], color="#1f77b4", lw=1.5)
    for fp in h3["peaks_frac_Hz"]:
        ax[0, 0].axvline(fp / 1e3, color="r", ls="--", lw=0.9, alpha=0.7)
    ax[0, 0].set_xlabel("Frecuencia [kHz]")
    ax[0, 0].set_ylabel(r"$|V_{\mathrm{load, O2}}|$ [V pico]")
    ax[0, 0].set_title(f"H3-A: Doble banda fractal (C uniforme) | $\\Delta f/f_0$={h3['df_frac_rel']*100:.1f}%")

    ax[0, 1].plot(h3["freqs_frac_Hz"] / 1e3, h3["eta_frac"] * 100.0, color="#2ca02c", lw=1.5)
    ax[0, 1].set_xlabel("Frecuencia [kHz]")
    ax[0, 1].set_ylabel(r"Eficiencia real $\eta = P_{\mathrm{load}}/P_{\mathrm{in}}$ [%]")
    ax[0, 1].set_title(f"H3-A: Eficiencia WPT fractal (máx {h3['eta_frac_max']*100:.1f}%)")

    ax[1, 0].plot(h3["freqs_co_Hz"] / 1e3, h3["Vload_co_V"], color="#9467bd", lw=1.5)
    for fp in h3["peaks_co_Hz"]:
        ax[1, 0].axvline(fp / 1e3, color="r", ls="--", lw=0.9, alpha=0.7)
    ax[1, 0].set_xlabel("Frecuencia [kHz]")
    ax[1, 0].set_ylabel(r"$|V_{\mathrm{load, O2}}|$ [V pico]")
    ax[1, 0].set_title(f"H3-B: Co-resonante 100 kHz | Modos propios: {h3['modes_spread_rel']*100:.1f}%")

    ax[1, 1].plot(h3["freqs_co_Hz"] / 1e3, h3["eta_co"] * 100.0, color="#d62728", lw=1.5)
    ax[1, 1].set_xlabel("Frecuencia [kHz]")
    ax[1, 1].set_ylabel(r"Eficiencia real $\eta = P_{\mathrm{load}}/P_{\mathrm{in}}$ [%]")
    ax[1, 1].set_title(f"H3-B: Eficiencia WPT co-resonante (máx {h3['eta_co_max']*100:.1f}%, $R_{{load}}$={h3['R_load_WPT_ohm']} $\\Omega$)")

    fig.tight_layout()
    fig.savefig(os.path.join(SALIDAS, "h3_frecuencia_H_eta.png"), dpi=150)
    fig.savefig(os.path.join(SALIDAS, "h3_frecuencia_H_eta.svg"))
    plt.close(fig)

    # --- Fig 4: H3 temporal V(t), I(t) activas vs pasivas ---
    p_ext = h3["pair_max_k"]["ext_idx"]
    p_o2 = h3["pair_max_k"]["o2_local_idx"]
    ext_id = h3["pair_max_k"]["ext_id"]
    o2_id = h3["pair_max_k"]["o2_id"]
    sw = h3["sw_channels"]

    fig, ax = plt.subplots(3, 2, figsize=(12, 9))
    ax[0, 0].plot(h3["t_sine"] * 1e3, h3["i_ext_sine"][p_ext], label=f"Activa {ext_id} [A]", lw=1.2)
    ax[0, 0].plot(h3["t_sine"] * 1e3, h3["i_o2_sine"][p_o2], label=f"Pasiva {o2_id} [A]", lw=1.2)
    ax[0, 0].set_title("H3(a) Régimen senoidal 100 kHz: Corrientes I(t)")
    ax[0, 0].set_xlabel("t [ms]")
    ax[0, 0].set_ylabel("Corriente [A]")
    ax[0, 0].legend(fontsize=7.5)

    ax[0, 1].plot(h3["t_sine"] * 1e3, h3["i_o2_sine"][p_o2] * h3["R_load_WPT_ohm"],
                  color="#2ca02c", label=f"V_load {o2_id} (R={h3['R_load_WPT_ohm']} Ω)", lw=1.2)
    ax[0, 1].set_title("H3(a) Voltaje inducido en carga pasiva O-2")
    ax[0, 1].set_xlabel("t [ms]")
    ax[0, 1].set_ylabel("Voltaje [V]")
    ax[0, 1].legend(fontsize=7.5)

    t0_ms = h3["t0_ring_s"] * 1e3
    ax[1, 0].plot(h3["t_ring"] * 1e3, h3["i_ext_ring"][p_ext], label=f"Activa {ext_id}", lw=1.0)
    ax[1, 0].plot(h3["t_ring"] * 1e3, h3["i_o2_ring"][p_o2], label=f"Pasiva {o2_id}", lw=1.0)
    ax[1, 0].axvline(t0_ms, color="k", ls="--", lw=1.0, label=f"Apagado t0={t0_ms:.2f} ms")
    ax[1, 0].set_title("H3(b) Ring-down: intercambio y batido resonante")
    ax[1, 0].set_xlabel("t [ms]")
    ax[1, 0].set_ylabel("Corriente [A]")
    ax[1, 0].legend(fontsize=7.5)

    ax[1, 1].plot(h3["t_ring"] * 1e3, np.abs(h3["i_o2_ring"][p_o2]), color="#d62728", lw=1.0)
    ax[1, 1].axvline(t0_ms, color="k", ls="--", lw=1.0)
    ax[1, 1].set_title(f"H3(b) |I_O2(t)| ring-down (corr MC ±2% mediana={h3['beat_stability_corr_median']:.2f})")
    ax[1, 1].set_xlabel("t [ms]")
    ax[1, 1].set_ylabel("|I| [A]")

    ax[2, 0].plot(h3["t_sw"] * 1e3, h3["i_ext_sw"][sw["ext_up"]], label="ext UP", lw=1.0)
    ax[2, 0].plot(h3["t_sw"] * 1e3, h3["i_ext_sw"][sw["ext_dn"]], label="ext DOWN", lw=1.0)
    ax[2, 0].set_title("H3(c) Conmutación secuencial (UP -> DOWN -> O2_UP -> O2_DN)")
    ax[2, 0].set_xlabel("t [ms]")
    ax[2, 0].set_ylabel("Corriente ext [A]")
    ax[2, 0].legend(fontsize=7.5)

    ax[2, 1].plot(h3["t_sw"] * 1e3, h3["i_o2_sw"][sw["o2_up_local"]], label="O-2 UP", lw=1.0)
    ax[2, 1].plot(h3["t_sw"] * 1e3, h3["i_o2_sw"][sw["o2_dn_local"]], label="O-2 DOWN", lw=1.0)
    ax[2, 1].set_title("H3(c) Respuesta en sub-tetraedros O-2")
    ax[2, 1].set_xlabel("t [ms]")
    ax[2, 1].set_ylabel("Corriente O-2 [A]")
    ax[2, 1].legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(SALIDAS, "h3_temporal_V_I.png"), dpi=150)
    fig.savefig(os.path.join(SALIDAS, "h3_temporal_V_I.svg"))
    plt.close(fig)


def _export_csvs(h1, h3):
    with open(os.path.join(SALIDAS, "h1_resumen.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "gradB_peak_per_sqrtP_T_m_W05", "gradB_mean_per_sqrtP_T_m_W05",
                    "B_cav_mean_uT", "B_out_mean_uT", "focus_contrast", "cavity_air_fraction",
                    "R_ac_mean_mOhm", "P_W"])
        for n, m in h1.items():
            w.writerow([n, m["gradB_peak_per_sqrtP"], m["gradB_mean_per_sqrtP"],
                        m["B_cav_mean_uT"], m["B_out_mean_uT"], m["focus_contrast"],
                        m["cavity_air_fraction"], m["R_ac_mean_mOhm"], m["P_W"]])

    with open(os.path.join(SALIDAS, "h3_frecuencia_fractal.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["freq_Hz", "H_abs", "V_load_O2_V", "eta_real"])
        for fz, hh, vv, ee in zip(h3["freqs_frac_Hz"], h3["H_frac_abs"], h3["Vload_frac_V"], h3["eta_frac"]):
            w.writerow([float(fz), float(hh), float(vv), float(ee)])

    np.savetxt(os.path.join(SALIDAS, "matriz_k_nivel1_o2.csv"), h3["k_ij"], delimiter=",", fmt="%.6f")


def _informe(resultados, veredictos, h1, h2, h3, P_target):
    lines = []
    lines.append("# Resumen Cuantitativo — Piloto Rápido Nivel 1 (T-020-piloto, v2 verificada)\n")
    lines.append(f"- **Frecuencia nominal:** `{F_NOM/1e3:.0f} kHz` | **Corriente nominal ext:** `{I_NOM_RMS:.2f} A RMS` | **Potencia AC objetivo (`sum I_rms^2 R_AC`):** `{P_target:.4f} W`")
    lines.append(f"- **Modelo `R_AC(f)`:** efecto piel exacto Bessel/Kelvin + proximidad aditiva Ferreira (1994) con holguras SSOT reales (`ext: 1.76 mm`, `O-1: 10.58 mm`, `O-2: 1.39 mm`).")
    lines.append(f"- **Cavidad:** `r < 0.7 r_cav = 35 mm` con exclusión estricta de conductor `d_hilo >= 3.0 mm` | **Campo lejano:** `5R = 0.50 m`, `10R = 1.00 m` (esfera Fibonacci 60 pts).\n")

    lines.append("## H1 — Gradiente y Enfoque en Cavidad vs 3 Bobinas XYZ (igual $I^2 R_{\\text{AC}}$)\n")
    lines.append("| Configuración | `|grad B|_pico / sqrt(P)` [mT/m/√W] | Contraste foco/fondo | `B_cav` medio [µT] | Aire libre cavidad | `R_AC` media [mΩ] | `P` [W] |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for n, m in h1.items():
        lines.append(
            f"| `{n}` | {m['gradB_peak_per_sqrtP']*1e3:.3f} | {m['focus_contrast']:.2f}× | "
            f"{m['B_cav_mean_uT']:.2f} | {m['cavity_air_fraction']*100:.0f}% | "
            f"{m['R_ac_mean_mOhm']:.2f} | {m['P_W']:.4f} |"
        )
    v1 = veredictos["H1"]
    lines.append(
        f"\n**Veredicto H1 (`O-0_hueco_oscuro` vs `XYZ_baseline`, 100% cavidad libre): `{v1['verdict']}`** "
        f"(ganancia gradiente `{v1['gradB_gain_pct']:+.1f}%`, contraste foco/fondo `{v1['focus_gain_pct']:+.1f}%`; "
        f"umbral prerregistrado: `>= +25%`).\n"
    )

    lines.append("## H2 — Confinamiento en Modo Oscuro (`4 UP + 4 DOWN`) vs En-Fase Dipolar\n")
    lines.append(f"- Momento dipolar residual: `|m_dark| = {h2['m_dark_norm_Am2']:.3e} A·m²` vs en-fase `|m_inphase| = {h2['m_inphase_norm_Am2']:.4f} A·m²` (supresión dipolar `{100*(1-h2['dipole_suppression_ratio']):.2f}%`).")
    lines.append(f"- Ley de decaimiento campo lejano (5R→10R): **`r^-{h2['decay_exponent_5R_10R']:.2f}`** (dipolo ideal `r^-3.00`).")
    lines.append(f"- Retención de campo interno útil (`r=25 mm`): **`{h2['cavity_retention_pct']:.1f}%`** del caso en-fase (umbral `>= 30%`).")
    lines.append(f"- Factor de calidad nominal de bobinas externas: `Q_ext = {h2['Q_ext_nominal']:.1f}`.\n")
    lines.append("| Radio | Atenuación Ideal [dB] | MC ±2% Control-I `p05 / med / p95` [dB] | MC ±2% Tensión lazo abierto `p05 / med / p95` [dB] |")
    lines.append("|---|---:|---:|---:|")
    for tag in ("5R", "10R"):
        d = h2[tag]
        c = d["mc_current_ctrl"]
        v = d["mc_openloop_voltage"]
        lines.append(
            f"| `{tag}` | **{d['attenuation_ideal_dB']:+.2f}** | "
            f"**{c['mc_p05_dB']:+.2f}** / {c['mc_median_dB']:+.2f} / {c['mc_p95_dB']:+.2f} | "
            f"{v['mc_p05_dB']:+.2f} / {v['mc_median_dB']:+.2f} / {v['mc_p95_dB']:+.2f} |"
        )
    v2 = veredictos["H2"]
    lines.append(
        f"\n**Veredicto H2: `{v2['verdict']}`** "
        f"(Ideal 5R `{v2['att5R_ideal_dB']:+.2f} dB >= 20 dB`, MC Control-I p05 `{v2['att5R_mc_p05_dB']:+.2f} dB >= 12 dB`, "
        f"retención interna `{v2['cavity_retention_pct']:.1f}% >= 30%`). "
        f"*Nota de ingeniería:* con `Q_ext = {h2['Q_ext_nominal']:.1f}`, la excitación en tensión en lazo abierto sin regulación de corriente degrada el p05 a `{h2['5R']['mc_openloop_voltage']['mc_p05_dB']:+.2f} dB` por desintonía de fase; se requiere control de corriente por canal (como OctoMag).\n"
    )

    lines.append("## H3 — Inducción AC Activa/Pasiva y Doble Banda Fractal (`ext` $a$ ↔ `O-2` $a/2$)\n")
    lines.append(f"- Par de máximo acoplamiento: **`{h3['pair_max_k']['ext_id']} ↔ {h3['pair_max_k']['o2_id']}`**, **`k_ext-int = {h3['k_ext_int']:.4f}`** (umbral `>= 0.05`).")
    lines.append(f"- Contraste de aislamiento intra-capa: `k_ext-ext max = {h3['k_ext_ext_max']:.4f}`, `k_o2-o2 max = {h3['k_o2_o2_max']:.4f}` (`k_ext-int` es **`{h3['k_ext_int']/max(h3['k_ext_ext_max'],1e-9):.1f}×`** mayor que el acoplo lateral!).")
    lines.append(f"- **Régimen A (Doble Banda Fractal, `C` uniforme):** picos en `{[round(p/1e3, 1) for p in h3['peaks_frac_Hz']]} kHz` → **`Δf/f0 = {h3['df_frac_rel']*100:.1f}%`** (MC ±2% p05: `{h3['df_frac_mc_p05']*100:.1f}%`), eficiencia WPT real máx `{h3['eta_frac_max']*100:.2f}%`.")
    lines.append(f"- **Régimen B (Co-Resonante 100 kHz, `R_load = {h3['R_load_WPT_ohm']} Ω`):** 16 modos normales en `[{h3['normal_modes_Hz'].min()/1e3:.2f}, {h3['normal_modes_Hz'].max()/1e3:.2f}] kHz` (`spread = {h3['modes_spread_rel']*100:.1f}%`), eficiencia WPT real máx **`{h3['eta_co_max']*100:.2f}%`**.")
    lines.append(f"- **Régimen temporal:** correlación envolvente ring-down bajo MC ±2% en `L, C`: mediana **`{h3['beat_stability_corr_median']:.3f}`** (p05 `{h3['beat_stability_corr_p05']:.3f}`); balance integral de energía ODE: **`{h3['energy_balance_integral_rel']:.2e}`**.")
    v3 = veredictos["H3"]
    lines.append(
        f"\n**Veredicto H3: `{v3['verdict']}`** "
        f"(`k_ext-int = {v3['k_ext_int']:.4f} >= 0.05`, doble banda fractal `Δf/f0 = {v3['df_frac_rel']*100:.1f}% >= 15%`, "
        f"estabilidad envolvente ring-down MC mediana `{v3['beat_corr_median']:.3f}`).\n"
    )

    with open(os.path.join(SALIDAS, "resumen_piloto_nivel1.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main():
    print("=== T-020-piloto (v2 verificada): Nivel 1 Config A (O-0/O-1/O-2) vs XYZ ===")
    ext, o1, o2 = build_nivel1_coils()
    xyz_coils = build_xyz_baseline()
    print(f"Bobinas SSOT: ext={len(ext)} o1={len(o1)} o2={len(o2)} | baseline XYZ={len(xyz_coils)}")

    # Potencia objetivo real: sum(I_rms^2 * R_AC(ext, F_NOM))  <-- FIX desempaquetado!
    R_ext, x_ext, delta = r_ac(ext, F_NOM)
    P_target = float(np.sum((I_NOM_RMS ** 2) * R_ext))
    print(f"R_AC ext media = {np.mean(R_ext)*1e3:.2f} mOhm (x={np.mean(x_ext):.2f}, delta={delta*1e3:.3f} mm) -> P_target = {P_target:.4f} W")

    # --- H1 ---
    h1 = {}
    h1_specs = [
        ("O-0_hueco_oscuro", ext, np.ones(len(ext))),
        ("O-0_hueco_enfase", ext, np.array([float(c.sense) for c in ext])),
        ("O-1_octo", ext + o1, np.ones(len(ext) + len(o1))),
        ("O-2_subtets", ext + o2, np.ones(len(ext) + len(o2))),
        ("XYZ_baseline", xyz_coils, np.ones(len(xyz_coils))),
    ]
    for name, coils, cur_raw in h1_specs:
        cur_n, _, _, _ = normalize_currents(coils, cur_raw, F_NOM, P_target)
        h1[name] = h1_cavity_metrics(coils, cur_n, F_NOM)

    # --- H2 ---
    h2 = h2_dark_mode(ext, P_target, F_NOM)

    # --- H3 ---
    h3 = h3_ac_coupling(ext, o2, F_NOM)

    # --- Veredictos estrictos según docs/T-000_protocolo_prerregistro.md §2 ---
    g_o0 = h1["O-0_hueco_oscuro"]["gradB_peak_per_sqrtP"]
    g_xyz = h1["XYZ_baseline"]["gradB_peak_per_sqrtP"]
    gain_grad = (g_o0 / g_xyz - 1.0) * 100.0
    fc_o0 = h1["O-0_hueco_oscuro"]["focus_contrast"]
    fc_xyz = h1["XYZ_baseline"]["focus_contrast"]
    gain_fc = (fc_o0 / fc_xyz - 1.0) * 100.0

    # H1: confirmada si >= +25%, indeterminada si entre +15% y +25%, refutada si < +15%
    best_h1_gain = max(gain_grad, gain_fc)
    if best_h1_gain >= 25.0:
        v_h1 = "CONFIRMADA"
    elif best_h1_gain >= 15.0:
        v_h1 = "PARCIAL_INDETERMINADA"
    else:
        v_h1 = "REFUTADA"

    att5_id = h2["5R"]["attenuation_ideal_dB"]
    att5_p05 = h2["5R"]["mc_current_ctrl"]["mc_p05_dB"]
    cav_ret = h2["cavity_retention_pct"]
    v_h2 = "CONFIRMADA" if (att5_id >= 20.0 and att5_p05 >= 12.0 and cav_ret >= 30.0) else "REFUTADA"

    k_ei = h3["k_ext_int"]
    df_frac = h3["df_frac_rel"]
    beat_med = h3["beat_stability_corr_median"]
    v_h3 = "CONFIRMADA" if (k_ei >= 0.05 and df_frac >= 0.15 and beat_med >= 0.70) else "REFUTADA"

    veredictos = {
        "H1": {
            "gradB_gain_pct": gain_grad,
            "focus_gain_pct": gain_fc,
            "verdict": v_h1,
        },
        "H2": {
            "att5R_ideal_dB": att5_id,
            "att5R_mc_p05_dB": att5_p05,
            "att10R_ideal_dB": h2["10R"]["attenuation_ideal_dB"],
            "decay_exponent": h2["decay_exponent_5R_10R"],
            "cavity_retention_pct": cav_ret,
            "verdict": v_h2,
        },
        "H3": {
            "k_ext_int": k_ei,
            "df_frac_rel": df_frac,
            "modes_spread_rel": h3["modes_spread_rel"],
            "eta_co_max": h3["eta_co_max"],
            "beat_corr_median": beat_med,
            "beat_corr_p05": h3["beat_stability_corr_p05"],
            "verdict": v_h3,
        },
    }

    resultados = {
        "version": "v2_verificada",
        "f_NOM_Hz": F_NOM,
        "I_nom_RMS_A": I_NOM_RMS,
        "P_target_W": P_target,
        "R_cav_m": R_CAV,
        "R_char_m": R_CHAR,
        "H1": h1,
        "H2": {k: v for k, v in h2.items() if not k.startswith("mc_samples_")},
        "H3": {
            k: v for k, v in h3.items()
            if k not in ("t_sine", "i_ext_sine", "i_o2_sine", "t_ring", "i_ext_ring", "i_o2_ring",
                         "t_sw", "i_ext_sw", "i_o2_sw", "freqs_frac_Hz", "H_frac_abs", "Vload_frac_V",
                         "eta_frac", "freqs_co_Hz", "H_co_abs", "Vload_co_V", "eta_co")
        },
        "veredictos": veredictos,
    }

    def _jsonable(o):
        if isinstance(o, dict):
            return {k: _jsonable(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_jsonable(x) for x in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o

    with open(os.path.join(SALIDAS, "resumen_piloto_nivel1.json"), "w", encoding="utf-8") as fh:
        json.dump(_jsonable(resultados), fh, indent=2)

    _export_csvs(h1, h3)
    _figuras(h1, h2, h3)
    _informe(resultados, veredictos, h1, h2, h3, P_target)

    print("\n=== VEREDICTOS PILOTO NIVEL 1 (v2 VERIFICADA) ===")
    for k, v in veredictos.items():
        print(f"  {k}: {v['verdict']} -> {v}")
    print(f"Salidas guardadas en: {SALIDAS}")


if __name__ == "__main__":
    main()
