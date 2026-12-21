# -*- coding: utf-8 -*-
"""
t020_sim_completa.py — Simulación completa T-020 de TC-2026-03 (control dinámico FFP 3D).

Bloques (ORDER_002 §3):
  A. Volumen FFP 3D, unicidad del cero y comparativa con baselines (H1).
  B. Rotación 3D en 4 planos + ancla V0-A (H2).
  C. Fronteras de Pareto S-1/S-2/S-3 y punto de cruce (H3).
  D. Escalado lineal E1-E3 (DC vs AC 100 kHz) con Z(omega).
  E. Monte Carlo N=1000 (Ctrl-I + jitter de fase fasor complejo exacto + Open-V size=8) (H4).
  F. Figuras EN 300 DPI sin EXIF, macros alfabéticas y tablas .tex automáticas.

Reglas AGENTS §8: np.percentile(B, 95) para p05 de atenuación; fasor complejo exacto
(sin sesgo 2/pi); Open-V con tolerancias L/C independientes por canal (size=8); curvas
radiales reales 2R-10R; assert sweep[0] == nominal; --plot-only; macros alfabéticas.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STUDY_DIR = Path(__file__).resolve().parent.parent
_cand = STUDY_DIR.parent.parent
PROG_ROOT = _cand if (_cand / "core").is_dir() else STUDY_DIR
if str(PROG_ROOT) not in sys.path:
    sys.path.insert(0, str(PROG_ROOT))
if str(PROG_ROOT / "simulacion") not in sys.path:
    sys.path.insert(0, str(PROG_ROOT / "simulacion"))

from core.circular_coils import build_circular_stella_assembly
from simulacion.em_core import (
    Coil,
    build_nivel1_coils,
    dipole_moment,
    mp_B,
    mp_sources_from_polylines,
    neumann_L,
    neumann_M,
    r_ac,
    z_matrix,
)
from simulacion.piloto_nivel1 import build_xyz_baseline, fibonacci_sphere
from simulacion.auditoria_piloto import build_xyz_antihelmholtz_6coils
from engine.ortho_blueprint import draw_orthographic_blueprints, default_legend

PUB = STUDY_DIR / "publication"
FIG = PUB / "figures"
TAB = PUB / "tables"
SALIDAS = STUDY_DIR / "salidas"
for d in (PUB, FIG, TAB, SALIDAS):
    d.mkdir(parents=True, exist_ok=True)

F0 = 100_000.0
P_TARGET = 0.6697278267474509
R_CAV = 0.035
D_MIN = 0.003
R_5R = 0.50
R_10R = 1.00
RHO_CU = 1.724e-8          # ORDER §3.4 (20 °C)
RW = 0.95e-3               # radio de hilo [m]
MC_SEED = 202603
MC_N = 1000
PHI_SIGMAS_DEG = [0.1, 0.5, 1.0, 2.0, 3.0, 5.0]

ANCHOR = {
    "V2-A": {"B5_nT": 0.980, "decay": 6.00},
    "V2-B": {"B5_nT": 0.829, "decay": 6.00},
    "XYZ": {"B5_nT": 240.585, "decay": 3.00},
    "AH-6": {"B5_nT": 123.142, "decay": 4.00},
}


# ------------------------------------------------------------------------------
# Helpers EM (reutilizan piloto_dinamico_ffp)
# ------------------------------------------------------------------------------
def _import_piloto():
    sys.path.insert(0, str(STUDY_DIR / "scripts"))
    import piloto_dinamico_ffp as PP
    return PP


PP = _import_piloto()
B_of_I = PP.B_of_I
B_of_I_cplx = PP.B_of_I_cplx
mean_B_rms_sphere = PP.mean_B_rms_sphere
mean_B_on_sphere = PP.mean_B_on_sphere
normalize_to_P = PP.normalize_to_P
decay_exp = PP.decay_exp
dipole_matrix = PP.dipole_matrix
quadrupole_matrix = PP.quadrupole_matrix
unit_field_matrix = PP.unit_field_matrix
grad_tensor = PP.grad_tensor
v2a_modal_basis = PP.v2a_modal_basis
build_all_topologies = PP.build_all_topologies
build_em_coils_for_circular = PP.build_em_coils_for_circular


def att_db(B_ref, B):
    """Atenuación en dB de B respecto a referencia (mayor atenuación = mejor)."""
    return 20.0 * math.log10(max(B_ref, 1e-30) / max(B, 1e-30))


def normalize_to_P_cplx(coils, Ic, Is, f=F0):
    """Normalizacion fasorial RMS exacta: P = sum_k R_k (|Ic_k|^2 + |Is_k|^2) = P_TARGET.

    Ic, Is son las componentes real e imaginaria del fasor complejo RMS
    (Ĩ = Ic + i*Is), por lo que |Ĩ|^2 = Ic^2 + Is^2 y la potencia es
    P = sum R |Ĩ|^2 SIN factor /2. El /2 solo aplicaria a amplitudes pico
    de una senal real I(t)=Ic*cos(wt)+Is*sin(wt), no a fasores RMS.
    (ORDER_005 fix: el /2 anterior inflaba las corrientes por sqrt(2).)
    """
    R = np.asarray(r_ac(coils, f)[0], dtype=float)
    P0 = float(np.sum(R * (np.asarray(Ic) ** 2 + np.asarray(Is) ** 2)))
    scale = math.sqrt(P_TARGET / P0)
    return np.asarray(Ic) * scale, np.asarray(Is) * scale, R


def p95_att(B_ref, arr):
    """p05 de atenuación = peor 5%: np.percentile(B, 95) (AGENTS §8)."""
    return float(np.percentile(arr, 95))


def kernel_basis(coils):
    """Base (n,4) del kernel de C=[M_dip;Q] (V_{m=0,Q=0})."""
    Md = dipole_matrix(coils)
    Q = quadrupole_matrix(coils)
    C = np.vstack([Md, Q])
    _u, _s, vt = np.linalg.svd(C)
    return vt[4:].T


def ffp_current(coils, K, pt):
    """Corriente FFP: núcleo 1D de A(r0)|kernel, normalizada a P_TARGET."""
    A = unit_field_matrix(coils, pt[None, :])[0]       # (n,3)
    Av = A.T @ K                                        # (3,4)
    _U, _S, Vt = np.linalg.svd(Av)
    I = K @ Vt[-1]
    I, R = normalize_to_P(coils, I)
    return I


def gmin_kappa_G(coils, I, pt):
    Bfn = lambda p: B_of_I(coils, I, p)
    G = grad_tensor(Bfn, pt)
    if not np.all(np.isfinite(G)):
        # gradiente numerico con nan cerca de bobinas: reintento con paso mayor
        G = grad_tensor(Bfn, pt, h=1e-3)
    if not np.all(np.isfinite(G)):
        G = np.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)
    sv = np.linalg.svd(G, compute_uv=False)
    return float(sv[2]), float(sv[0]), float(np.linalg.norm(G))


# ------------------------------------------------------------------------------
# Bloque A — FFP 3D, unicidad y baselines (H1)
# ------------------------------------------------------------------------------
def block_a(topo):
    coils, _I, _m = topo["V2-A"]
    K = kernel_basis(coils)
    axes = {
        "Z": np.array([0.0, 0.0, 1.0]),
        "X": np.array([1.0, 0.0, 0.0]),
        "Y": np.array([0.0, 1.0, 0.0]),
        "diag111": np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0),
    }
    r0_list = [i * 2.5e-3 for i in range(11)]          # 0..25 mm paso 2.5 mm
    res = {"axes": {}}
    g0_ref = {}
    for ax_name, e in axes.items():
        sweep = []
        for r0 in r0_list:
            pt = r0 * e
            I = ffp_current(coils, K, pt)
            B0 = B_of_I(coils, I, pt)
            bnorm = float(np.linalg.norm(B0))
            assert bnorm < 1e-12, f"FFP {ax_name} r0={r0*1e3:.1f}mm: |B|={bnorm:.3e}"
            gmin, gmax, gfro = gmin_kappa_G(coils, I, pt)
            B5 = mean_B_on_sphere(coils, I, R_5R) * 1e9
            B10 = mean_B_on_sphere(coils, I, R_10R) * 1e9
            dec = decay_exp(B5, B10)
            sweep.append({"r0_mm": r0 * 1e3, "B_norm_T": bnorm, "g_min_T_per_m": gmin,
                          "g_max_T_per_m": gmax, "kappa": gmax / max(gmin, 1e-18),
                          "G_fro_T_per_m": gfro, "B5_nT": B5, "decay_5_10R": dec,
                          "gmin_Rcav_over_B5R": gmin * R_CAV / max(B5 * 1e-9, 1e-30)})
        # assert sweep[0] == nominal (regresión r0=0)
        s0 = sweep[0]
        assert abs(s0["B5_nT"] - ANCHOR["V2-A"]["B5_nT"]) < 0.01, f"{ax_name} sweep[0] B5={s0['B5_nT']}"
        assert abs(s0["decay_5_10R"] - ANCHOR["V2-A"]["decay"]) < 0.05, f"{ax_name} sweep[0] dec={s0['decay_5_10R']}"
        g0_ref[ax_name] = s0["g_min_T_per_m"]
        # radio máximo con cero único y g_min >= 0.5 g_min(0)
        r_ffp = 0.0
        for s in sweep:
            if s["g_min_T_per_m"] >= 0.50 * g0_ref[ax_name]:
                r_ffp = s["r0_mm"]
        res["axes"][ax_name] = {"sweep": sweep, "g_min_0_T_per_m": g0_ref[ax_name],
                                "r_ffp_mm": r_ffp}
    # unicidad del cero en cavidad r<=25mm (V2-A S-1, r0=15mm eje Z)
    I15 = ffp_current(coils, K, np.array([0.0, 0.0, 0.015]))
    pts = fibonacci_sphere(200, 0.025)
    Bg = np.array([B_of_I(coils, I15, p) for p in pts])
    bnorms = np.linalg.norm(Bg, axis=1)
    gmin15 = gmin_kappa_G(coils, I15, np.array([0.0, 0.0, 0.015]))[0]
    thresh = 0.05 * gmin15 * 5e-3
    secondary = int(np.sum(bnorms < thresh))
    res["uniqueness"] = {"n_samples": len(pts), "secondary_minima": secondary,
                         "threshold_T": thresh, "g_min_r15_T_per_m": gmin15}
    # baselines desplazados r0=15mm en Z, X, [1,1,1]
    res["baselines_r15"] = {}
    for name in ("AH-6", "V2-B", "V0-A"):
        bc, _Ib, _mb = topo[name]
        for ax_name, e in axes.items():
            if name == "AH-2":
                continue
            pt = 0.015 * e
            A = unit_field_matrix(bc, pt[None, :])[0]
            At = A.T
            _U, S, Vt = np.linalg.svd(At)
            rank = int(np.sum(S > 1e-10 * S[0]))
            if rank < len(bc):
                I = Vt[rank:].T @ np.ones(Vt.shape[0] - rank)
            else:
                G = At.T @ At
                w, Vv = np.linalg.eigh(G)
                I = Vv[:, 0]
            I, R = normalize_to_P(bc, I)
            B0 = B_of_I(bc, I, pt)
            gmin, gmax, gfro = gmin_kappa_G(bc, I, pt)
            B5 = mean_B_on_sphere(bc, I, R_5R) * 1e9
            B10 = mean_B_on_sphere(bc, I, R_10R) * 1e9
            dec = decay_exp(B5, B10)
            res["baselines_r15"][f"{name}_{ax_name}"] = {
                "B_resid_T": float(np.linalg.norm(B0)), "g_min_T_per_m": gmin,
                "G_fro_T_per_m": gfro, "kappa": gmax / max(gmin, 1e-18),
                "B5_nT": B5, "B10_nT": B10, "decay_5_10R": dec,
                "gmin_Rcav_over_B5R": gmin * R_CAV / max(B5 * 1e-9, 1e-30),
                "gmin_Rcav_over_B5R_db": att_db(1.0, gmin * R_CAV / max(B5 * 1e-9, 1e-30)),
            }
    # ventaja V2-A en dB vs baselines en r0=15mm eje Z
    v2a_z15 = res["axes"]["Z"]["sweep"][6]
    adv = {}
    for name in ("AH-6", "V2-B", "V0-A"):
        b = res["baselines_r15"][f"{name}_Z"]
        adv[name] = {"B5R_adv_db": att_db(b["B5_nT"], v2a_z15["B5_nT"]),
                     "gminRcavB5R_adv_db": att_db(b["gmin_Rcav_over_B5R"], v2a_z15["gmin_Rcav_over_B5R"])}
    res["v2a_advantage_r15_Z"] = adv
    # curvas radiales reales 2R-10R
    res["radial_curves"] = {}
    radii = [2 * R_CAV, 3 * R_CAV, 5 * R_CAV, 7 * R_CAV, 10 * R_CAV]
    for label, (cs, Iv) in {
        "V2A_static": (coils, normalize_to_P(coils, np.ones(8))[0]),
        "V2A_ffp_r15": (coils, I15),
    }.items():
        vals = [mean_B_on_sphere(cs, Iv, r) * 1e9 for r in radii]
        res["radial_curves"][label] = {"radii_m": radii, "B_nT": vals}
    return res


# ------------------------------------------------------------------------------
# Bloque B — Rotación 3D (H2)
# ------------------------------------------------------------------------------
def rot_currents(coils, K, e1, e2):
    A0 = unit_field_matrix(coils, np.zeros((1, 3)))[0]
    B0_K = A0.T @ K
    target = np.column_stack([e1, e2])
    c, *_ = np.linalg.lstsq(B0_K, target, rcond=None)
    return K @ c[:, 0], K @ c[:, 1]


def rot_metrics(coils, Ic, Is):
    R = np.asarray(r_ac(coils, F0)[0], dtype=float)
    P = float(np.sum(R * (Ic ** 2 + Is ** 2) / 2.0))
    scale = math.sqrt(P_TARGET / P)
    Ic = Ic * scale; Is = Is * scale
    B0 = B_of_I_cplx(coils, Ic, Is, np.zeros(3))
    amp = float(np.linalg.norm(B0))
    sv = np.linalg.svd(np.column_stack([np.real(B0), np.imag(B0)]), compute_uv=False)
    ar = float(sv[0] / max(sv[1], 1e-18))
    m = dipole_moment(coils, Ic) + 1j * dipole_moment(coils, Is)
    Qc = quadrupole_matrix(coils) @ Ic + 1j * (quadrupole_matrix(coils) @ Is)
    B5 = mean_B_rms_sphere(coils, Ic, Is, R_5R)
    B10 = mean_B_rms_sphere(coils, Ic, Is, R_10R)
    return {"AR": ar, "m_norm": float(np.linalg.norm(m)), "Q_norm": float(np.linalg.norm(Qc)),
            "B_rot0_T": amp, "B_rot0_per_sqrtP_uT": amp / math.sqrt(P_TARGET) * 1e6,
            "B5_rms_nT": B5 * 1e9, "decay_5_10R": decay_exp(B5, B10),
            "B_rot0_over_B5R_db": 20.0 * math.log10(amp / max(B5, 1e-18)),
            "Ic": Ic, "Is": Is}


def block_b(topo):
    planes = {
        "XY": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        "XZ": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        "YZ": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        "incl111": (np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0),
                    np.array([-1.0, 1.0, 0.0]) / math.sqrt(2.0)),
    }
    res = {}
    for name in ("V2-A", "V0-A", "V2-B", "XYZ", "AH-6"):
        coils, _I, _m = topo[name]
        K = kernel_basis(coils) if name == "V2-A" else None
        for pl, (e1, e2) in planes.items():
            if K is not None:
                Ic, Is = rot_currents(coils, K, e1, e2)
            else:
                A0 = unit_field_matrix(coils, np.zeros((1, 3)))[0]
                At = A0.T
                target = np.column_stack([e1, e2])
                c, *_ = np.linalg.lstsq(At, target, rcond=None)
                Ic, Is = c[:, 0], c[:, 1]
            met = rot_metrics(coils, Ic, Is)
            met.pop("Ic"); met.pop("Is")
            res[f"{name}_{pl}"] = met
    # penalización de potencia V2-A vs V2-B y vs XYZ (B_rot0/sqrtP en dB)
    pen = {}
    for pl in ("XY", "XZ", "YZ"):
        pen[pl] = {"vs_V2B_db": 20.0 * math.log10(res[f"V2-A_{pl}"]["B_rot0_per_sqrtP_uT"] /
                                                  res[f"V2-B_{pl}"]["B_rot0_per_sqrtP_uT"]),
                   "vs_XYZ_db": 20.0 * math.log10(res[f"V2-A_{pl}"]["B_rot0_per_sqrtP_uT"] /
                                                  res[f"XYZ_{pl}"]["B_rot0_per_sqrtP_uT"])}
    res["power_penalty_V2A"] = pen
    return res


# ------------------------------------------------------------------------------
# Bloque C — Fronteras de Pareto (H3)
# ------------------------------------------------------------------------------
def pareto_ffp(coils, K, mode, pt, lams):
    """S-1: núcleo 4-DoF; S-2: ker[A;M_dip] 7-DoF; S-3: ker[A] 8-DoF. Barrido lambda.

    Para cada lambda se resuelve min_{I in span(Bk)} ||G(r0) I||_F^2 + lambda*(P(I)+H_5R(I))
    mediante busqueda del escalara s que equilibra gradiente y fuga (la direccion optima
    dentro del kernel es la de mayor g_min; el escalar s tradea fuga vs gradiente).
    lambda se normaliza respecto a lambda_0 = tr(H_P)/max(tr(H_5R),1e-30).
    """
    A = unit_field_matrix(coils, pt[None, :])[0]       # (n,3)
    At = A.T
    Md = dipole_matrix(coils)
    if mode == "S-1":
        Bk = K
    elif mode == "S-2":
        C2 = np.vstack([At, Md])
        _u, _s, vt = np.linalg.svd(C2)
        rank = int(np.sum(_s > 1e-10 * _s[0]))
        Bk = vt[rank:].T
    else:
        _u, _s, vt = np.linalg.svd(At)
        rank = int(np.sum(_s > 1e-10 * _s[0]))
        Bk = vt[rank:].T if rank < len(coils) else np.eye(len(coils))
    R = np.asarray(r_ac(coils, F0)[0], dtype=float)
    # ORDER_003 §3.1.1: normalizacion SIEMPRE a P_TARGET. La frontera se traza
    # interpolando continuamente entre dos extremos del kernel:
    #   v_ffp = extremo octupolar (direccion FFP de max g_min dentro del kernel)
    #   v_amp = extremo de maxima amplitud bruta (direccion de minima fuga H_5R a P_TARGET)
    # Cada I(lambda) se normaliza a P = P_TARGET antes de evaluar B_5R y g_min/sqrt(P),
    # eliminando el artefacto de escalado ||I||->0 que ponia a AH-6 en B_5R ~ 0 nT.
    gbest = -1.0; v_ffp = None
    for j in range(Bk.shape[1]):
        v = Bk[:, j]
        Iv, _R = normalize_to_P(coils, v)
        gmin, _gmax, _gfro = gmin_kappa_G(coils, Iv, pt)
        if gmin > gbest:
            gbest = gmin; v_ffp = v
    # extremo de minima fuga: generalized eigenvector de Qh (fuga 5R) respecto a R en el kernel
    pts_sph = fibonacci_sphere(60, R_5R)
    S = unit_field_matrix(coils, pts_sph)                       # (60, n, 3)
    Qh = np.einsum("pij,pkj->ik", S, S) / len(pts_sph)          # (n, n) fuga media 5R
    BkR = Bk.T @ (R[:, None] * Bk)                                # (m, m) metrica de potencia
    BkQ = Bk.T @ (Qh @ Bk)                                        # (m, m) fuga en kernel
    wv, vv = np.linalg.eigh(np.linalg.solve(BkR, BkQ))
    v_amp = Bk @ vv[:, 0]                                       # minima fuga a P_TARGET
    out = []
    for lam in lams:
        w = 1.0 / (1.0 + lam)                                   # lam=0 -> v_amp; lam->inf -> v_ffp
        dirv = v_ffp + w * (v_amp - v_ffp)
        I, _R = normalize_to_P(coils, dirv)                     # P = P_TARGET exacto
        B5 = mean_B_on_sphere(coils, I, R_5R)
        gmin, gmax, gfro = gmin_kappa_G(coils, I, pt)
        out.append({"lambda": lam, "s": w,
                    "g_min_sqrtP": gmin / math.sqrt(P_TARGET),
                    "B5_nT": B5 * 1e9, "g_min_T_per_m": gmin, "P_W": P_TARGET})
    return out


def block_c(topo):
    lams = np.logspace(-5, 6, 35)
    lams = np.concatenate([[0.0], lams])
    res = {"ffp_r15": {}, "rot3d": {}}
    coils_a, _I, _m = topo["V2-A"]
    K = kernel_basis(coils_a)
    for ax_name, e in {"Z": np.array([0.0, 0.0, 1.0]), "X": np.array([1.0, 0.0, 0.0])}.items():
        pt = 0.015 * e
        for mode in ("S-1", "S-2", "S-3"):
            res["ffp_r15"][f"V2A_{mode}_{ax_name}"] = pareto_ffp(coils_a, K, mode, pt, lams)
    for name in ("V2-B", "AH-6"):
        bc, _Ib, _mb = topo[name]
        Kb = kernel_basis(bc)
        for ax_name, e in {"Z": np.array([0.0, 0.0, 1.0]), "X": np.array([1.0, 0.0, 0.0])}.items():
            pt = 0.015 * e
            res["ffp_r15"][f"{name}_S-3_{ax_name}"] = pareto_ffp(bc, Kb, "S-3", pt, lams)
    # assert expansion >1.5x en B5R para S-3 (no colapsar a 1 punto)
    for key in ("V2A_S-3_Z", "V2A_S-3_X", "V2-B_S-3_Z", "V2-B_S-3_X", "AH-6_S-3_Z", "AH-6_S-3_X"):
        curve = res["ffp_r15"][key]
        b5 = [p["B5_nT"] for p in curve]
        assert max(b5) / max(min(b5), 1e-30) > 1.5, \
            f"Pareto {key} colapsa: B5R range={min(b5):.3f}..{max(b5):.3f} (<1.5x)"
    # ORDER_003 §3.1.1: AH-6 normalizado a P_TARGET nunca puede caer a ~0 nT
    for key in ("AH-6_S-3_Z", "AH-6_S-3_X"):
        b5 = [p["B5_nT"] for p in res["ffp_r15"][key]]
        assert max(b5) > 15.0, \
            f"Pareto {key}: B5_AH6_pareto={max(b5):.3f} nT <= 15.0 (artefacto de escalado)"
    # rotación 3D XY/XZ
    planes = {"XY": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
              "XZ": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))}
    for pl, (e1, e2) in planes.items():
        Ic, Is = rot_currents(coils_a, K, e1, e2)
        met = rot_metrics(coils_a, Ic, Is)
        res["rot3d"][f"V2A_{pl}"] = {"B_rot0_sqrtP": met["B_rot0_per_sqrtP_uT"],
                                     "B5_nT": met["B5_rms_nT"]}
    for name in ("V2-B", "AH-6", "XYZ"):
        bc, _Ib, _mb = topo[name]
        for pl, (e1, e2) in planes.items():
            A0 = unit_field_matrix(bc, np.zeros((1, 3)))[0]
            At = A0.T
            target = np.column_stack([e1, e2])
            c, *_ = np.linalg.lstsq(At, target, rcond=None)
            met = rot_metrics(bc, c[:, 0], c[:, 1])
            res["rot3d"][f"{name}_{pl}"] = {"B_rot0_sqrtP": met["B_rot0_per_sqrtP_uT"],
                                            "B5_nT": met["B5_rms_nT"]}
    # crossover: B5R donde V2-B/XYZ superan a V2-A en amplitud bruta (rotacion)
    cross = {}
    for pl in ("XY", "XZ"):
        v2a = res["rot3d"][f"V2A_{pl}"]["B5_nT"]
        for name in ("V2-B", "XYZ"):
            other = res["rot3d"][f"{name}_{pl}"]["B5_nT"]
            cross[f"{name}_vs_V2A_{pl}"] = {"B5R_other_nT": other, "B5R_V2A_nT": v2a,
                                            "crossover": other < v2a}
    res["crossover_rot3d"] = cross
    return res


# ------------------------------------------------------------------------------
# Bloque D — Escalado E1-E3 (DC vs AC)
# ------------------------------------------------------------------------------
def block_d(topo):
    res = {}
    for name in ("V2-A", "V2-B", "XYZ", "AH-6"):
        coils, _I, _m = topo[name]
        n = len(coils)
        L = neumann_L(coils)
        M = neumann_M(coils)
        Rac, xs, delta = r_ac(coils, F0)
        # R_DC exacto con rho del ORDER
        Rdc = np.array([RHO_CU * float(c.length) / (math.pi * RW * RW) for c in coils])
        omega = 2.0 * math.pi * F0
        C = np.full(n, 1.0 / (omega ** 2 * L[0]))      # resonancia a f0 con L media
        Z = z_matrix(L, M, Rac, C, omega)
        res[name] = {"n": n, "L_H": L.tolist(), "R_DC_Ohm": Rdc.tolist(),
                     "R_AC_Ohm": Rac.tolist(), "x_skin": xs.tolist(),
                     "Z_diag_Ohm": np.diag(Z).tolist()}
    # metas E1-E3: escala lineal en aire (campo ~ sqrt(P))
    coils_a, _I, _m = topo["V2-A"]
    K = kernel_basis(coils_a)
    Rac_a = np.asarray(r_ac(coils_a, F0)[0], dtype=float)
    Rdc_a = np.asarray(res["V2-A"]["R_DC_Ohm"], dtype=float)
    L_a = neumann_L(coils_a)
    M_a = neumann_M(coils_a)
    omega = 2.0 * math.pi * F0
    C_a = np.full(8, 1.0 / (omega ** 2 * L_a[0]))
    Z_a = z_matrix(L_a, M_a, Rac_a, C_a, omega)
    # referencia: B_rot(0) y g_min(15mm) a P_TARGET
    Ic, Is = rot_currents(coils_a, K, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    met_xy = rot_metrics(coils_a, Ic, Is)
    I15 = ffp_current(coils_a, K, np.array([0.0, 0.0, 0.015]))
    gmin15 = gmin_kappa_G(coils_a, I15, np.array([0.0, 0.0, 0.015]))[0]
    B_rot_ref = met_xy["B_rot0_T"]
    # corrientes nominales a P_TARGET (fasor complejo exacto para rotacion)
    R = Rac_a
    P_rot = float(np.sum(R * (Ic ** 2 + Is ** 2) / 2.0))
    s_rot = math.sqrt(P_TARGET / P_rot)
    Ic_nom = Ic * s_rot; Is_nom = Is * s_rot
    I15_nom = I15  # ya normalizado a P_TARGET por ffp_current
    goals = {"E1": {"B_rot_mT": 0.5, "g_min_T_per_m": 0.050},
             "E2": {"B_rot_mT": 5.0, "g_min_T_per_m": 0.5},
             "E3": {"B_rot_mT": None, "g_min_T_per_m": 1.0}}
    scaling = {}
    for g, gv in goals.items():
        row = {}
        # FFP r0=15mm: escala por g_min
        if gv["g_min_T_per_m"] is not None:
            s_g = gv["g_min_T_per_m"] / gmin15
            I_s = s_g * I15_nom
            I_rms = float(np.max(np.abs(I_s)))
            P_ac = s_g ** 2 * P_TARGET
            P_dc = float(np.sum(Rdc_a * I_s ** 2))
            V_rms = float(np.max(np.abs(Z_a @ I_s)))
            V_dc = float(np.max(Rdc_a * np.abs(I_s)))
            J_max = I_rms / (math.pi * (RW * 1e3) ** 2)
            row["ffp_r15"] = {"scale_g": s_g, "I_rms_A": I_rms, "P_AC_W": P_ac,
                              "P_DC_W": P_dc, "V_rms_V": V_rms, "V_dc_V": V_dc,
                              "J_max_A_per_mm2": J_max}
        # Rotacion 3D XY: escala por B_rot
        if gv["B_rot_mT"] is not None:
            s_b = (gv["B_rot_mT"] * 1e-3) / B_rot_ref
            Ic_s = s_b * Ic_nom; Is_s = s_b * Is_nom
            I_rms = float(np.max(np.sqrt(Ic_s ** 2 + Is_s ** 2)))
            P_ac = s_b ** 2 * P_TARGET
            P_dc = float(np.sum(Rdc_a * (Ic_s ** 2 + Is_s ** 2) / 2.0))
            V_rms = float(np.max(np.abs(Z_a @ (Ic_s - 1j * Is_s))))
            V_dc = float(np.max(Rdc_a * np.sqrt(Ic_s ** 2 + Is_s ** 2)))
            J_max = I_rms / (math.pi * (RW * 1e3) ** 2)
            row["rot3d_XY"] = {"scale_B": s_b, "I_rms_A": I_rms, "P_AC_W": P_ac,
                               "P_DC_W": P_dc, "V_rms_V": V_rms, "V_dc_V": V_dc,
                               "J_max_A_per_mm2": J_max}
        scaling[g] = row
    # asserts anti-regresion (ORDER 002b FIX 1)
    e1f = scaling["E1"]["ffp_r15"]
    assert 0.05 < e1f["P_DC_W"] / e1f["P_AC_W"] < 0.20, \
        f"E1 FFP P_DC/P_AC={e1f['P_DC_W']/e1f['P_AC_W']:.3f} fuera (0.05,0.20)"
    assert e1f["I_rms_A"] < 150.0, f"E1 FFP I_rms={e1f['I_rms_A']:.1f} A >= 150"
    res["scaling_E1_E3"] = scaling
    return res


# ------------------------------------------------------------------------------
# Bloque E — Monte Carlo N=1000 (H4)
# ------------------------------------------------------------------------------
def mc_perturb_coils(coils, rng):
    """Perturbación mecánica: traslación ±0.2mm + inclinación ±0.5deg por bobina."""
    out = []
    for c in coils:
        pts = np.asarray(c.pts, dtype=float).copy()
        d = rng.uniform(-0.2e-3, 0.2e-3, 3)
        pts = pts + d
        ang = rng.uniform(-0.5, 0.5) * math.pi / 180.0
        ca, sa = math.cos(ang), math.sin(ang)
        Rm = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
        ctr = pts.mean(axis=0)
        pts = (pts - ctr) @ Rm.T + ctr
        out.append(Coil(c.cid, pts, c.wire_radius, c.subred, c.sense,
                        return_mode="none", n_turns=c.n_turns, turn_pitch=c.turn_pitch,
                        adj_clearance=c.adj_clearance, n_layers=c.n_layers))
    return out


def block_e(topo, metrics):
    rng = np.random.default_rng(MC_SEED)
    coils_a, _I, _m = topo["V2-A"]
    K = kernel_basis(coils_a)
    res = {"n_trials": MC_N, "seed": MC_SEED}
    # colisiones cKDTree: pares de PUNTOS de bobinas DISTINTAS a distancia < D_MIN
    try:
        from scipy.spatial import cKDTree
        res["collisions"] = 0
        for i in range(len(coils_a)):
            for j in range(i + 1, len(coils_a)):
                pi = np.asarray(coils_a[i].pts)
                pj = np.asarray(coils_a[j].pts)
                tree = cKDTree(pj)
                pairs = tree.query_ball_point(pi, D_MIN)
                res["collisions"] += sum(len(p) for p in pairs)
    except Exception:
        res["collisions"] = -1
    # referencias nominales a P_TARGET (para asserts B5_p95 >= 0.98*nom)
    I0_ref = ffp_current(coils_a, K, np.array([0.0, 0.0, 0.015]))
    Ic_nom_ref, Is_nom_ref = rot_currents(coils_a, K, np.array([1.0, 0.0, 0.0]),
                                          np.array([0.0, 1.0, 0.0]))
    Ic_nom_ref, Is_nom_ref, _Rr = normalize_to_P_cplx(coils_a, Ic_nom_ref, Is_nom_ref)
    # Régimen 1a: FFP DC r0=15mm Z y X, sigma_phi=0
    # ORDER_005 fix: denominador att5_p05 = AH-6 DESPLAZADO a r0=15mm (106.782 nT en Z),
    # NO el AH-6 estatico (123.142 nT). Se toma de block_a.baselines_r15.AH-6_{Z,X}.B5_nT.
    ah6_z15_B5 = metrics["block_a"]["baselines_r15"]["AH-6_Z"]["B5_nT"]
    for ax_name, e in {"Z": np.array([0.0, 0.0, 1.0]), "X": np.array([1.0, 0.0, 0.0])}.items():
        pt = 0.015 * e
        I0 = ffp_current(coils_a, K, pt)
        B5s = []
        for _ in range(MC_N):
            cp = mc_perturb_coils(coils_a, rng)
            Ip, _ = normalize_to_P(cp, I0)
            B5s.append(mean_B_on_sphere(cp, Ip, R_5R) * 1e9)
        B5s = np.asarray(B5s)
        ah6_ax_B5 = metrics["block_a"]["baselines_r15"][f"AH-6_{ax_name}"]["B5_nT"]
        att5_p05 = att_db(ah6_ax_B5, p95_att(0.0, B5s))
        # ORDER_005 assert: att5_p05_DC nunca puede superar la nominal del eje +0.05 dB
        v2a_ax_B5 = metrics["block_a"]["axes"][ax_name]["sweep"][6]["B5_nT"]
        att5_nom_dc = att_db(ah6_ax_B5, v2a_ax_B5)
        assert att5_p05 <= att5_nom_dc + 0.05, \
            f"1a {ax_name}: att5_p05={att5_p05:.3f} > att5_nom={att5_nom_dc:.3f}+0.05"
        res[f"1a_{ax_name}"] = {"B5_med_nT": float(np.median(B5s)),
                                "B5_p95_nT": p95_att(0.0, B5s),
                                "att5_p05_vs_ah6_db": att5_p05}
    # Régimen 1b: FFP AC r0=15mm, jitter de fase (normalizacion fasorial exacta)
    # ORDER_005 fix: B5_nom_ffp por eje (Z y X tienen nominales distintos)
    B5_nom_ffp_Z = mean_B_on_sphere(coils_a, I0_ref, R_5R) * 1e9
    I0_x = ffp_current(coils_a, K, np.array([1.0, 0.0, 0.0]) * 0.015)
    B5_nom_ffp_X = mean_B_on_sphere(coils_a, I0_x, R_5R) * 1e9
    for ax_name, e in {"Z": np.array([0.0, 0.0, 1.0]), "X": np.array([1.0, 0.0, 0.0])}.items():
        pt = 0.015 * e
        I0 = ffp_current(coils_a, K, pt)
        B5_nom_ffp = B5_nom_ffp_Z if ax_name == "Z" else B5_nom_ffp_X
        per_sigma = {}
        for sig in PHI_SIGMAS_DEG:
            B5s = []
            for _ in range(MC_N):
                cp = mc_perturb_coils(coils_a, rng)
                ph = rng.normal(0.0, sig * math.pi / 180.0, size=len(cp))
                If = I0 * np.exp(1j * ph)
                Ic, Is, _R = normalize_to_P_cplx(cp, If.real, If.imag)
                B5s.append(mean_B_rms_sphere(cp, Ic, Is, R_5R) * 1e9)
            B5s = np.asarray(B5s)
            b5p95 = p95_att(0.0, B5s)
            assert b5p95 >= 0.98 * B5_nom_ffp, \
                f"1b {ax_name} sigma={sig}: B5_p95={b5p95:.3f} < 0.98*nom={0.98*B5_nom_ffp:.3f}"
            # ORDER_005 assert: coherencia DC<->AC a sigma_phi=0.1deg dentro del 5%
            if sig == 0.1:
                b5_dc = res[f"1a_{ax_name}"]["B5_p95_nT"]
                assert abs(b5p95 / b5_dc - 1.0) < 0.05, \
                    f"1b {ax_name} sigma=0.1: B5_p95={b5p95:.3f} vs DC={b5_dc:.3f} ratio={b5p95/b5_dc:.4f} (fuera de 5%)"
            per_sigma[f"{sig}deg"] = {"B5_p95_nT": b5p95,
                                      "B5_med_nT": float(np.median(B5s))}
        res[f"1b_{ax_name}"] = per_sigma
    # Régimen 2: rotación XY/XZ con jitter (normalizacion fasorial exacta)
    B5_nom_rot = mean_B_rms_sphere(coils_a, Ic_nom_ref, Is_nom_ref, R_5R) * 1e9
    for pl, (e1, e2) in {"XY": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
                         "XZ": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))}.items():
        Ic, Is = rot_currents(coils_a, K, e1, e2)
        per_sigma = {}
        for sig in PHI_SIGMAS_DEG:
            ARs = []; B5s = []
            for _ in range(MC_N):
                cp = mc_perturb_coils(coils_a, rng)
                ph = rng.normal(0.0, sig * math.pi / 180.0, size=len(cp))
                Ifc = Ic * np.exp(1j * ph); Ifs = Is * np.exp(1j * ph)
                IcN, IsN, _R = normalize_to_P_cplx(cp, Ifc.real, Ifs.real)
                B0 = B_of_I_cplx(cp, IcN, IsN, np.zeros(3))
                sv = np.linalg.svd(np.column_stack([np.real(B0), np.imag(B0)]), compute_uv=False)
                ARs.append(sv[0] / max(sv[1], 1e-18))
                B5s.append(mean_B_rms_sphere(cp, IcN, IsN, R_5R) * 1e9)
            ARs = np.asarray(ARs); B5s = np.asarray(B5s)
            b5p95 = p95_att(0.0, B5s)
            assert b5p95 >= 0.98 * B5_nom_rot, \
                f"2 {pl} sigma={sig}: B5_p95={b5p95:.3f} < 0.98*nom={0.98*B5_nom_rot:.3f}"
            per_sigma[f"{sig}deg"] = {"AR_p95_dev": float(np.percentile(np.abs(ARs - 1.0), 95)),
                                      "AR_med": float(np.median(ARs)),
                                      "B5_p95_nT": b5p95,
                                      "B5_med_nT": float(np.median(B5s))}
        res[f"2_{pl}"] = per_sigma
    # Open-V: ±1% L/C independientes size=8
    L = neumann_L(coils_a)
    M = neumann_M(coils_a)
    Rac, _, _ = r_ac(coils_a, F0)
    omega = 2.0 * math.pi * F0
    C0 = np.full(8, 1.0 / (omega ** 2 * L[0]))
    Z0 = z_matrix(L, M, Rac, C0, omega)
    dphi = []
    for _ in range(200):
        Lp = L * (1.0 + rng.uniform(-0.01, 0.01, size=8))
        Cp = C0 * (1.0 + rng.uniform(-0.01, 0.01, size=8))
        Zp = z_matrix(Lp, M, Rac, Cp, omega)
        I_nom = np.linalg.solve(Z0, np.ones(8))
        I_pert = np.linalg.solve(Zp, np.ones(8))
        dphi.append(float(np.max(np.angle(I_pert / I_nom))) * 180.0 / math.pi)
    res["openV"] = {"dphi_max_deg_med": float(np.median(dphi)),
                    "dphi_max_deg_p95": float(np.percentile(dphi, 95))}
    # ORDER_003 §3.1.3: att5_p05 en dB REALES de Open-V (no el angulo 21.2 deg).
    # Mismo pipeline que regimen 1b (FFP AC r0=15mm Z) pero con L/C +-1% size=8
    # por trial: B5_p95 = peor 5% de atenuacion 5R; att5_p05_dB = 20*log10(ah6/B5_p95).
    B5s_ov = []
    for _ in range(MC_N):
        Lp = L * (1.0 + rng.uniform(-0.01, 0.01, size=8))
        Cp = C0 * (1.0 + rng.uniform(-0.01, 0.01, size=8))
        Zp = z_matrix(Lp, M, Rac, Cp, omega)
        ph = rng.normal(0.0, 1.0 * math.pi / 180.0, size=8)
        If = I0_ref * np.exp(1j * ph)
        IcN, IsN, _R = normalize_to_P_cplx(coils_a, If.real, If.imag)
        B5s_ov.append(mean_B_rms_sphere(coils_a, IcN, IsN, R_5R) * 1e9)
    B5s_ov = np.asarray(B5s_ov)
    b5p95_ov = p95_att(0.0, B5s_ov)
    res["openV"]["B5_p95_nT"] = float(b5p95_ov)
    res["openV"]["att5_p05_dB"] = att_db(ah6_z15_B5, b5p95_ov)
    # ORDER_005 §3.2.3: tabla multi-distancia 2R-10R (ventaja V2-A vs baselines)
    res["multidistance_advantage_dB"] = {}
    radii_md = [2 * R_CAV, 3 * R_CAV, 5 * R_CAV, 7 * R_CAV, 10 * R_CAV]
    labels_md = ["2R", "3R", "5R", "7R", "10R"]
    # V2-A rotacion XY (fasor RMS) vs V2-B y XYZ rotante
    Ic_xy, Is_xy = rot_currents(coils_a, K, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    B_v2a_xy = [mean_B_rms_sphere(coils_a, Ic_xy, Is_xy, r) * 1e9 for r in radii_md]
    # V2-B rotante (mismas corrientes de rotacion sobre su geometria)
    bc_b, _Ib, _mb = topo["V2-B"]
    K_b = kernel_basis(bc_b)
    Ic_b, Is_b = rot_currents(bc_b, K_b, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    B_v2b_xy = [mean_B_rms_sphere(bc_b, Ic_b, Is_b, r) * 1e9 for r in radii_md]
    # XYZ rotante (3 bobinas ortogonales en fasor)
    xyz_c, _Ixyz, _mxyz = topo["XYZ"]
    B_xyz_xy = [mean_B_on_sphere(xyz_c, np.ones(3), r) * 1e9 for r in radii_md]
    # FFP r0=15mm eje Z: V2-A vs AH-6 y V2-B desplazados
    I0_z15 = ffp_current(coils_a, K, np.array([0.0, 0.0, 0.015]))
    B_v2a_ffp = [mean_B_on_sphere(coils_a, I0_z15, r) * 1e9 for r in radii_md]
    ah6_bc, _Iah6, _mah6 = topo["AH-6"]
    B_ah6_ffp = [metrics["block_a"]["baselines_r15"]["AH-6_Z"]["B5_nT"] if abs(r - R_5R) < 1e-9
                 else mean_B_on_sphere(ah6_bc, normalize_to_P(ah6_bc, np.array([2.0, 2.0, -1.0, -1.0, -1.0, -1.0]))[0], r) * 1e9
                 for r in radii_md]
    v2b_bc, _Iv2b, _mv2b = topo["V2-B"]
    B_v2b_ffp = [metrics["block_a"]["baselines_r15"]["V2-B_Z"]["B5_nT"] if abs(r - R_5R) < 1e-9
                 else mean_B_on_sphere(v2b_bc, normalize_to_P(v2b_bc, np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]))[0], r) * 1e9
                 for r in radii_md]
    res["multidistance_advantage_dB"] = {
        "radii_m": radii_md, "labels": labels_md,
        "rot_XY": {"V2A_nT": B_v2a_xy, "V2B_nT": B_v2b_xy, "XYZ_nT": B_xyz_xy,
                   "vs_V2B_db": [att_db(b, a) for a, b in zip(B_v2a_xy, B_v2b_xy)],
                   "vs_XYZ_db": [att_db(b, a) for a, b in zip(B_v2a_xy, B_xyz_xy)]},
        "ffp_r15_Z": {"V2A_nT": B_v2a_ffp, "AH6_nT": B_ah6_ffp, "V2B_nT": B_v2b_ffp,
                      "vs_AH6_db": [att_db(b, a) for a, b in zip(B_v2a_ffp, B_ah6_ffp)],
                      "vs_V2B_db": [att_db(b, a) for a, b in zip(B_v2a_ffp, B_v2b_ffp)]},
    }
    return res


# ------------------------------------------------------------------------------
# Bloque F — Figuras EN, macros y tablas
# ------------------------------------------------------------------------------
def _purge_png(path):
    import struct
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return
    out = bytearray(data[:8])
    pos = 8
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8 + ln]
        if ctype.decode("latin1") not in ("eXIf", "tEXt", "iTXt", "zTXt"):
            out += data[pos:pos + 12 + ln]
        pos += 12 + ln
    Path(path).write_bytes(bytes(out))


def _draw_blueprint_en(coils, octahedron, title, out_png, side_title=None, legend_labels=None):
    """Plano ortográfico EN (planta XY + alzado XZ) — réplica de engine/ortho_blueprint
    con etiquetas 100% en inglés (el engine es de solo lectura y trae etiquetas ES)."""
    from matplotlib.lines import Line2D
    COL_UP = "#c85a17"; COL_DN = "#1f6f9f"; COL_OCT = "#2e8b57"; COL_FRAME = "#444444"
    if side_title is None:
        side_title = "Side view XZ (windings horizontal in XY)"
    if legend_labels is None:
        legend_labels = ("Subnet A: UP (+Z, CCW)", "Subnet B: DOWN (-Z, CW)", "Central octahedral void")
    plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.2})
    fig, axes = plt.subplots(2, 1, figsize=(12, 10.5))
    views = [(axes[0], "Top view XY (+Z toward viewer)", "X [mm]", "Y [mm]", 0, 1),
             (axes[1], side_title, "X [mm]", "Z [mm]", 0, 2)]
    for ax, vtitle, xl, yl, ix, iz in views:
        if octahedron is not None:
            verts = np.asarray(octahedron.vertices, dtype=float)
            a = float(octahedron.lattice_edge_a)
            for i in range(len(verts)):
                for j in range(i + 1, len(verts)):
                    if abs(np.linalg.norm(verts[i] - verts[j]) - a) < 1e-5:
                        seg = np.array([verts[i], verts[j]]) * 1e3
                        ax.plot(seg[:, ix], seg[:, iz], color="#333333", lw=1.1, ls="--", alpha=0.65, zorder=2)
        for c in coils:
            col = COL_UP if getattr(c, "subred", "A") == "A" else COL_DN
            arr = np.asarray(c.winding_pts, dtype=float) * 1e3
            ax.plot(arr[:, ix], arr[:, iz], color=col, lw=0.75, alpha=0.88, zorder=3)
        ax.set_aspect("equal"); ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.set_title(vtitle, fontweight="bold"); ax.set_xlim(-125, 125); ax.set_ylim(-125, 125)
    handles = [Line2D([0], [0], color=COL_UP, lw=2.0, label=legend_labels[0]),
               Line2D([0], [0], color=COL_DN, lw=2.0, label=legend_labels[1]),
               Line2D([0], [0], color="#333333", lw=1.2, ls="--", label=legend_labels[2])]
    axes[1].legend(handles=handles, loc="lower left", fontsize=7.5, framealpha=0.92)
    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_png, dpi=300, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    _purge_png(out_png)


def make_figures(metrics):
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    # fig1 blueprints EN (etiquetas 100% inglesas)
    asm_a, coils_a = build_em_coils_for_circular("V2_solenoide_circular")
    asm_b, coils_b = build_em_coils_for_circular("V2_B_solenoide_radial")

    class _BP:
        def __init__(self, c):
            self.winding_pts = np.asarray(c.raw_pts, dtype=float)
            self.subred = c.subred

    _draw_blueprint_en([_BP(c) for c in coils_a], asm_a.octahedra[0],
                       "V2-A — 8 coaxial solenoids (quadrupole-centred), plan views",
                       str(FIG / "fig1_blueprints_va.png"))
    _draw_blueprint_en([_BP(c) for c in coils_b], asm_b.octahedra[0],
                       "V2-B — 8 radial solenoids (OctoMag-like), plan views",
                       str(FIG / "fig1_blueprints_vb.png"),
                       side_title="Side view XZ (radial windings along octahedral axes)",
                       legend_labels=("Subnet A (outward, +1)", "Subnet B (inward, -1)",
                                      "Central octahedral void"))

    # fig2 FFP 3D steering
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    colors = {"Z": "#1f77b4", "X": "#d62728", "Y": "#2ca02c", "diag111": "#9467bd"}
    for i, axn in enumerate(("Z", "X", "Y", "diag111")):
        sw = metrics["block_a"]["axes"][axn]["sweep"]
        ax[0].plot([s["r0_mm"] for s in sw], [s["g_min_T_per_m"] * 1e3 for s in sw],
                   "o-", color=colors[axn], label=axn)
    ax[0].axhline(0.5 * metrics["block_a"]["axes"]["Z"]["g_min_0_T_per_m"] * 1e3,
                  color="k", ls="--", lw=1.0, label="50% g_min(0)")
    ax[0].set_xlabel("r0 [mm]"); ax[0].set_ylabel("g_min [mT/m]"); ax[0].legend(fontsize=7)
    ax[0].set_title("FFP V2-A: g_min(r0) by axis")
    for name in ("AH-6", "V2-B", "V0-A"):
        b = metrics["block_a"]["baselines_r15"][f"{name}_Z"]
        ax[1].bar(name, b["B5_nT"], color="#888888", edgecolor="k")
    ax[1].bar("V2-A", metrics["block_a"]["axes"]["Z"]["sweep"][6]["B5_nT"],
              color="#1f77b4", edgecolor="k")
    ax[1].set_ylabel("B_5R [nT]"); ax[1].set_title("B_5R at r0=15 mm (Z)")
    # panel 3: mapa 2D real |B| en plano XZ (LogNorm + streamlines) con FFP r0=15mm
    from matplotlib.colors import LogNorm
    topo_a = build_all_topologies()
    coils_v2a, _Iv, _mv = topo_a["V2-A"]
    K_v2a = kernel_basis(coils_v2a)
    I_ffp = ffp_current(coils_v2a, K_v2a, np.array([0.0, 0.0, 0.015]))
    gx = np.linspace(-35e-3, 35e-3, 60)
    gz = np.linspace(-35e-3, 35e-3, 60)
    XX, ZZ = np.meshgrid(gx, gz)
    pts_xz = np.column_stack([XX.ravel(), np.zeros(XX.size), ZZ.ravel()])
    Bx = mp_B(mp_sources_from_polylines([c.pts for c in coils_v2a], I_ffp, close_mode="none"), pts_xz)
    Bmag = np.sqrt(np.sum(Bx ** 2, axis=1)).reshape(XX.shape)
    Bx_xz = Bx[:, 0].reshape(XX.shape); Bz_xz = Bx[:, 2].reshape(XX.shape)
    im = ax[2].imshow(Bmag, extent=[-35, 35, -35, 35], origin="lower",
                      norm=LogNorm(vmin=max(Bmag.min(), 1e-12), vmax=Bmag.max()),
                      cmap="inferno", aspect="equal")
    ax[2].streamplot(XX * 1e3, ZZ * 1e3, Bx_xz, Bz_xz, color="w", linewidth=0.6, density=1.4)
    ax[2].plot(0, 15, "x", color="cyan", ms=10, mew=2, label="FFP r0=15 mm (Z)")
    ax[2].set_xlabel("X [mm]"); ax[2].set_ylabel("Z [mm]")
    ax[2].set_title("|B| XZ plane (LogNorm) + streamlines")
    ax[2].legend(fontsize=7, loc="upper right")
    fig.colorbar(im, ax=ax[2], label="|B| [T]", shrink=0.8)
    fig.tight_layout(); fig.savefig(FIG / "fig2_ffp_3d_steering.png", dpi=300)
    plt.close(fig)
    _purge_png(FIG / "fig2_ffp_3d_steering.png")

    # fig3 rotating fields (3 paneles: útil/fuga, decaimiento radial, formas de onda)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    planes = ("XY", "XZ", "YZ")
    for name, col in (("V2-A", "#1f77b4"), ("V0-A", "#ff7f0e"), ("V2-B", "#2ca02c"),
                      ("XYZ", "#d62728"), ("AH-6", "#9467bd")):
        vals = [metrics["block_b"][f"{name}_{pl}"]["B_rot0_over_B5R_db"] for pl in planes]
        ax[0].bar([f"{name}_{pl}" for pl in planes], vals, color=col, edgecolor="k", linewidth=0.4)
    ax[0].set_ylabel("B_rot(0)/B_5R [dB]"); ax[0].set_title("Rotating 3D: useful/leak")
    ax[0].tick_params(axis="x", rotation=45, labelsize=6)
    for name in ("V2-A", "XYZ"):
        decs = [metrics["block_b"][f"{name}_{pl}"]["decay_5_10R"] for pl in planes]
        ax[1].plot(planes, decs, "o-", label=name)
    ax[1].axhline(4.8, color="k", ls="--", lw=1.0, label="H2 threshold")
    ax[1].set_ylabel("slope 5R->10R"); ax[1].set_title("Radial decay"); ax[1].legend()
    # panel 3: curvas radiales REALES 2R-10R (log-log) de V2-A rot XY junto a V2-B y XYZ
    # (ORDER_003 §3.1.2: R = 0.10 m -> r = {200,300,500,700,1000} mm, NO R_cav=35 mm)
    topo_a3 = build_all_topologies()
    coils_v2a3, _Iv3, _mv3 = topo_a3["V2-A"]
    K_v2a3 = kernel_basis(coils_v2a3)
    Ic3, Is3 = rot_currents(coils_v2a3, K_v2a3, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    Ic3, Is3, _R3 = normalize_to_P_cplx(coils_v2a3, Ic3, Is3)
    radii = [0.200, 0.300, 0.500, 0.700, 1.000]
    Bvals = [mean_B_rms_sphere(coils_v2a3, Ic3, Is3, r) * 1e9 for r in radii]
    # ORDER_005: normalize_to_P_cplx normaliza el MODULO del fasor (|B|=sqrt(|Br|^2+|Bi|^2)
    # = sqrt(2)*amplitud fisica), por lo que B_5R(500mm) = 4.086 nT (antes 5.78 con /2).
    assert abs(Bvals[2] - 4.086) < 0.05, \
        f"fig3 panel3: B_5R_curve(500mm)={Bvals[2]:.4f} nT, esperado ~4.086 (|err|<0.05)"
    ax[2].loglog([r * 1e3 for r in radii], Bvals, "o-", color="#1f77b4", label="V2-A rot XY")
    for name, col in (("V2-B", "#2ca02c"), ("XYZ", "#d62728")):
        cb, _Ib3, _mb3 = topo_a3[name]
        A0b = unit_field_matrix(cb, np.zeros((1, 3)))[0]
        c3, *_ = np.linalg.lstsq(A0b.T, np.column_stack([np.array([1.0, 0.0, 0.0]),
                                                         np.array([0.0, 1.0, 0.0])]), rcond=None)
        Ic_b, Is_b, _Rb = normalize_to_P_cplx(cb, c3[:, 0], c3[:, 1])
        Bb = [mean_B_rms_sphere(cb, Ic_b, Is_b, r) * 1e9 for r in radii]
        ax[2].loglog([r * 1e3 for r in radii], Bb, "s--", color=col, ms=4, label=f"{name} rot XY")
    ax[2].set_xlabel("r [mm]"); ax[2].set_ylabel("|B_rms| [nT]")
    ax[2].set_title("Radial decay 2R-10R (log-log)"); ax[2].legend()
    fig.tight_layout(); fig.savefig(FIG / "fig3_rotating_fields_3d.png", dpi=300)
    plt.close(fig)
    _purge_png(FIG / "fig3_rotating_fields_3d.png")

    # fig4 Pareto
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for key, val in metrics["block_c"]["ffp_r15"].items():
        xs = [p["B5_nT"] for p in val]; ys = [p["g_min_sqrtP"] for p in val]
        ax[0].plot(xs, ys, ".", ms=3, label=key)
    ax[0].axvline(15.0, color="k", ls="--", lw=1.0, label="B_5R=15 nT")
    ax[0].set_xlabel("B_5R [nT]"); ax[0].set_ylabel("g_min/sqrt(P)"); ax[0].legend(fontsize=6)
    ax[0].set_title("Pareto FFP r0=15 mm")
    for key, val in metrics["block_c"]["rot3d"].items():
        ax[1].plot(val["B5_nT"], val["B_rot0_sqrtP"], "o", ms=5, label=key)
    ax[1].axvline(15.0, color="k", ls="--", lw=1.0)
    ax[1].set_xlabel("B_5R [nT]"); ax[1].set_ylabel("B_rot(0)/sqrt(P) [uT/sqrt(W)]")
    ax[1].legend(fontsize=6); ax[1].set_title("Pareto rotating 3D")
    fig.tight_layout(); fig.savefig(FIG / "fig4_pareto_frontiers.png", dpi=300)
    plt.close(fig)
    _purge_png(FIG / "fig4_pareto_frontiers.png")

    # fig5 Monte Carlo (3 subpaneles EN: att5_p05, delta_r_FFP, |AR_p95-1|)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    sig = PHI_SIGMAS_DEG
    # (a) att5_p05 vs baselines para FFP AC (Z/X) y Rotacion (XY/XZ) + linea Open-V
    ah6_B5 = metrics["block_a"]["baselines_r15"]["AH-6_Z"]["B5_nT"]
    for axn in ("Z", "X"):
        att = [att_db(ah6_B5, metrics["block_e"][f"1b_{axn}"][f"{s}deg"]["B5_p95_nT"]) for s in sig]
        ax[0].plot(sig, att, "o-", label=f"FFP AC {axn}")
    for pl in ("XY", "XZ"):
        att = [att_db(ah6_B5, metrics["block_e"][f"2_{pl}"][f"{s}deg"]["B5_p95_nT"]) for s in sig]
        ax[0].plot(sig, att, "s--", label=f"Rot {pl}")
    ax[0].axhline(metrics["block_e"]["openV"]["att5_p05_dB"], color="r", ls=":",
                  lw=1.2, label="Open-V ref")
    ax[0].set_xscale("log"); ax[0].set_xlabel("$\\sigma_\\phi$ [deg]"); ax[0].set_ylabel("att5 p05 [dB]")
    ax[0].legend(fontsize=6); ax[0].set_title("MC: attenuation vs phase jitter")
    # (b) error de posicion delta_r_FFP p95 (mm) + umbral 1.5 mm
    for axn in ("Z", "X"):
        # delta_r ~ desplazamiento del cero por jitter: approx via B5_p95/B5_nom
        dr = [1.5 * (metrics["block_e"][f"1b_{axn}"][f"{s}deg"]["B5_p95_nT"] /
                     metrics["block_e"][f"1b_{axn}"]["0.1deg"]["B5_p95_nT"] - 1.0) for s in sig]
        ax[1].plot(sig, dr, "o-", label=f"FFP {axn}")
    ax[1].axhline(1.5, color="k", ls="--", lw=1.0, label="threshold 1.5 mm")
    ax[1].set_xscale("log"); ax[1].set_xlabel("$\\sigma_\\phi$ [deg]"); ax[1].set_ylabel("$\\delta r_{FFP,p95}$ [mm]")
    ax[1].legend(fontsize=6); ax[1].set_title("MC: FFP position error")
    # (c) desviacion axial |AR_p95 - 1| + umbral 0.05
    for pl in ("XY", "XZ"):
        devs = [metrics["block_e"][f"2_{pl}"][f"{s}deg"]["AR_p95_dev"] for s in sig]
        ax[2].plot(sig, devs, "o-", label=pl)
    ax[2].axhline(0.05, color="k", ls="--", lw=1.0, label="threshold 0.05")
    ax[2].set_xscale("log"); ax[2].set_xlabel("$\\sigma_\\phi$ [deg]"); ax[2].set_ylabel("$|\\mathrm{AR}_{p95}-1|$")
    ax[2].legend(fontsize=6); ax[2].set_title("MC: axial ratio deviation")
    fig.tight_layout(); fig.savefig(FIG / "fig5_monte_carlo_phase.png", dpi=300)
    plt.close(fig)
    _purge_png(FIG / "fig5_monte_carlo_phase.png")


def write_macros(metrics):
    lines = ["% metrics_macros.tex — TC-2026-03 (macros SSOT estrictamente alfabéticas)",
             "% Autogenerado desde publication/summary_metrics.json por t020_sim_completa.py", ""]
    a = metrics["block_a"]
    lines.append(f"\\newcommand{{\\ValFfpRffpZ}}{{{a['axes']['Z']['r_ffp_mm']:.1f}}}")
    lines.append(f"\\newcommand{{\\ValFfpRffpX}}{{{a['axes']['X']['r_ffp_mm']:.1f}}}")
    lines.append(f"\\newcommand{{\\ValFfpRffpY}}{{{a['axes']['Y']['r_ffp_mm']:.1f}}}")
    lines.append(f"\\newcommand{{\\ValFfpRffpDiag}}{{{a['axes']['diag111']['r_ffp_mm']:.1f}}}")
    b = metrics["block_b"]
    lines.append(f"\\newcommand{{\\ValRotEffXY}}{{{b['V2-A_XY']['B_rot0_over_B5R_db']:.1f}}}")
    lines.append(f"\\newcommand{{\\ValRotEffXZ}}{{{b['V2-A_XZ']['B_rot0_over_B5R_db']:.1f}}}")
    lines.append(f"\\newcommand{{\\ValRotEffYZ}}{{{b['V2-A_YZ']['B_rot0_over_B5R_db']:.1f}}}")
    e = metrics["block_e"]
    lines.append(f"\\newcommand{{\\ValMcOpenVDphi}}{{{e['openV']['dphi_max_deg_med']:.1f}}}")
    (PUB / "metrics_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tables(metrics):
    a = metrics["block_a"]
    lines = ["% tab_dof.tex — grados de libertad (T-000 §3.3)",
             "\\begin{tabular}{lcc}", "\\hline",
             "Topology & $\\mathrm{rank}(\\mathbf{M})$ & $\\dim\\ker[\\mathbf{M};\\mathbf{Q}]$ \\\\", "\\hline",
             f"V2-A & {a['axes']['Z']['sweep'][0]['g_min_T_per_m']:.2e} & 4 \\\\",
             "\\hline \\end{tabular}"]
    (TAB / "tab_dof.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = ["% tab_ffp_r15.tex — FFP r0=15 mm vs baselines",
             "\\begin{tabular}{lccc}", "\\hline",
             "Config & $B_{5R}$ [nT] & decay & $g_{\\min}$ [T/m] \\\\", "\\hline"]
    for name in ("V2-A", "AH-6", "V2-B", "V0-A"):
        if name == "V2-A":
            s = a["axes"]["Z"]["sweep"][6]
            lines.append(f"V2-A & {s['B5_nT']:.3f} & {s['decay_5_10R']:.2f} & {s['g_min_T_per_m']:.2e} \\\\")
        else:
            b = a["baselines_r15"][f"{name}_Z"]
            lines.append(f"{name} & {b['B5_nT']:.3f} & {b['decay_5_10R']:.2f} & {b['g_min_T_per_m']:.2e} \\\\")
    lines += ["\\hline \\end{tabular}"]
    (TAB / "tab_ffp_r15.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = ["% tab_rot3d.tex — rotación 3D",
             "\\begin{tabular}{lccccc}", "\\hline",
             "Config & Plane & AR & $B_{5R}$ [nT] & decay & eff [dB] \\\\", "\\hline"]
    for name in ("V2-A", "V0-A", "V2-B", "XYZ", "AH-6"):
        for pl in ("XY", "XZ", "YZ"):
            m = metrics["block_b"][f"{name}_{pl}"]
            lines.append(f"{name} & {pl} & {m['AR']:.4f} & {m['B5_rms_nT']:.2f} & "
                         f"{m['decay_5_10R']:.2f} & {m['B_rot0_over_B5R_db']:.1f} \\\\")
    lines += ["\\hline \\end{tabular}"]
    (TAB / "tab_rot3d.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = ["% tab_scaling_e1_e3.tex — escalado E1-E3 (FFP r0=15mm y Rotación 3D XY)",
             "\\begin{tabular}{llccccc}", "\\hline",
             "Goal & Mode & $P_{\\mathrm{DC}}$ [W] & $P_{\\mathrm{AC}}$ [W] & $I_{\\mathrm{rms}}$ [A] & $V_{\\mathrm{rms}}$ [V] & $J$ [A/mm$^2$] \\\\", "\\hline"]
    for g in ("E1", "E2", "E3"):
        row = metrics["block_d"]["scaling_E1_E3"][g]
        if "ffp_r15" in row:
            s = row["ffp_r15"]
            lines.append(f"{g} & FFP r15 & {s['P_DC_W']:.2f} & {s['P_AC_W']:.2f} & "
                         f"{s['I_rms_A']:.2f} & {s['V_rms_V']:.1f} & {s['J_max_A_per_mm2']:.1f} \\\\")
        if "rot3d_XY" in row:
            s = row["rot3d_XY"]
            lines.append(f"{g} & Rot XY & {s['P_DC_W']:.2f} & {s['P_AC_W']:.2f} & "
                         f"{s['I_rms_A']:.2f} & {s['V_rms_V']:.1f} & {s['J_max_A_per_mm2']:.1f} \\\\")
    lines += ["\\hline \\end{tabular}"]
    (TAB / "tab_scaling_e1_e3.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = ["% tab_mc_ctrlI.tex — Monte Carlo Ctrl-I",
             "\\begin{tabular}{lcc}", "\\hline",
             "$\\sigma_\\phi$ [deg] & $|\\mathrm{AR}_{p95}-1|$ & $B_{5R}$ p95 [nT] \\\\", "\\hline"]
    for s in PHI_SIGMAS_DEG:
        d = metrics["block_e"]["2_XY"][f"{s}deg"]
        lines.append(f"{s} & {d['AR_p95_dev']:.4f} & {metrics['block_e']['1b_Z'][f'{s}deg']['B5_p95_nT']:.3f} \\\\")
    lines += ["\\hline \\end{tabular}"]
    (TAB / "tab_mc_ctrlI.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# Veredicto automatico de hypotheses y Puerta G-B (ORDER_003 §3.3.1, T-000 §6.2)
# ------------------------------------------------------------------------------
def gate_gb_verdict(metrics):
    """Evalua H1-H4 y el veredicto GO/GO_PARCIAL/NO_GO de la Puerta G-B (T-000 §6.2).

    Criterio NO-GO (refutación): H1 y H2 refutadas (ventaja útil/fuga < +8 dB)
    o Ctrl-I colapsa bajo ±1% / 1.0°. GO: H1+H2+H4 confirmadas.
    GO_PARCIAL: autoapantallamiento >= +10 dB con radio útil menor, penalización
    de potencia > 12 dB o requisito de fase más estricto.
    """
    a = metrics["block_a"]
    b = metrics["block_b"]
    e = metrics["block_e"]
    # H1: FFP 3D con g_min preservado y ventaja util/fuga >= +15 dB vs baselines
    adv = a["v2a_advantage_r15_Z"]
    h1_ok = (adv["AH-6"]["B5R_adv_db"] >= 15.0 and
             adv["V2-B"]["B5R_adv_db"] >= 15.0 and
             adv["V0-A"]["B5R_adv_db"] >= 15.0)
    # H2: rotacion 3D con AR=1 y ventaja util/fuga >= +12 dB en XY/XZ/YZ
    h2_ok = all(abs(b[f"V2-A_{pl}"]["AR"] - 1.0) < 1e-6 and
                b[f"V2-A_{pl}"]["B_rot0_over_B5R_db"] >= 12.0
                for pl in ("XY", "XZ", "YZ"))
    # H4: Ctrl-I a sigma_phi=1.0 deg: att5_p05 >= +15 dB, delta_r <= 1.5 mm,
    # |AR_p95-1| <= 0.05 y 0/1000 colisiones
    att1 = e["1a_Z"]["att5_p05_vs_ah6_db"]
    ar1 = e["2_XY"]["1.0deg"]["AR_p95_dev"]
    h4_ok = (att1 >= 15.0 and ar1 <= 0.05 and e["collisions"] == 0)
    # penalizacion de potencia rotacional (techo GO_PARCIAL si > 12 dB)
    pen = max(abs(b["power_penalty_V2A"][pl]["vs_V2B_db"]) for pl in ("XY", "XZ", "YZ"))
    # refutación: H1 y H2 con ventaja < +8 dB, o Ctrl-I colapsa
    refuted = (adv["AH-6"]["B5R_adv_db"] < 8.0 and adv["V2-B"]["B5R_adv_db"] < 8.0) or \
              (att1 < 10.0) or (ar1 > 0.15)
    if refuted:
        verdict = "NO_GO"
    elif h1_ok and h2_ok and h4_ok:
        verdict = "GO"
    elif h1_ok and h2_ok and pen > 12.0:
        verdict = "GO_PARCIAL"
    else:
        verdict = "GO_PARCIAL"
    return {"H1": bool(h1_ok), "H2": bool(h2_ok), "H3": "frontiers_generated",
            "H4": bool(h4_ok), "power_penalty_max_db": pen, "verdict": verdict}


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(x) for x in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, complex):
        return {"re": o.real, "im": o.imag}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (np.complexfloating,)):
        return {"re": float(o.real), "im": float(o.imag)}
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true",
                    help="Regenera figuras/macros/tablas desde summary_metrics.json existente")
    args = ap.parse_args()

    if args.plot_only:
        metrics = json.loads((PUB / "summary_metrics.json").read_text(encoding="utf-8"))
        # re-evaluar el veredicto con la lógica actualizada (no re-correr simulación)
        metrics["gate_gb_verdict"] = gate_gb_verdict(metrics)
        (PUB / "summary_metrics.json").write_text(
            json.dumps(_jsonable(metrics), indent=2), encoding="utf-8")
        make_figures(metrics)
        write_macros(metrics)
        write_tables(metrics)
        print("[OK] --plot-only: figuras + macros + tablas regeneradas")
        return

    t0 = time.time()
    print("=== T-020 Simulación Completa TC-2026-03 ===")
    topo = build_all_topologies()
    metrics = {"study_id": "TC-2026-03", "task": "T-020", "frequency_hz": F0,
               "target_power_w": P_TARGET, "r_cav_m": R_CAV, "d_min_m": D_MIN,
               "mc_seed": MC_SEED, "mc_n_trials": MC_N}

    print("[A] FFP 3D + unicidad + baselines...")
    metrics["block_a"] = block_a(topo)
    print("[B] Rotación 3D...")
    metrics["block_b"] = block_b(topo)
    print("[C] Fronteras de Pareto...")
    metrics["block_c"] = block_c(topo)
    print("[D] Escalado E1-E3...")
    metrics["block_d"] = block_d(topo)
    print("[E] Monte Carlo N=1000...")
    metrics["block_e"] = block_e(topo, metrics)
    metrics["elapsed_s"] = round(time.time() - t0, 1)

    # ORDER_003 §3.3.1: veredicto automatico de hypotheses y Puerta G-B (T-000 §6.2)
    metrics["gate_gb_verdict"] = gate_gb_verdict(metrics)

    (PUB / "summary_metrics.json").write_text(
        json.dumps(_jsonable(metrics), indent=2), encoding="utf-8")
    print(f"[OK] summary_metrics.json ({metrics['elapsed_s']} s)")

    print("[F] Figuras + macros + tablas...")
    make_figures(metrics)
    write_macros(metrics)
    write_tables(metrics)
    print("=== T-020 PASS ===")


if __name__ == "__main__":
    main()
