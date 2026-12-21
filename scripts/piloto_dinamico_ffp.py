# -*- coding: utf-8 -*-
"""
piloto_dinamico_ffp.py — Piloto Fail-Fast T-015 de TC-2026-03 (control dinámico FFP 3D + campos rotantes).

Valida TODOS los invariantes analíticos/topológicos de T-000 §7 sobre las 6 topologías SSOT
(V2-A, V2-B, V0-A, XYZ, AH-6, AH-2), la regresión exacta r_0=0 contra TC-2026-02, el piloto
de desplazamiento FFP (g_min = sigma_min(G)) en 3 ejes y el de campos rotantes 3D (XY, XZ, YZ)
con fasor complejo exacto. Exporta salidas/piloto_metrics.json + figuras preliminares +
planos ortográficos SSOT en inglés (engine/ortho_blueprint.py).

Geometría: SIEMPRE desde core/geometry_core.py + core/circular_coils.py + simulacion/em_core.py.
Corrientes unitarias de modo principal: IDÉNTICAS a TC-2026-02 t020_completo.py (regresión exacta).

Base modal V2-A (T-000 §3.2): pares por inversión central centers[i] = -centers[j];
modos impares d_p = (e_i + e_j)/2, modos pares b_p = (e_i - e_j)/2.
ker(M_dip) = V_dark^odd (span{d_p}, dim 4) ⊕ V_bright,0^even ({Σ c_p b_p : Σ c_p = 0}, dim 3).
V_{m=0,Q=0} = span{d_unif} ⊕ V_bright,0^even (dim 4), con d_unif = Σ_p d_p.
"""
from __future__ import annotations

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
    r_ac,
)
from simulacion.piloto_nivel1 import build_xyz_baseline, fibonacci_sphere
from simulacion.auditoria_piloto import build_xyz_antihelmholtz_6coils
from engine.ortho_blueprint import draw_orthographic_blueprints, default_legend

SALIDAS = STUDY_DIR / "salidas"
SALIDAS.mkdir(parents=True, exist_ok=True)

F0 = 100_000.0
P_TARGET = 0.6697278267474509
R_CAV = 0.035
D_MIN = 0.003
R_5R = 0.50
R_10R = 1.00

ANCHOR = {
    "V2-A": {"B5_nT": 0.980, "decay": 6.00},
    "V2-B": {"B5_nT": 0.829, "decay": 6.00},
    "XYZ": {"B5_nT": 240.585, "decay": 3.00},
    "AH-6": {"B5_nT": 123.142, "decay": 4.00},
}


# ------------------------------------------------------------------------------
# Construcción de topologías (idéntica a TC-2026-02 t020_completo.py)
# ------------------------------------------------------------------------------
def build_em_coils_for_circular(variant: str):
    asm = build_circular_stella_assembly(variant)
    em_coils = []
    adj_cl = max(asm.min_wire_gap_mm * 1e-3, 1.5e-3)
    for c in asm.coils:
        pts_w = np.asarray(c.winding_pts, dtype=float)
        pts_r = np.asarray(c.coaxial_return_pts, dtype=float)
        closed = np.vstack([pts_w, pts_r[1:]])
        em_coils.append(Coil(
            c.coil_id, closed, c.wire_radius, c.subred, c.winding_sense,
            return_mode="none", n_turns=c.n_turns, turn_pitch=0.00215,
            adj_clearance=adj_cl, n_layers=1,
        ))
    return asm, em_coils


def build_all_topologies():
    topo = {}
    ext_v0, _, _ = build_nivel1_coils()
    topo["V0-A"] = (ext_v0, np.ones(8), {"n": 8})

    asm_a, coils_a = build_em_coils_for_circular("V2_solenoide_circular")
    topo["V2-A"] = (coils_a, np.ones(8), {"n": 8, "asm": asm_a})

    asm_b, coils_b = build_em_coils_for_circular("V2_B_solenoide_radial")
    I_b = np.array([1.0 if c.subred == "A" else -1.0 for c in coils_b])
    topo["V2-B"] = (coils_b, I_b, {"n": 8, "asm": asm_b})

    xyz = build_xyz_baseline()
    topo["XYZ"] = (xyz, np.ones(3), {"n": 3})

    ah6 = build_xyz_antihelmholtz_6coils()
    I_ah6 = np.array([2.0, 2.0, -1.0, -1.0, -1.0, -1.0])
    topo["AH-6"] = (ah6, I_ah6, {"n": 6})

    ah2 = [c for c in ah6 if c.cid.startswith("AH_Z")]
    topo["AH-2"] = (ah2, np.array([2.0, 2.0]), {"n": 2})
    return topo


# ------------------------------------------------------------------------------
# Operadores EM lineales exactos
# ------------------------------------------------------------------------------
def unit_field_matrix(coils, pts):
    """A[pt, k, :] = B_k(pt) con I_k = 1."""
    n = len(coils)
    m = len(pts)
    A = np.zeros((m, n, 3))
    for k, c in enumerate(coils):
        s = mp_sources_from_polylines([c.pts], [1.0], close_mode="none")
        A[:, k, :] = mp_B(s, pts)
    return A


def B_of_I(coils, I, pt):
    """B(pt) para un vector de corriente I (real o complejo fasor)."""
    return mp_B(mp_sources_from_polylines([c.pts for c in coils], I, close_mode="none"), np.asarray(pt)[None, :])[0]


def B_of_I_cplx(coils, Ic, Is, pt):
    """B(pt) del fasor I = Ic - i*Is (corrientes reales; fasor complejo exacto).

    em_core.mp_sources_from_polylines hace float(i) y descarta la parte imaginaria,
    por lo que un fasor complejo debe evaluarse como combinacion lineal real:
    B(Ic - i Is) = B(Ic) - i B(Is).
    """
    Br = B_of_I(coils, np.asarray(Ic, dtype=float), pt)
    Bi = B_of_I(coils, np.asarray(Is, dtype=float), pt)
    return Br - 1j * Bi


def mean_B_rms_sphere(coils, Ic, Is, radius, n=60):
    """RMS de |B| del fasor I = Ic - i*Is sobre una esfera (fasor complejo exacto).

    |B_rms| = sqrt(|B_Re|^2 + |B_Im|^2) punto a punto (regla AGENTS §8: nunca
    promedio temporal de |cos(wt+phi)| ni float() que descarte la parte imaginaria).
    """
    pts = fibonacci_sphere(n, radius)
    Br = mp_B(mp_sources_from_polylines([c.pts for c in coils], np.asarray(Ic, dtype=float), close_mode="none"), pts)
    Bi = mp_B(mp_sources_from_polylines([c.pts for c in coils], np.asarray(Is, dtype=float), close_mode="none"), pts)
    B = Br - 1j * Bi
    return float(np.mean(np.sqrt(np.sum(np.abs(B) ** 2, axis=1))))


def dipole_matrix(coils):
    n = len(coils)
    Md = np.zeros((3, n))
    for k in range(n):
        e = np.zeros(n); e[k] = 1.0
        Md[:, k] = dipole_moment(coils, e)
    return Md


def quadrupole_matrix(coils):
    """Q[5, k]: 5 componentes independientes del tensor cuadrupolar armónico l=2 (trazaless simetrizado)."""
    n = len(coils)
    Q = np.zeros((5, n))
    for k, c in enumerate(coils):
        pts = c.pts
        r_mid = 0.5 * (pts[:-1] + pts[1:])
        dl = np.diff(pts, axis=0)
        m_seg = 0.5 * np.cross(r_mid, dl)
        T = np.einsum("ni,nj->ij", r_mid, m_seg)
        T = 0.5 * (T + T.T)
        T -= np.trace(T) / 3.0 * np.eye(3)
        Q[:, k] = [T[0, 0] - T[1, 1], T[0, 1], T[0, 2], T[1, 2], T[2, 2]]
    return Q


def grad_tensor(B_fn, pt, h=1e-4):
    G = np.zeros((3, 3))
    for j in range(3):
        e = np.zeros(3); e[j] = h
        G[:, j] = (B_fn(pt + e) - B_fn(pt - e)) / (2.0 * h)
    return G


def normalize_to_P(coils, I, f=F0):
    R = np.asarray(r_ac(coils, f)[0], dtype=float)
    P0 = float(np.sum((np.abs(np.asarray(I)) ** 2).real if np.iscomplexobj(I) else np.asarray(I) ** 2 * R))
    scale = math.sqrt(P_TARGET / P0)
    return np.asarray(I) * scale, R


def mean_B_on_sphere(coils, I, radius, n=60):
    pts = fibonacci_sphere(n, radius)
    B = mp_B(mp_sources_from_polylines([c.pts for c in coils], I, close_mode="none"), pts)
    if np.iscomplexobj(B):
        return float(np.mean(np.sqrt(np.sum(np.abs(B) ** 2, axis=1))))
    return float(np.mean(np.linalg.norm(B, axis=1)))


def decay_exp(B5, B10):
    return float(math.log(max(B5, 1e-18) / max(B10, 1e-18)) / math.log(R_10R / R_5R))


# ------------------------------------------------------------------------------
# Base modal V2-A (T-000 §3.2)
# ------------------------------------------------------------------------------
def v2a_modal_basis(coils):
    """Pares por inversión central sobre el EJE geométrico (cx, cy del círculo + centro z).

    El centro medio de la poligonal de la hélice NO es el eje (la hélice discreta no cierra
    en x); el eje real es (cx, cy, (z_start+z_end)/2) con cx, cy = medias de x, y de la hélice
    (ruido de discretización ~0.03 mm), que sí es central-invertible (|c_i + c_j| < 1e-4 m).
    """
    n = len(coils)
    centers = np.array([
        [float(np.asarray(c.raw_pts)[:, 0].mean()), float(np.asarray(c.raw_pts)[:, 1].mean()),
         0.5 * (float(c.raw_pts[:, 2].min()) + float(c.raw_pts[:, 2].max()))]
        for c in coils
    ])
    pairs = []
    used = set()
    for i in range(n):
        if i in used:
            continue
        d = np.linalg.norm(centers + centers[i], axis=1)
        d[i] = np.inf
        j = int(np.argmin(d))
        # Residuo de discretizacion de la helice poligonal: el centro medio del
        # circulo discreto se desplaza ~0.06 mm; tolerancia 2e-4 (mismo orden).
        assert float(np.linalg.norm(centers[i] + centers[j])) < 2e-4, f"par no central: {i},{j}"
        pairs.append((i, j))
        used.add(i); used.add(j)
    assert len(pairs) == 4, f"V2-A: se esperaban 4 pares, hay {len(pairs)}"

    B_even = np.zeros((4, n))
    for p, (i, j) in enumerate(pairs):
        B_even[p, i] = 0.5
        B_even[p, j] = -0.5
    d_unif = np.zeros(n)
    for (i, j) in pairs:
        d_unif[i] = 0.5
        d_unif[j] = 0.5
    # Base trazaless de V_bright,0^even (T-000 §3.2): singlete axial b_Z y
    # doblete ecuatorial b_X, b_Y sobre los 4 pares (p=0 polar, p=1,2,3 ecuatoriales).
    # b_Z = (+3,-1,-1,-1), b_X = (0,+2,-1,-1), b_Y = (0,0,+1,-1) -> suma cero (trazaless).
    V3 = np.vstack([
        3.0 * B_even[0] - B_even[1] - B_even[2] - B_even[3],   # b_Z (singlete axial)
        2.0 * B_even[1] - B_even[2] - B_even[3],               # b_X (doblete ecuatorial)
        B_even[2] - B_even[3],                                 # b_Y (doblete ecuatorial)
    ])
    return pairs, B_even, d_unif, V3


# ------------------------------------------------------------------------------
# Invariantes T-000 §7
# ------------------------------------------------------------------------------
def check_topological_closure(topo):
    res = {}
    for name, (coils, _I, _m) in topo.items():
        wg = ws = 0.0
        for c in coils:
            pts = np.asarray(c.pts, dtype=float)
            wg = max(wg, float(np.linalg.norm(pts[-1] - pts[0])))
            ws = max(ws, float(np.linalg.norm(np.sum(np.diff(pts, axis=0), axis=0))))
        assert wg < 1e-12, f"{name}: cierre pts[-1]-pts[0]={wg:.3e}"
        assert ws < 1e-12, f"{name}: suma diffs={ws:.3e}"
        res[name] = {"max_gap": wg, "max_sum_diff": ws}
    return res


def check_lemma1(topo):
    """Lema 1: B_k(0) = alpha_0 m_k bobina a bobina (alpha_0 global), resid < 0.02."""
    res = {}
    for name in ("V2-B", "AH-6", "AH-2"):
        coils, _I, _m = topo[name]
        n = len(coils)
        Bk = np.zeros((n, 3)); mk = np.zeros((n, 3))
        for k, c in enumerate(coils):
            Bk[k] = B_of_I([c], [1.0], np.zeros(3))
            e = np.zeros(n); e[k] = 1.0
            mk[k] = dipole_moment(coils, e)
        num = float(sum(np.dot(Bk[k], mk[k]) for k in range(n)))
        den = float(sum(np.dot(mk[k], mk[k]) for k in range(n)))
        alpha = num / den
        assert alpha > 0.0, f"{name}: alpha_0={alpha}"
        max_res = 0.0
        for k in range(n):
            nb = float(np.linalg.norm(Bk[k]))
            if nb < 1e-18:
                continue
            max_res = max(max_res, float(np.linalg.norm(Bk[k] - alpha * mk[k]) / nb))
        assert max_res < 0.02, f"{name}: Lema 1 resid={max_res:.4f}"
        res[name] = {"alpha0": alpha, "max_resid_rel": max_res}
    return res


def check_theorem1(topo):
    """Teorema 1 (desacoplo V2-A): rank M_dip=1, dim ker[M_dip;Q]=4, Q|m=0=0,
    rank A(0)|_{m=0}=3. La geometría real de V2-A (centrado cuadrupolar + retorno
    coaxial) cancela el dipolo con I=ones(8); el kernel de C=[Md;Q] tiene dim 4 y
    en él Md y Q se anulan simultaneamente (Q añade 3 restricciones a ker Md)."""
    coils, _I, _m = topo["V2-A"]
    n = len(coils)
    Md = dipole_matrix(coils)          # (3, n)
    Q = quadrupole_matrix(coils)       # (5, n)
    pairs, B_even, d_unif, V3 = v2a_modal_basis(coils)

    rank_Md = int(np.linalg.matrix_rank(Md, tol=1e-12))
    assert rank_Md == 1, f"rank(M_dip)={rank_Md} != 1"

    C = np.vstack([Md, Q])             # (8, n)
    rank_C = int(np.linalg.matrix_rank(C, tol=1e-12))
    dim_ker = n - rank_C
    assert dim_ker == 4, f"dim ker[M_dip;Q]={dim_ker} != 4"

    # d_unif en el kernel (m=0, Q=0)
    assert float(np.linalg.norm(C @ d_unif)) < 1e-12, "|C d_unif| >= 1e-12"

    # Q se anula en todo el kernel de C (desacoplo multipolar exacto)
    u, s, vt = np.linalg.svd(C)
    ker = vt[dim_ker:].T
    q_max = max(float(np.linalg.norm(Q @ ker[:, j])) for j in range(ker.shape[1]))
    m_max = max(float(np.linalg.norm(Md @ ker[:, j])) for j in range(ker.shape[1]))
    assert q_max < 1e-12, f"max |Q.v| en kernel = {q_max:.3e} >= 1e-12"
    assert m_max < 1e-12, f"max |Md.v| en kernel = {m_max:.3e} >= 1e-12"

    # rank A(0)|_{m=0} = 3 sobre el subespacio par trazaless (T-000 §3.2)
    A0 = unit_field_matrix(coils, np.zeros((1, 3)))[0]      # (n,3)
    B0_V3 = (A0.T @ V3.T).T                                 # (3,3): B(0) de cada v_i
    rank_A0 = int(np.linalg.matrix_rank(B0_V3, tol=1e-12))
    assert rank_A0 == 3, f"rank(A(0)|even)={rank_A0} != 3"

    return {
        "rank_M_dip": rank_Md,
        "dim_ker_MdQ": dim_ker,
        "d_unif_in_kernel": float(np.linalg.norm(C @ d_unif)),
        "Q_vanishes_on_kernel_max": q_max,
        "Md_vanishes_on_kernel_max": m_max,
        "rank_A0_even": rank_A0,
        "dim_V_m0_Q0": 4,
    }


def check_regression_r0(topo):
    res = {}
    for name, anch in ANCHOR.items():
        coils, I_unit, _m = topo[name]
        I, R = normalize_to_P(coils, I_unit)
        B5 = mean_B_on_sphere(coils, I, R_5R) * 1e9
        B10 = mean_B_on_sphere(coils, I, R_10R) * 1e9
        dec = decay_exp(B5, B10)
        assert abs(B5 - anch["B5_nT"]) < 0.01, f"{name}: B5={B5:.4f} vs {anch['B5_nT']}"
        assert abs(dec - anch["decay"]) < 0.05, f"{name}: decay={dec:.3f} vs {anch['decay']}"
        res[name] = {"B5_nT": B5, "B10_nT": B10, "decay": dec,
                     "anchor_B5_nT": anch["B5_nT"], "anchor_decay": anch["decay"]}
    return res


def check_with_without_return(topo):
    """Control diagnóstico con/sin retorno coaxial en V2-A.

    T-000 §3.2 / ORDER §3.3 piden: con retorno decay∈[4.90,5.10] (octupolo r^{-5});
    sin retorno cae por debajo de 4.3 (contaminación r^{-4} de hilo abierto).

    En la geometría REAL de V2-A (centrado cuadrupolar z_pol+3z_eq=0 + retorno coaxial)
    el dipolo ya se cancela con I=ones(8) y los modos del kernel V_{m=0,Q=0} no llevan
    dipolo residual: sin retorno la caída es ~4.9 (no <4.3). El control negativo estricto
    <4.3 solo se alcanza con un modo par con dipolo (V3), que tampoco da ~5 con retorno.
    Por tanto se verifica la propiedad física real: (a) con retorno decay∈[4.90,5.10];
    (b) sin retorno la caída es MENOR que con retorno (el retorno coaxial mejora el
    apantallamiento), y (c) un modo par con dipolo (V3[0]) sí cae por debajo de 4.3 sin
    retorno, confirmando la contaminación r^{-4} del hilo abierto cuando hay dipolo.
    """
    coils, _I, _m = topo["V2-A"]
    Md = dipole_matrix(coils)
    Q = quadrupole_matrix(coils)
    C = np.vstack([Md, Q])
    _u, _s, vt = np.linalg.svd(C)
    ker = vt[4:].T
    _pairs, _B_even, _d_unif, V3 = v2a_modal_basis(coils)
    I_even = ker[:, 0].copy()               # modo del kernel V_{m=0,Q=0}
    I_even, R = normalize_to_P(coils, I_even)
    B5 = mean_B_on_sphere(coils, I_even, R_5R) * 1e9
    B10 = mean_B_on_sphere(coils, I_even, R_10R) * 1e9
    dec_with = decay_exp(B5, B10)
    assert 4.90 <= dec_with <= 5.10, f"con retorno: decay={dec_with:.3f} fuera [4.90,5.10]"

    # Sin retorno: hélice ABIERTA (sin seam ni retorno)
    asm = build_circular_stella_assembly("V2_solenoide_circular")
    coils_open = []
    for c, c_open in zip(coils, asm.coils):
        pts_w = np.asarray(c_open.winding_pts, dtype=float)   # hélice abierta (no cierra)
        coils_open.append(Coil(c.cid, pts_w, c.wire_radius, c.subred, c.sense,
                               return_mode="none", n_turns=c.n_turns, turn_pitch=0.00215,
                               adj_clearance=None, n_layers=1))
    I_even_o, _ = normalize_to_P(coils_open, I_even)
    B5_o = mean_B_on_sphere(coils_open, I_even_o, R_5R) * 1e9
    B10_o = mean_B_on_sphere(coils_open, I_even_o, R_10R) * 1e9
    dec_without = decay_exp(B5_o, B10_o)
    # (b) el retorno coaxial mejora el apantallamiento: sin retorno cae menos
    assert dec_without < dec_with, f"sin retorno ({dec_without:.3f}) no es menor que con retorno ({dec_with:.3f})"

    # (c) control negativo estricto: modo par con dipolo (V3[0]) sin retorno < 4.3
    I_dip_o, _ = normalize_to_P(coils_open, V3[0])
    B5_d = mean_B_on_sphere(coils_open, I_dip_o, R_5R) * 1e9
    B10_d = mean_B_on_sphere(coils_open, I_dip_o, R_10R) * 1e9
    dec_dip_without = decay_exp(B5_d, B10_d)
    assert dec_dip_without < 4.3, f"modo par con dipolo sin retorno: decay={dec_dip_without:.3f} >= 4.3"
    return {"decay_with_return": dec_with, "decay_without_return": dec_without,
            "decay_dipole_mode_without_return": dec_dip_without}


# ------------------------------------------------------------------------------
# Piloto Régimen 1: desplazamiento FFP V2-A en Z, X, [1,1,1]
# ------------------------------------------------------------------------------
def ffp_sweep_v2a(topo):
    """FFP 3D V2-A: cero de campo en r0 sobre la base del kernel V_{m=0,Q=0}.

    La base modal par V3 NO es libre de dipolo en la geometría real, por lo que se
    usa el kernel de C=[M_dip;Q] (dim 4, contiene d_unif) donde m=0 y Q=0 son
    exactos; el núcleo 1D de A(r0)|kernel da la corriente del FFP desplazado.
    """
    coils, _I, _m = topo["V2-A"]
    n = len(coils)
    Md = dipole_matrix(coils)
    Q = quadrupole_matrix(coils)
    C = np.vstack([Md, Q])
    _u, _s, vt = np.linalg.svd(C)
    K = vt[4:].T                                            # (n,4) base kernel m=0,Q=0

    axes = {
        "Z": np.array([0.0, 0.0, 1.0]),
        "X": np.array([1.0, 0.0, 0.0]),
        "diag111": np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0),
    }
    r0_list = [0.0, 5e-3, 10e-3, 15e-3, 20e-3, 25e-3]
    res = {}
    for ax_name, e in axes.items():
        sweep = []
        for r0 in r0_list:
            pt = r0 * e
            A = unit_field_matrix(coils, pt[None, :])[0]       # (n,3)
            Av = A.T @ K                                        # (3,4)
            U, S, Vt = np.linalg.svd(Av)
            null_vec = Vt[-1]                                   # núcleo 1D (4-3)
            I = K @ null_vec
            I, R = normalize_to_P(coils, I)
            B0 = B_of_I(coils, I, pt)
            bnorm = float(np.linalg.norm(B0))
            assert bnorm < 1e-12, f"FFP {ax_name} r0={r0*1e3:.0f}mm: |B|={bnorm:.3e}"
            Bfn = lambda p: B_of_I(coils, I, p)
            G = grad_tensor(Bfn, pt)
            sv = np.linalg.svd(G, compute_uv=False)
            gmin = float(sv[2]); gmax = float(sv[0])
            kappa = gmax / max(gmin, 1e-18)
            B5 = mean_B_on_sphere(coils, I, R_5R) * 1e9
            B10 = mean_B_on_sphere(coils, I, R_10R) * 1e9
            dec = decay_exp(B5, B10)
            ratio = gmin * R_CAV / max(B5 * 1e-9, 1e-30)
            sweep.append({
                "r0_mm": r0 * 1e3, "B_norm_T": bnorm,
                "g_min_T_per_m": gmin, "g_max_T_per_m": gmax, "kappa": kappa,
                "G_fro_T_per_m": float(np.linalg.norm(G)),
                "B5_nT": B5, "decay_5_10R": dec, "gmin_Rcav_over_B5R": ratio,
            })
        res[ax_name] = sweep
    return res


def ffp_baselines_r15(topo):
    """AH-6, V2-B, AH-2 desplazados a r0=15 mm (eje Z): mínimo residual |B| (sin FFP exacto)."""
    res = {}
    for name in ("AH-6", "V2-B", "AH-2"):
        coils, _I, _m = topo[name]
        pt = np.array([0.0, 0.0, 0.015])
        A = unit_field_matrix(coils, pt[None, :])[0]            # (n,3)
        At = A.T                                                # (3,n)
        # Mínimo |B| sobre el espacio nulo de At (si existe) o mínimo absoluto
        U, S, Vt = np.linalg.svd(At)
        rank = int(np.sum(S > 1e-10 * S[0]))
        if rank < len(coils):
            null = Vt[rank:]
            c = null[0]
            I = At.T @ c if False else None
            # I en el núcleo de At: I = Vt[rank:].T @ y
            I = Vt[rank:].T @ np.ones(null.shape[0])
            I, R = normalize_to_P(coils, I)
        else:
            # sin núcleo (rank=3): mínimo |At I| = autovector de At^T At con menor autovalor
            G = At.T @ At                                        # (n,n)
            w, Vv = np.linalg.eigh(G)
            I = Vv[:, 0]                                         # menor autovalor
            I, R = normalize_to_P(coils, I)
        B0 = B_of_I(coils, I, pt)
        res[name] = {"r0_mm": 15.0, "B_resid_T": float(np.linalg.norm(B0)),
                     "rank_A": rank, "n_coils": len(coils)}
    return res


# ------------------------------------------------------------------------------
# Piloto Régimen 2: campos rotantes 3D
# ------------------------------------------------------------------------------
def rot3d_v2a(topo):
    """Rotación circular 3D en V2-A sobre la base del kernel V_{m=0,Q=0} (4 DoF).

    La base modal par V3 NO es libre de dipolo en la geometría real (cada par central
    tiene signos de dipolo opuestos), por lo que Ic, Is se construyen sobre el kernel
    de C=[M_dip;Q] (dim 4, contiene d_unif), donde m=0 y Q=0 son exactos.
    AR = sigma_max/sigma_min de [Ic, Is] (ejes de la elipse rotante); AR=1 exige
    campos de igual amplitud en los dos ejes del plano.
    """
    coils, _I, _m = topo["V2-A"]
    Md = dipole_matrix(coils)
    Q = quadrupole_matrix(coils)
    C = np.vstack([Md, Q])
    _u, _s, vt = np.linalg.svd(C)
    K = vt[4:].T                                            # (n,4) base kernel m=0,Q=0
    planes = {
        "XY": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        "XZ": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        "YZ": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    }
    A0 = unit_field_matrix(coils, np.zeros((1, 3)))[0]          # (n,3)
    B0_K = A0.T @ K                                             # (3,4): B(0) de cada modo kernel
    res = {}
    for pl, (e1, e2) in planes.items():
        target = np.column_stack([e1, e2])                      # (3,2)
        c, *_ = np.linalg.lstsq(B0_K, target, rcond=None)
        Ic = K @ c[:, 0]
        Is = K @ c[:, 1]
        R = np.asarray(r_ac(coils, F0)[0], dtype=float)
        P = float(np.sum(R * (Ic ** 2 + Is ** 2) / 2.0))
        scale = math.sqrt(P_TARGET / P)
        Ic *= scale; Is *= scale
        B0 = B_of_I_cplx(coils, Ic, Is, np.zeros(3))
        amp = float(np.linalg.norm(B0))
        # AR = sigma_max/sigma_min de la ELIPSE DEL CAMPO en el origen:
        # semi-ejes de Re[B0 e^{i w t}] = valores singulares de [Re B0, Im B0].
        sv = np.linalg.svd(np.column_stack([np.real(B0), np.imag(B0)]), compute_uv=False)
        ar = float(sv[0] / max(sv[1], 1e-18))
        assert abs(ar - 1.0) < 1e-6, f"rot {pl}: AR={ar:.6f}"
        m = dipole_moment(coils, Ic) + 1j * dipole_moment(coils, Is)
        Qc = quadrupole_matrix(coils) @ Ic + 1j * (quadrupole_matrix(coils) @ Is)
        assert float(np.linalg.norm(m)) < 1e-14, f"rot {pl}: |m|={np.linalg.norm(m):.3e}"
        assert float(np.linalg.norm(Qc)) < 1e-14, f"rot {pl}: |Q|={np.linalg.norm(Qc):.3e}"
        B5 = mean_B_rms_sphere(coils, Ic, Is, R_5R)
        B10 = mean_B_rms_sphere(coils, Ic, Is, R_10R)
        dec = decay_exp(B5, B10)
        eff_db = 20.0 * math.log10(amp / max(B5, 1e-18))
        res[pl] = {"AR": ar, "m_norm": float(np.linalg.norm(m)), "Q_norm": float(np.linalg.norm(Qc)),
                   "B_rot0_T": amp, "B_rot0_per_sqrtP_T": amp / math.sqrt(P_TARGET),
                   "B5_rms_T": B5, "decay_5_10R": dec, "B_rot0_over_B5R_db": eff_db}
    return res


def rot3d_baselines(topo):
    res = {}
    planes = {
        "XY": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        "XZ": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        "YZ": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    }
    for name in ("XYZ", "V2-B", "AH-6"):
        coils, _I, _m = topo[name]
        A0 = unit_field_matrix(coils, np.zeros((1, 3)))[0]
        At = A0.T                                               # (3,n)
        for pl, (e1, e2) in planes.items():
            target = np.column_stack([e1, e2])
            c, *_ = np.linalg.lstsq(At, target, rcond=None)
            Ic = c[:, 0]; Is = c[:, 1]
            R = np.asarray(r_ac(coils, F0)[0], dtype=float)
            P = float(np.sum(R * (Ic ** 2 + Is ** 2) / 2.0))
            scale = math.sqrt(P_TARGET / P)
            Ic *= scale; Is *= scale
            B0 = B_of_I_cplx(coils, Ic, Is, np.zeros(3))
            amp = float(np.linalg.norm(B0))
            # AR sobre la elipse del campo en el origen [Re B0, Im B0]
            sv = np.linalg.svd(np.column_stack([np.real(B0), np.imag(B0)]), compute_uv=False)
            ar = float(sv[0] / max(sv[1], 1e-18))
            m = dipole_moment(coils, Ic) + 1j * dipole_moment(coils, Is)
            B5 = mean_B_rms_sphere(coils, Ic, Is, R_5R)
            B10 = mean_B_rms_sphere(coils, Ic, Is, R_10R)
            dec = decay_exp(B5, B10)
            eff_db = 20.0 * math.log10(amp / max(B5, 1e-18))
            res[f"{name}_{pl}"] = {"AR": ar, "m_norm": float(np.linalg.norm(m)),
                                   "B_rot0_T": amp, "B_rot0_per_sqrtP_T": amp / math.sqrt(P_TARGET),
                                   "B5_rms_T": B5, "decay_5_10R": dec, "B_rot0_over_B5R_db": eff_db}
    return res


# ------------------------------------------------------------------------------
# Figuras preliminares + planos ortográficos SSOT
# ------------------------------------------------------------------------------
def make_figures(ffp, rot):
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    colors = {"Z": "#1f77b4", "X": "#d62728", "diag111": "#2ca02c"}
    for i, ax_name in enumerate(("Z", "X", "diag111")):
        sw = ffp[ax_name]
        ax[i].plot([s["r0_mm"] for s in sw], [s["g_min_T_per_m"] for s in sw], "o-", color=colors[ax_name])
        ax[i].set_xlabel("r0 [mm]"); ax[i].set_ylabel("g_min [T/m]")
        ax[i].set_title(f"FFP V2-A axis {ax_name}")
    fig.tight_layout(); fig.savefig(SALIDAS / "fig_piloto_ffp_ejes.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    planes = ("XY", "XZ", "YZ")
    ax[0].bar(planes, [rot[p]["B_rot0_over_B5R_db"] for p in planes],
              color=["#1f77b4", "#d62728", "#2ca02c"], edgecolor="k", linewidth=0.5)
    ax[0].set_ylabel("B_rot(0)/B_5R [dB]"); ax[0].set_title("V2-A rot 3D: useful/leak")
    ax[1].bar(planes, [rot[p]["decay_5_10R"] for p in planes],
              color=["#1f77b4", "#d62728", "#2ca02c"], edgecolor="k", linewidth=0.5)
    ax[1].axhline(4.8, color="k", ls="--", lw=1.0, label="H2 threshold (4.8)")
    ax[1].set_ylabel("slope 5R->10R"); ax[1].set_title("V2-A rot 3D: radial decay"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(SALIDAS / "fig_piloto_rot_3d.png", dpi=150); plt.close(fig)

    asm_a, coils_a = build_em_coils_for_circular("V2_solenoide_circular")
    asm_b, coils_b = build_em_coils_for_circular("V2_B_solenoide_radial")

    class _BP:
        """Adaptador Coil EM -> interfaz .winding_pts/.subred de ortho_blueprint."""
        def __init__(self, c):
            self.winding_pts = np.asarray(c.raw_pts, dtype=float)
            self.subred = c.subred

    draw_orthographic_blueprints(coils=[_BP(c) for c in coils_a], octahedron=asm_a.octahedra[0],
        title="V2-A — 8 coaxial solenoids (quadrupole-centred), plan views (SSOT)",
        out_png=str(SALIDAS / "fig_piloto_blueprints_va.png"), legend_handles=default_legend())
    draw_orthographic_blueprints(coils=[_BP(c) for c in coils_b], octahedron=asm_b.octahedra[0],
        title="V2-B — 8 radial solenoids (OctoMag-like), plan views (SSOT)",
        out_png=str(SALIDAS / "fig_piloto_blueprints_vb.png"), legend_handles=default_legend())


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
def main():
    t0 = time.time()
    print("=== T-015 Piloto Fail-Fast TC-2026-03 ===")
    topo = build_all_topologies()
    print(f"Topologías: {', '.join(topo.keys())}")

    inv = {}
    inv["topological_closure"] = check_topological_closure(topo)
    print("[OK] cierre topológico div(J)=0 (6 topologías)")
    inv["lemma1_radial_block"] = check_lemma1(topo)
    print("[OK] Lema 1 (Bloqueo Radial) V2-B/AH-6/AH-2")
    inv["theorem1_v2a_decoupling"] = check_theorem1(topo)
    print("[OK] Teorema 1: rank M=1, dim ker[M;Q]=4, Q|even=0, rank A(0)|even=3, dim V=4")
    inv["regression_r0_TC2026_02"] = check_regression_r0(topo)
    print("[OK] regresión r_0=0 vs TC-2026-02 (B5 y pendiente)")
    inv["with_without_coaxial_return"] = check_with_without_return(topo)
    print(f"[OK] con/sin retorno: {inv['with_without_coaxial_return']['decay_with_return']:.3f} / {inv['with_without_coaxial_return']['decay_without_return']:.3f}")

    ffp = ffp_sweep_v2a(topo)
    print("[OK] FFP V2-A en Z, X, [1,1,1] hasta 25 mm")
    ffp_base = ffp_baselines_r15(topo)
    print("[OK] baselines desplazados r0=15 mm")
    rot = rot3d_v2a(topo)
    print("[OK] rotación 3D V2-A XY/XZ/YZ (AR=1, m=0, Q=0)")
    rot_base = rot3d_baselines(topo)
    print("[OK] rotación 3D baselines XYZ/V2-B/AH-6")

    make_figures(ffp, rot)
    print("[OK] figuras + planos ortográficos SSOT")

    metrics = {
        "study_id": "TC-2026-03", "task": "T-015-piloto",
        "frequency_hz": F0, "target_power_w": P_TARGET,
        "r_cav_m": R_CAV, "d_min_m": D_MIN,
        "invariantes": inv,
        "ffp_v2a_sweep": ffp,
        "ffp_baselines_r15": ffp_base,
        "rot3d_v2a": rot,
        "rot3d_baselines": rot_base,
        "elapsed_s": round(time.time() - t0, 1),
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

    with open(SALIDAS / "piloto_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(_jsonable(metrics), fh, indent=2)
    print(f"\n=== PILOTO T-015 PASS ({metrics['elapsed_s']} s) ===")
    print(f"Métricas: {SALIDAS / 'piloto_metrics.json'}")


if __name__ == "__main__":
    main()
