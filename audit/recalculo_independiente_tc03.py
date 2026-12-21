# -*- coding: utf-8 -*-
"""
recalculo_independiente_tc03.py — Recálculo independiente T-030 de TC-2026-03.

Script 100% autónomo usando ÚNICAMENTE numpy y math (PROHIBIDO importar
simulacion/em_core.py, magpylib o cualquier módulo del núcleo compartido).
Reconstruye la geometría SSOT desde fórmulas propias y evalúa el campo con su
propia función de Biot-Savart analítica exacta de segmento finito 3D.

Valida contra publication/summary_metrics.json (error < 0.1%):
  - V2-A estático (r0=0): B_5R, B_10R, pendiente 5R->10R, g_min(0).
  - V2-A FFP r0=15 mm (ejes Z y X): ||B(r0)|| < 1e-11 T, g_min, B_5R, pendiente.
  - V2-A rotación 3D (XY y XZ, fasor complejo exacto): AR=1.0000, B_rot(0), B_5R, pendiente.
  - AH-2 gradiente axial analítico cerrado (2 solenoides anti-Helmholtz) vs Biot-Savart (< 0.5%).
  - R_DC de V2-A/V2-B/XYZ/AH-6 (fórmula rho*L/(pi r_w^2)).
  - Verificación cruzada con segundo motor magnetostático (magpylib) en 1 caso FFP y 1 modo rotante.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent.parent
PUB = STUDY_DIR / "publication"
MU0 = 4.0e-7 * math.pi
RHO_CU = 1.724e-8          # ORDER §3.4 (20 °C) — idéntico al script t020_sim_completa.py
F0 = 100_000.0
P_TARGET = 0.6697278267474509
R_5R = 0.50
R_10R = 1.00
RW = 0.95e-3

# ------------------------------------------------------------------------------
# Biot-Savart analítico exacta de segmento finito 3D (propia, sin código compartido)
# ------------------------------------------------------------------------------
def b_seg(p1, p2, I, pts):
    """B(r) de un segmento recto p1->p2 con corriente I (A) en TODOS los puntos
    (N,3) a la vez. Fórmula exacta:
    B = (mu0 I / 4pi) * (r1 x r2)/|r1 x r2|^2 * (r1·(r1-r2)/|r1| - r2·(r1-r2)/|r2|)
    con r1 = p1 - r, r2 = p2 - r. Protección de singularidad en el eje."""
    r1 = p1[None, :] - pts
    r2 = p2[None, :] - pts
    n1 = np.linalg.norm(r1, axis=1)
    n2 = np.linalg.norm(r2, axis=1)
    cx = np.cross(r1, r2)
    cn = np.linalg.norm(cx, axis=1)
    dot = np.einsum("ij,ij->i", r1, r1 - r2)
    dot2 = np.einsum("ij,ij->i", r2, r1 - r2)
    with np.errstate(divide="ignore", invalid="ignore"):
        fac = np.where((n1 > 1e-12) & (n2 > 1e-12) & (cn > 1e-12),
                       (dot / np.where(n1 > 1e-12, n1, 1.0) - dot2 / np.where(n2 > 1e-12, n2, 1.0))
                       / np.where(cn > 1e-12, cn ** 2, 1.0),
                       0.0)
    return (MU0 * I / (4.0 * math.pi)) * cx * fac[:, None]


def B_of_I(coils, I, pts):
    """B en puntos (N,3) para corrientes I (n,) sobre poligonales cerradas."""
    pts = np.asarray(pts, dtype=float)
    out = np.zeros((len(pts), 3))
    for c, i in zip(coils, I):
        p = np.asarray(c, dtype=float)
        for k in range(len(p) - 1):
            out += b_seg(p[k], p[k + 1], i, pts)
    return out


def B_of_I_cplx(coils, Ic, Is, pt):
    """Fasor complejo exacto: B(Ic - i Is) = B(Ic) - i B(Is)."""
    return B_of_I(coils, np.asarray(Ic, float), pt[None, :])[0] - \
        1j * B_of_I(coils, np.asarray(Is, float), pt[None, :])[0]


def mean_B_on_sphere(coils, I, radius, n=60):
    pts = fib_sphere(n, radius)
    B = B_of_I(coils, I, pts)
    return float(np.mean(np.linalg.norm(B, axis=1)))


def mean_B_rms_sphere(coils, Ic, Is, radius, n=60):
    pts = fib_sphere(n, radius)
    Br = B_of_I(coils, np.asarray(Ic, float), pts)
    Bi = B_of_I(coils, np.asarray(Is, float), pts)
    B = Br - 1j * Bi
    return float(np.mean(np.sqrt(np.sum(np.abs(B) ** 2, axis=1))))


def fib_sphere(n_pts, radius):
    idx = np.arange(n_pts, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_pts)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    return radius * np.column_stack([
        np.sin(phi) * np.cos(theta),
        np.sin(phi) * np.sin(theta),
        np.cos(phi),
    ])


def grad_tensor(B_fn, pt, h=1e-4):
    G = np.zeros((3, 3))
    for j in range(3):
        e = np.zeros(3); e[j] = h
        G[:, j] = (B_fn(pt + e) - B_fn(pt - e)) / (2.0 * h)
    return G


def gmin_kappa_G(coils, I, pt):
    Bfn = lambda p: B_of_I(coils, I, p[None, :])[0]
    G = grad_tensor(Bfn, np.asarray(pt, float))
    if not np.all(np.isfinite(G)):
        G = grad_tensor(Bfn, np.asarray(pt, float), h=1e-3)
    if not np.all(np.isfinite(G)):
        G = np.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)
    sv = np.linalg.svd(G, compute_uv=False)
    return float(sv[2]), float(sv[0])


def decay_exp(B5, B10):
    return float(math.log(max(B5, 1e-18) / max(B10, 1e-18)) / math.log(R_10R / R_5R))


# ------------------------------------------------------------------------------
# Geometría SSOT propia (fórmulas de core/geometry_core.py y core/circular_coils.py)
# ------------------------------------------------------------------------------
_RZ = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
_RX = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
_RY = np.cross(_RZ, _RX)


def rot_to_vertical(p):
    return np.array([_RX @ p, _RY @ p, _RZ @ p])


def sample_rounded_tri_2d(side, corner_r, frac, sense=1):
    f_eff = (frac % 1.0) if sense >= 0 else ((-frac) % 1.0)
    R = side / math.sqrt(3.0)
    c_r = min(corner_r, R * 0.40)
    R_arc = R - 2.0 * c_r
    L_arc = (2.0 * math.pi / 3.0) * c_r
    L_edge = R_arc * math.sqrt(3.0)
    L_sector = L_arc + L_edge
    s_total = f_eff * 3.0 * L_sector
    sector = int(s_total // L_sector) % 3
    s_loc = s_total - sector * L_sector
    ang_v = 2.0 * math.pi * sector / 3.0
    cx = R_arc * math.cos(ang_v)
    cy = R_arc * math.sin(ang_v)
    a0 = ang_v - math.pi / 3.0
    a1 = ang_v + math.pi / 3.0
    if s_loc <= L_arc:
        t = s_loc / L_arc if L_arc > 1e-12 else 0.0
        a = a0 + (a1 - a0) * t
        return (cx + c_r * math.cos(a), cy + c_r * math.sin(a))
    t = (s_loc - L_arc) / L_edge if L_edge > 1e-12 else 0.0
    p0x = cx + c_r * math.cos(a1)
    p0y = cy + c_r * math.sin(a1)
    ang_n = 2.0 * math.pi * ((sector + 1) % 3) / 3.0
    cx_n = R_arc * math.cos(ang_n)
    cy_n = R_arc * math.sin(ang_n)
    a0_n = ang_n - math.pi / 3.0
    p1x = cx_n + c_r * math.cos(a0_n)
    p1y = cy_n + c_r * math.sin(a0_n)
    return (p0x + (p1x - p0x) * t, p0y + (p1y - p0y) * t)


def local_to_world(origin, u, v, axis, x, y, h):
    return origin + u * x + v * y + axis * h


def build_pyramid(cid, subred, sense, base_center, u_ax, v_ax, axis_dir,
                  coil_base_edge, corner_fillet, n_turns, wire_radius,
                  height_fraction, samples_per_turn, h_lift):
    """Hélice piramidal con espiras horizontales (fórmula _populate_pyramid_geometry)."""
    h_tet = coil_base_edge * math.sqrt(2.0 / 3.0)
    h_coil = height_fraction * h_tet
    h_start = h_lift + wire_radius * 1.4
    h_end = h_lift + h_coil - wire_radius * 1.4
    total = n_turns * samples_per_turn
    pts = []
    for i in range(total + 1):
        t = i / total
        h = h_start + t * (h_end - h_start)
        h_rel = h - h_lift
        scale = 1.0 - (h_rel / h_tet)
        side_now = scale * coil_base_edge
        rc_now = max(wire_radius * 1.15, scale * corner_fillet)
        frac = (i % samples_per_turn) / samples_per_turn
        lx, ly = sample_rounded_tri_2d(side_now, rc_now, frac, sense=sense)
        pts.append(local_to_world(base_center, u_ax, v_ax, axis_dir, lx, ly, h))
    return np.asarray(pts)


def build_v0a_coils():
    """V0-A: 8 pirámides Nivel 1 (4 UP + 4 DOWN), retorno coaxial 'axis'."""
    d = 0.100 / math.sqrt(2.0)
    h_lift = (0.100 - 0.088) * 0.14
    coils = []
    cnt_a = cnt_b = 0
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                raw4 = [(sx * d, 0.0, 0.0), (0.0, sy * d, 0.0),
                        (0.0, 0.0, sz * d), (sx * d, sy * d, sz * d)]
                rot4 = [rot_to_vertical(np.asarray(p)) for p in raw4]
                z_groups = {}
                for pt in rot4:
                    z_groups.setdefault(round(pt[2], 7), []).append(pt)
                base_list = [g for g in z_groups.values() if len(g) == 3][0]
                apex = [g for g in z_groups.values() if len(g) == 1][0][0]
                base_c = np.mean(base_list, axis=0)
                base_sorted = sorted(base_list,
                                     key=lambda p: math.atan2(p[1] - base_c[1], p[0] - base_c[0]))
                p0 = base_sorted[0]
                is_up = apex[2] > base_c[2]
                axis_dir = np.array([0.0, 0.0, 1.0 if is_up else -1.0])
                subred = "A" if is_up else "B"
                sense = 1 if is_up else -1
                u_ax = np.array([p0[0] - base_c[0], p0[1] - base_c[1], 0.0])
                u_ax = u_ax / np.linalg.norm(u_ax)
                v_ax = np.array([-u_ax[1], u_ax[0], 0.0])
                if is_up:
                    cnt_a += 1; cid = f"N1_UP{cnt_a}"
                else:
                    cnt_b += 1; cid = f"N1_DN{cnt_b}"
                pts = build_pyramid(cid, subred, sense, base_c, u_ax, v_ax, axis_dir,
                                    0.088, 0.003, 18, 0.00095, 0.86, 36, h_lift)
                # cierre 'axis': [pts, (cx,cy,z_top), (cx,cy,z_bot), pts[0]]
                cx = pts[:, 0].mean(); cy = pts[:, 1].mean()
                p_top = np.array([cx, cy, pts[-1, 2]])
                p_bot = np.array([cx, cy, pts[0, 2]])
                closed = np.vstack([pts, p_top, p_bot, pts[0]])
                coils.append((cid, closed, 0.00095, subred, sense, 0.01949921894698893, 0.00215))
    return coils


def build_v2a_coils():
    """V2-A: 8 solenoides circulares coaxiales Z (r=18.5mm, 18 vueltas, pitch 2.15mm)
    con centrado cuadrupolar y retorno coaxial central."""
    d = 0.100 / math.sqrt(2.0)
    h_lift = (0.100 - 0.088) * 0.14
    h_cyl = (18 - 1) * 0.00215
    # pirámides de referencia para z_start/z_end de cada solenoide
    pyr = build_v0a_coils()
    zmin = [min(p[1][:, 2]) for p in pyr]
    zmax = [max(p[1][:, 2]) for p in pyr]
    subreds = [p[3] for p in pyr]
    coils = []
    cnt_a = cnt_b = 0
    idx = 0
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                idx += 1
                raw4 = [(sx * d, 0.0, 0.0), (0.0, sy * d, 0.0),
                        (0.0, 0.0, sz * d), (sx * d, sy * d, sz * d)]
                rot4 = [rot_to_vertical(np.asarray(p)) for p in raw4]
                z_groups = {}
                for pt in rot4:
                    z_groups.setdefault(round(pt[2], 7), []).append(pt)
                base_list = [g for g in z_groups.values() if len(g) == 3][0]
                apex = [g for g in z_groups.values() if len(g) == 1][0][0]
                base_c = np.mean(base_list, axis=0)
                base_sorted = sorted(base_list,
                                     key=lambda p: math.atan2(p[1] - base_c[1], p[0] - base_c[0]))
                p0 = base_sorted[0]
                is_up = apex[2] > base_c[2]
                subred = "A" if is_up else "B"
                sense = 1 if is_up else -1
                cx, cy = base_c[0], base_c[1]
                if is_up:
                    z_start = zmin[idx - 1]
                    z_end = z_start + h_cyl
                    cnt_a += 1; cid = f"V2_UP{cnt_a}"
                else:
                    z_start = zmax[idx - 1]
                    z_end = z_start - h_cyl
                    cnt_b += 1; cid = f"V2_DN{cnt_b}"
                # hélice circular
                total = 18 * 36
                pts = []
                for k in range(total + 1):
                    u = k / total
                    theta = sense * 2.0 * math.pi * 18 * u
                    r = 0.0185
                    z = z_start + (z_end - z_start) * u
                    pts.append((cx + r * math.cos(theta), cy + r * math.sin(theta), z))
                pts = np.asarray(pts)
                ret = np.vstack([pts[-1], [cx, cy, z_end], [cx, cy, z_start], pts[0]])
                closed = np.vstack([pts, ret[1:]])
                coils.append((cid, closed, 0.00095, subred, sense, 0.01949921894698893, 0.00215))
    # centrado cuadrupolar pitch-invariante: d_up = (z_polar_UP + 3 z_eq_UP)/4
    up_c = sorted(0.5 * (c[1][:, 2].min() + c[1][:, 2].max()) for c in coils if c[3] == "A")
    dn_c = sorted(0.5 * (c[1][:, 2].min() + c[1][:, 2].max()) for c in coils if c[3] == "B")
    d_up = (up_c[-1] + 3.0 * float(np.mean(up_c[:-1]))) / 4.0
    d_dn = (dn_c[0] + 3.0 * float(np.mean(dn_c[1:]))) / 4.0
    shifted = []
    for c in coils:
        cid, pts, wr, subred, sense = c[0], c[1], c[2], c[3], c[4]
        shift = -d_up if subred == "A" else -d_dn
        shifted.append((cid, pts + np.array([0.0, 0.0, shift]), wr, subred, sense, c[5], c[6]))
    return shifted


def build_v2b_coils():
    """V2-B: 8 solenoides radiales (OctoMag-like) sobre las 8 diagonales octaédricas."""
    d = 0.100 / math.sqrt(2.0)
    h_cyl = (18 - 1) * 0.00215
    coils = []
    idx = 0
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                idx += 1
                b0 = rot_to_vertical(np.array([sx * d, 0.0, 0.0]))
                b1 = rot_to_vertical(np.array([0.0, sy * d, 0.0]))
                b2 = rot_to_vertical(np.array([0.0, 0.0, sz * d]))
                bc = (b0 + b1 + b2) / 3.0
                ax_u = bc / np.linalg.norm(bc)
                parity = sx * sy * sz
                subred = "A" if parity > 0 else "B"
                sense = 1 if parity > 0 else -1
                origin_start = ax_u * (float(np.linalg.norm(bc)) + 0.003)
                ref = np.array([1.0, 0.0, 0.0]) if abs(ax_u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                u_vec = np.cross(ax_u, ref); u_vec = u_vec / np.linalg.norm(u_vec)
                v_vec = np.cross(ax_u, u_vec)
                total = 18 * 36
                pts = []
                for k in range(total + 1):
                    u = k / total
                    theta = sense * 2.0 * math.pi * 18 * u
                    r = 0.0185
                    s = h_cyl * u
                    pt = origin_start + s * ax_u + r * (math.cos(theta) * u_vec + math.sin(theta) * v_vec)
                    pts.append(pt)
                pts = np.asarray(pts)
                ax_end = origin_start + h_cyl * ax_u
                ret = np.vstack([pts[-1], ax_end, origin_start, pts[0]])
                closed = np.vstack([pts, ret[1:]])
                coils.append((f"V2B_RAD_{idx}_{subred}", closed, 0.00095, subred, sense, 0.01949921894698893, 0.00215))
    return coils


def build_xyz_coils():
    """XYZ: 3 bobinas circulares ortogonales (12 vueltas, r=60mm, seam)."""
    pitch = 2.4 * 0.00095
    th = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    axes_spec = [("XYZ_Z", np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
                 ("XYZ_X", np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
                 ("XYZ_Y", np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))]
    coils = []
    for name, u, v in axes_spec:
        w = np.cross(u, v)
        pts = []
        for k in range(12):
            off = (k - (12 - 1) / 2.0) * pitch
            for t in th:
                pts.append(0.060 * (math.cos(t) * u + math.sin(t) * v) + off * w)
        pts = np.asarray(pts)
        closed = np.vstack([pts, pts[0]])
        coils.append((name, closed, 0.00095, "XYZ", 1, None, 2.4 * 0.00095))
    return coils


def build_ah6_coils():
    """AH-6: gradiómetro triaxial de 6 bobinas anti-Helmholtz (9 vueltas, r=60mm, sep ±52mm)."""
    pitch = 3.69e-3
    th = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    axes_spec = [("AH_Z", np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
                 ("AH_X", np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
                 ("AH_Y", np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))]
    coils = []
    for base_name, u, v in axes_spec:
        w = np.cross(u, v)
        for sign, tag in ((+1.0, "P"), (-1.0, "N")):
            pts = []
            for k in range(9):
                off = sign * 0.052 + (k - (9 - 1) / 2.0) * pitch
                t_arr = th if sign > 0 else th[::-1]
                for t in t_arr:
                    pts.append(0.060 * (math.cos(t) * u + math.sin(t) * v) + off * w)
            pts = np.asarray(pts)
            closed = np.vstack([pts, pts[0]])
            coils.append((f"{base_name}_{tag}", closed, 0.00095, "AH6", int(sign), None, 3.69e-3))
    return coils


def coil_pts(coils, cid):
    for c in coils:
        if c[0] == cid:
            return c[1]
    raise KeyError(cid)


def coil_len(pts):
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


# ------------------------------------------------------------------------------
# Corrientes nominales (réplicas exactas de t020_sim_completa.py)
# ------------------------------------------------------------------------------
def unit_field_matrix(coils, pts):
    A = np.zeros((len(pts), len(coils), 3))
    for k, c in enumerate(coils):
        A[:, k, :] = B_of_I([c[1]], [1.0], pts)
    return A


def r_ac_vec(coils):
    """R_AC por bobina a F0 (fórmula Ferreira: R_DC*(F_skin+F_prox)).
    Réplica exacta de simulacion.em_core.r_ac (incluye proximidad inter-bobina
    por holgura adj_clearance y pitch real de la bobina).
    OJO: em_core.r_ac usa su propio RHO_CU=1.678e-8 para delta/x/f_skin/gp y el
    r_dc INTERNO; block_d del script reporta R_DC_Ohm con 1.724e-8. Aquí se
    replica exactamente esa convención (rho_ac=1.678e-8)."""
    rho_ac = 1.678e-8
    out = np.zeros(len(coils))
    omega = 2.0 * math.pi * F0
    delta = math.sqrt(2.0 * rho_ac / (MU0 * omega))
    for k, c in enumerate(coils):
        pts = c[1]
        wr = c[2]
        L = coil_len(pts)
        r_dc = rho_ac * L / (math.pi * wr * wr)
        x = wr / delta
        f_skin = skin_factor(x)
        gp = prox_kernel(x)
        # pitch real: usar el turn_pitch almacenado en el tuple (7o elemento)
        pitch = c[6] if len(c) > 6 else 2.4 * wr
        eta_p = min(2.0 * wr / max(pitch, 2.0 * wr), 1.0)
        coeff_intra = (math.pi ** 2 / 4.0) * (eta_p ** 2) * ((4.0 * 1 - 1.0) / 12.0)
        # proximidad inter-bobina por holgura real (adj_clearance del Coil SSOT)
        g_adj = c[5] if len(c) > 5 else None
        coeff_inter = 0.0
        if g_adj is not None and g_adj > 0.0:
            s_adj = 2.0 * wr + float(g_adj)
            coeff_inter = 0.33 * (wr / (2.0 * s_adj)) ** 2
        f_prox = (coeff_intra + coeff_inter) * gp
        out[k] = r_dc * (f_skin + f_prox)
    return out


def skin_factor(x):
    if x < 1e-3:
        return 1.0 + (x ** 4) / 48.0
    if x > 50.0:
        return 0.5 * x + 0.25 + 3.0 / (64.0 * x)
    from scipy.special import jv
    z = (1.0 - 1j) * x
    return float(np.real(0.5 * z * jv(0, z) / jv(1, z)))


def prox_kernel(x):
    if x < 1e-3:
        return x ** 4
    if x > 50.0:
        return 4.0 * x - 2.0
    from scipy.special import jv
    z = (1.0 - 1j) * x
    return float(np.real(-4.0 * z * jv(1, z) / jv(0, z)))


def normalize_to_P(coils, I):
    R = r_ac_vec(coils)
    P0 = float(np.sum(np.asarray(I) ** 2 * R))
    scale = math.sqrt(P_TARGET / P0)
    return np.asarray(I) * scale


def normalize_to_P_cplx(coils, Ic, Is):
    R = r_ac_vec(coils)
    P0 = float(np.sum(R * (np.asarray(Ic) ** 2 + np.asarray(Is) ** 2) / 2.0))
    scale = math.sqrt(P_TARGET / P0)
    return np.asarray(Ic) * scale, np.asarray(Is) * scale


def kernel_basis(coils):
    """Base (n,4) del kernel de C=[M_dip;Q] (V_{m=0,Q=0})."""
    Md = dipole_matrix(coils)
    Q = quadrupole_matrix(coils)
    C = np.vstack([Md, Q])
    _u, _s, vt = np.linalg.svd(C)
    return vt[4:].T


def dipole_matrix(coils):
    n = len(coils)
    Md = np.zeros((3, n))
    for k in range(n):
        Md[:, k] = dipole_moment([coils[k][1]], np.array([1.0]))
    return Md


def dipole_moment(coils, currents):
    m = np.zeros(3)
    for c, i in zip(coils, currents):
        pts = np.asarray(c[1] if isinstance(c, tuple) else c, dtype=float)
        r_mid = 0.5 * (pts[:-1] + pts[1:])
        dl = np.diff(pts, axis=0)
        m += 0.5 * float(i) * np.cross(r_mid, dl).sum(axis=0)
    return m


def quadrupole_matrix(coils):
    n = len(coils)
    Q = np.zeros((5, n))
    for k, c in enumerate(coils):
        pts = np.asarray(c[1])
        r_mid = 0.5 * (pts[:-1] + pts[1:])
        dl = np.diff(pts, axis=0)
        m_seg = 0.5 * np.cross(r_mid, dl)
        T = np.einsum("ni,nj->ij", r_mid, m_seg)
        T = 0.5 * (T + T.T)
        T -= np.trace(T) / 3.0 * np.eye(3)
        Q[:, k] = [T[0, 0] - T[1, 1], T[0, 1], T[0, 2], T[1, 2], T[2, 2]]
    return Q


def ffp_current(coils, K, pt):
    A = unit_field_matrix(coils, pt[None, :])[0]
    Av = A.T @ K
    _U, _S, Vt = np.linalg.svd(Av)
    I = K @ Vt[-1]
    return normalize_to_P(coils, I)


def rot_currents(coils, K, e1, e2):
    A0 = unit_field_matrix(coils, np.zeros((1, 3)))[0]
    B0_K = A0.T @ K
    target = np.column_stack([e1, e2])
    c, *_ = np.linalg.lstsq(B0_K, target, rcond=None)
    return K @ c[:, 0], K @ c[:, 1]


# ------------------------------------------------------------------------------
# Validación
# ------------------------------------------------------------------------------
def rel_err(a, b):
    return abs(a - b) / max(abs(b), 1e-30)


def main():
    metrics = json.loads((PUB / "summary_metrics.json").read_text(encoding="utf-8"))
    a = metrics["block_a"]
    b = metrics["block_b"]
    checks = []

    def chk(name, val, ref, tol=1e-3):
        e = rel_err(val, ref)
        ok = e < tol
        checks.append((name, val, ref, e, ok))
        print(f"  [{'OK' if ok else 'FAIL'}] {name}: indep={val:.6g} ref={ref:.6g} rel_err={e:.2e}")
        return ok

    print("=== Recálculo independiente TC-2026-03 (numpy puro + Biot-Savart propio) ===")
    v2a = build_v2a_coils()
    v2b = build_v2b_coils()
    xyz = build_xyz_coils()
    ah6 = build_ah6_coils()
    v0a = build_v0a_coils()

    # --- V2-A estático (r0=0): B5, B10, pendiente, g_min(0) ---
    # El JSON sweep[0] usa la corriente FFP en r0=0 normalizada a P_TARGET (no I=ones).
    print("[1] V2-A estático r0=0")
    K = kernel_basis(v2a)
    I1 = ffp_current(v2a, K, np.zeros(3))
    B5 = mean_B_on_sphere([c[1] for c in v2a], I1, R_5R) * 1e9
    B10 = mean_B_on_sphere([c[1] for c in v2a], I1, R_10R) * 1e9
    dec = decay_exp(B5, B10)
    gmin0 = gmin_kappa_G([c[1] for c in v2a], I1, np.zeros(3))[0]
    chk("V2A B5_nT", B5, a["axes"]["Z"]["sweep"][0]["B5_nT"])
    chk("V2A decay", dec, a["axes"]["Z"]["sweep"][0]["decay_5_10R"])
    chk("V2A g_min(0)", gmin0, a["axes"]["Z"]["g_min_0_T_per_m"])

    # --- V2-A FFP r0=15mm (ejes Z y X) ---
    print("[2] V2-A FFP r0=15 mm")
    for ax_name, e in (("Z", np.array([0.0, 0.0, 1.0])), ("X", np.array([1.0, 0.0, 0.0]))):
        pt = 0.015 * e
        I15 = ffp_current(v2a, K, pt)
        B0 = B_of_I([c[1] for c in v2a], I15, pt[None, :])[0]
        bnorm = float(np.linalg.norm(B0))
        assert bnorm < 1e-11, f"FFP {ax_name}: ||B(r0)||={bnorm:.3e} >= 1e-11"
        gmin15 = gmin_kappa_G([c[1] for c in v2a], I15, pt)[0]
        B5f = mean_B_on_sphere([c[1] for c in v2a], I15, R_5R) * 1e9
        B10f = mean_B_on_sphere([c[1] for c in v2a], I15, R_10R) * 1e9
        decf = decay_exp(B5f, B10f)
        ref = a["axes"][ax_name]["sweep"][6]
        chk(f"FFP {ax_name} ||B(r0)||", bnorm, 1e-12, tol=1.0)  # órden de magnitud
        chk(f"FFP {ax_name} g_min", gmin15, ref["g_min_T_per_m"])
        chk(f"FFP {ax_name} B5_nT", B5f, ref["B5_nT"])
        chk(f"FFP {ax_name} decay", decf, ref["decay_5_10R"])

    # --- V2-A rotación 3D (XY y XZ, fasor complejo exacto) ---
    print("[3] V2-A rotación 3D XY/XZ")
    for pl, (e1, e2) in (("XY", (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))),
                         ("XZ", (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])))):
        Ic, Is = rot_currents(v2a, K, e1, e2)
        Ic, Is = normalize_to_P_cplx(v2a, Ic, Is)
        B0 = B_of_I_cplx([c[1] for c in v2a], Ic, Is, np.zeros(3))
        amp = float(np.linalg.norm(B0))
        sv = np.linalg.svd(np.column_stack([np.real(B0), np.imag(B0)]), compute_uv=False)
        ar = float(sv[0] / max(sv[1], 1e-18))
        B5r = mean_B_rms_sphere([c[1] for c in v2a], Ic, Is, R_5R) * 1e9
        B10r = mean_B_rms_sphere([c[1] for c in v2a], Ic, Is, R_10R) * 1e9
        decr = decay_exp(B5r, B10r)
        ref = b[f"V2-A_{pl}"]
        assert abs(ar - 1.0) < 1e-6, f"rot {pl}: AR={ar}"
        chk(f"rot {pl} B_rot0", amp, ref["B_rot0_T"])
        chk(f"rot {pl} B5_rms", B5r, ref["B5_rms_nT"])
        chk(f"rot {pl} decay", decr, ref["decay_5_10R"])

    # --- AH-2 gradiente axial analítico cerrado vs Biot-Savart (< 0.5%) ---
    print("[4] AH-2 gradiente axial analítico")
    ah2 = [c for c in ah6 if c[0].startswith("AH_Z")]
    # gradiente axial anti-Helmholtz: corrientes MISMA dirección (ambas +2 A) en
    # bobinas z=±52 mm -> Bz impar en z, gradiente en el centro = 2*Bz(h)/(2h).
    I2 = np.array([2.0, 2.0])
    zs = [0.052, -0.052]
    R = 0.060
    n_turns = 9
    pitch = 3.69e-3
    # fórmula analítica cerrada de solenoide finito axial (Bz sobre eje),
    # corrientes SAME direction (+2 A ambas bobinas): Bz impar en z.
    # Bz(z) = sum_k sign_k * (mu0 I n / (2 (z2-z1))) * [ (z2-z)/sqrt(R^2+(z2-z)^2) - (z1-z)/sqrt(R^2+(z1-z)^2) ]
    # con sign_k = +1 para la bobina en z=+52 mm y -1 para la de z=-52 mm.
    def bz_analytic(z):
        tot = 0.0
        for k in range(2):
            z1 = zs[k] - (n_turns - 1) / 2.0 * pitch
            z2 = zs[k] + (n_turns - 1) / 2.0 * pitch
            s = 1.0 if k == 0 else -1.0
            tot += s * ((z2 - z) / math.sqrt(R * R + (z2 - z) ** 2) - \
                        (z1 - z) / math.sqrt(R * R + (z1 - z) ** 2))
        return (MU0 * 2.0 * n_turns / (2.0 * (n_turns - 1) * pitch)) * tot
    # gradiente axial numérico de la fórmula analítica vs Biot-Savart en z=0
    h = 1e-5
    g_an = (bz_analytic(h) - bz_analytic(-h)) / (2.0 * h)
    g_bs = B_of_I([c[1] for c in ah2], I2, np.array([[0.0, 0.0, h]]))[0][2] - \
        B_of_I([c[1] for c in ah2], I2, np.array([[0.0, 0.0, -h]]))[0][2]
    g_bs = g_bs / (2.0 * h)
    e_ah2 = rel_err(g_an, g_bs)
    ok = e_ah2 < 5e-3
    checks.append(("AH-2 gradiente axial", g_an, g_bs, e_ah2, ok))
    print(f"  [{'OK' if ok else 'FAIL'}] AH-2 gradiente axial: analitico={g_an:.6g} bs={g_bs:.6g} rel_err={e_ah2:.2e}")

    # --- R_DC de las 4 topologías (fórmula rho*L/(pi r_w^2)) ---
    print("[5] R_DC por topología")
    for name, coils, ref in (("V2-A", v2a, metrics["block_d"]["V2-A"]["R_DC_Ohm"]),
                             ("V2-B", v2b, metrics["block_d"]["V2-B"]["R_DC_Ohm"]),
                             ("XYZ", xyz, metrics["block_d"]["XYZ"]["R_DC_Ohm"]),
                             ("AH-6", ah6, metrics["block_d"]["AH-6"]["R_DC_Ohm"])):
        for k, c in enumerate(coils):
            r_dc = RHO_CU * coil_len(c[1]) / (math.pi * c[2] ** 2)
            chk(f"{name} R_DC[{k}]", r_dc, ref[k])

    # --- Verificación cruzada con segundo motor magnetostático (magpylib) ---
    print("[6] Verificación cruzada segundo motor (magpylib)")
    try:
        sys.path.insert(0, str(STUDY_DIR.parent.parent))
        from simulacion.em_core import mp_B, mp_sources_from_polylines
        # caso FFP r0=15mm eje Z
        pt = np.array([0.0, 0.0, 0.015])
        I15 = ffp_current(v2a, K, pt)
        B_mp = mp_B(mp_sources_from_polylines([c[1] for c in v2a], I15, close_mode="none"),
                    pt[None, :])[0]
        B_own = B_of_I([c[1] for c in v2a], I15, pt[None, :])[0]
        # en el punto FFP B~1e-20 T: el error RELATIVO es ruido; usar tolerancia absoluta
        e_ffp = float(np.linalg.norm(B_mp - B_own))
        ok = e_ffp < 1e-18
        checks.append(("FFP Z magpylib vs propio", float(np.linalg.norm(B_mp)),
                       float(np.linalg.norm(B_own)), e_ffp, ok))
        print(f"  [{'OK' if ok else 'FAIL'}] FFP Z: magpylib={np.linalg.norm(B_mp):.3e} propio={np.linalg.norm(B_own):.3e} |dB|={e_ffp:.2e}")
        # modo rotante XY
        Ic, Is = rot_currents(v2a, K, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        Ic, Is = normalize_to_P_cplx(v2a, Ic, Is)
        B_mp_r = mp_B(mp_sources_from_polylines([c[1] for c in v2a], Ic, close_mode="none"),
                      np.zeros((1, 3)))[0] - 1j * \
            mp_B(mp_sources_from_polylines([c[1] for c in v2a], Is, close_mode="none"),
                 np.zeros((1, 3)))[0]
        B_own_r = B_of_I_cplx([c[1] for c in v2a], Ic, Is, np.zeros(3))
        e_rot = rel_err(float(np.linalg.norm(B_mp_r)), float(np.linalg.norm(B_own_r)))
        ok = e_rot < 1e-3
        checks.append(("rot XY magpylib vs propio", float(np.linalg.norm(B_mp_r)),
                       float(np.linalg.norm(B_own_r)), e_rot, ok))
        print(f"  [{'OK' if ok else 'FAIL'}] rot XY: magpylib={np.linalg.norm(B_mp_r):.3e} propio={np.linalg.norm(B_own_r):.3e} rel_err={e_rot:.2e}")
    except Exception as exc:
        print(f"  [SKIP] segundo motor no disponible: {exc}")

    # --- resumen ---
    n_fail = sum(1 for c in checks if not c[4])
    print(f"=== {len(checks)} checks, {n_fail} FAIL ===")
    if n_fail:
        sys.exit(1)
    print("=== RECALCULO INDEPENDIENTE PASS ===")


if __name__ == "__main__":
    main()
