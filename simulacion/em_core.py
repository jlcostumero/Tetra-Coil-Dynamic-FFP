# -*- coding: utf-8 -*-
"""
em_core.py — Núcleo electromagnético determinista (T-020 / Piloto Nivel 1).

Consume EXCLUSIVAMENTE la geometría SSOT de core/geometry_core.py (Nivel 1:
4 UP + 4 DOWN + octaedro conmutable O-1 + 8 sub-tetraedros O-2). Prohibido
redefinir geometrías manualmente.

Componentes físicos verificados:
  - Coil: poligonal 3D cerrada con retorno físico sin divergencia (div J = 0),
    respetando cavidad libre, más paso helicoidal y holgura inter-bobina reales.
  - R_AC(f): efecto piel exacto (Bessel/Kelvin en hilo circular) + efecto de
    proximidad aditivo (Ferreira 1994, rango completo de frecuencias) usando
    paso entre espiras y holgura entre bobinas adyacentes.
  - Campo B y |grad |B|| vía magpylib v6 (Biot-Savart analítico exacto).
  - Matrices L, M, k_ij vía integral doble de Neumann subdividida con término
    propio analítico exacto (Grover/Rosa) y reciprocidad exacta M_ij = M_ji.
  - Sistema RLC acoplado en frecuencia Z(omega) I = V (convención de fasores
    de pico consistente con V(t) = V_pico cos(omega t), factor 1/2 en potencia).
  - Sistema RLC acoplado en tiempo (solve_ivp RK45 con factorización LU previa)
    y verificación integral no tautológica de conservación de energía.
"""

import math
import os
import sys

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.linalg import lu_factor, lu_solve
from scipy.special import jv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.geometry_core import build_nivel1_stella8  # SSOT

MU0 = 4.0e-7 * math.pi          # H/m
RHO_CU = 1.678e-8               # Ohm*m (cobre recocido IACS 100%, CRC)
ALPHA_CU = 0.00393              # 1/K (IEC 60028)
T_REF = 20.0                    # C


# ------------------------------------------------------------------------------
# Cierre físico sin divergencia (div J = 0) para bobinas helicoidales
# ------------------------------------------------------------------------------
def close_coil_polyline(pts, return_mode="axis"):
    """
    Cierra una poligonal helicoidal abierta para garantizar div(J) = 0 en
    Biot-Savart y Neumann sin introducir monopolos artificiales (caída r^-2).

    Modos:
      - 'axis'   : retorno coaxial por el eje central (cx, cy) de la bobina
                   (pts[-1] -> [cx,cy,z_top] -> [cx,cy,z_bot] -> pts[0]).
                   Ideal para pirámides externas/O-2: anula el momento dipolar
                   transversal espurio sin invadir la cavidad central.
      - 'seam'   : retorno recto exterior por la costura pts[-1] -> pts[0].
                   Ideal para la bobina octaédrica O-1 (cuyo eje pasa por el
                   origen 0,0,0), manteniendo la cavidad interior 100% libre.
      - 'none'   : no añade retorno (solo para poligonales ya cerradas o tests
                   de segmentos abiertos).
    """
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 2 or return_mode == "none" or np.allclose(pts[0], pts[-1], atol=1e-9):
        return pts.copy()
    if return_mode == "seam":
        return np.vstack([pts, pts[0]])
    if return_mode == "axis":
        c_xy = pts[:, :2].mean(axis=0)
        p_top = np.array([c_xy[0], c_xy[1], pts[-1, 2]])
        p_bot = np.array([c_xy[0], c_xy[1], pts[0, 2]])
        return np.vstack([pts, p_top, p_bot, pts[0]])
    raise ValueError(f"return_mode desconocido: {return_mode}")


# ------------------------------------------------------------------------------
# magpylib v6 wrappers
# ------------------------------------------------------------------------------
def mp_sources_from_polylines(polylines, currents, close_mode="none"):
    """Crea fuentes magpylib (current.Polyline) a partir de poligonales."""
    from magpylib import current
    srcs = []
    for poly, i in zip(polylines, currents):
        pts = close_coil_polyline(poly, return_mode=close_mode)
        srcs.append(current.Polyline(vertices=pts, current=float(i)))
    return srcs


def mp_B(srcs, observers):
    """
    Campo B (T) en puntos de observación (N,3) -> (N,3).

    Usa `squeeze=False` en magpylib v6 para obtener siempre forma
    (Nf, N, 1, 1, 3) (inmune al colapso de ejes cuando N=1 o Nf=1),
    sumando sobre fuentes para devolver exactamente (N, 3).
    """
    from magpylib import Sensor
    obs = np.asarray(observers, dtype=float)
    if obs.ndim == 1:
        obs = obs[None, :]
    mag = Sensor(position=obs)
    B = np.asarray(mag.getB(srcs, squeeze=False), dtype=float)
    # Forma garantizada: (Nf, N, 1, 1, 3) -> sumar ejes de fuente y colapsar a (N, 3)
    B_sum = B.sum(axis=0).reshape(len(obs), 3)
    return B_sum


# ------------------------------------------------------------------------------
# Geometría SSOT -> objetos de simulación
# ------------------------------------------------------------------------------
class Coil:
    """Bobina SSOT con poligonal cerrada (div J = 0) y parámetros de devanado."""

    def __init__(self, cid, pts, wire_radius, subred, sense,
                 return_mode="axis", n_turns=1, turn_pitch=None,
                 adj_clearance=None, n_layers=1):
        self.cid = cid
        self.raw_pts = np.asarray(pts, dtype=float)
        self.return_mode = return_mode
        self.pts = close_coil_polyline(self.raw_pts, return_mode=return_mode)
        self.wire_radius = float(wire_radius)
        self.subred = subred
        self.sense = int(sense)
        self.n_turns = int(n_turns)
        self.n_layers = int(n_layers)
        self.adj_clearance = None if adj_clearance is None else float(adj_clearance)

        # Longitud total de cobre (hélice + retorno físico)
        d = np.diff(self.pts, axis=0)
        self.length = float(np.linalg.norm(d, axis=1).sum())
        d_raw = np.diff(self.raw_pts, axis=0)
        self.helix_length = float(np.linalg.norm(d_raw, axis=1).sum())

        # Paso centro-a-centro entre espiras adyacentes (m)
        if turn_pitch is not None:
            self.turn_pitch = float(turn_pitch)
        else:
            z_span = float(self.raw_pts[:, 2].max() - self.raw_pts[:, 2].min())
            if self.n_turns > 1 and z_span > 0.0:
                self.turn_pitch = max(z_span / (self.n_turns - 1), 2.0 * self.wire_radius)
            else:
                self.turn_pitch = 2.4 * self.wire_radius

    @property
    def center(self):
        return self.raw_pts.mean(axis=0)


def build_nivel1_coils():
    """
    Devuelve los conjuntos de bobinas del Nivel 1 SSOT:
      ext : 8 piramidales (4 UP + 4 DOWN, holgura mínima real 1.76 mm)
      o1  : 1 bobina octaédrica horizontal (modo O-1, holgura 10.58 mm, retorno seam)
      o2  : 8 sub-tetraedros a/2 (modo O-2, holgura mínima real 1.39 mm)
    """
    asm = build_nivel1_stella8()
    sin_dih = math.sin(math.acos(1.0 / 3.0))  # sin(70.5288 deg) = 2*sqrt(2)/3

    ext = []
    for p in asm.pyramids:
        pts = np.asarray(p.winding_pts, dtype=float)
        dz = float(pts[:, 2].max() - pts[:, 2].min()) / max(p.n_turns - 1, 1)
        pitch = dz / sin_dih
        ext.append(Coil(
            p.coil_id, pts, p.wire_radius, p.subred, p.winding_sense,
            return_mode="axis", n_turns=p.n_turns, turn_pitch=pitch,
            adj_clearance=1.76e-3, n_layers=1,
        ))

    oct0 = asm.octahedra[0]
    pts_o1 = np.asarray(oct0.coil_windings[0], dtype=float)
    n_turns_o1 = getattr(oct0, "n_turns", 12)
    dz_o1 = float(pts_o1[:, 2].max() - pts_o1[:, 2].min()) / max(n_turns_o1 - 1, 1)
    # O-1 rodea el origen (0,0,0): usar retorno exterior 'seam' para no cruzar la cavidad
    o1 = [Coil(
        oct0.oct_id, pts_o1, oct0.wire_radius, "OCT", +1,
        return_mode="seam", n_turns=n_turns_o1, turn_pitch=dz_o1,
        adj_clearance=10.58e-3, n_layers=1,
    )]

    o2 = []
    for p in asm.o2_inner_subtets:
        pts = np.asarray(p.winding_pts, dtype=float)
        dz = float(pts[:, 2].max() - pts[:, 2].min()) / max(p.n_turns - 1, 1)
        pitch = dz / sin_dih
        o2.append(Coil(
            p.coil_id, pts, p.wire_radius, p.subred, p.winding_sense,
            return_mode="axis", n_turns=p.n_turns, turn_pitch=pitch,
            adj_clearance=1.39e-3, n_layers=1,
        ))
    return ext, o1, o2


# ------------------------------------------------------------------------------
# Autoinductancia y matriz mutua (Neumann subdividido + diagonal analítica)
# ------------------------------------------------------------------------------
def _subdivide(pts, n_sub):
    """Subdivide cada arista de una poligonal en `n_sub` subsegmentos iguales."""
    pts = np.asarray(pts, dtype=float)
    edges = np.diff(pts, axis=0)
    # Descartar segmentos degenerados de longitud cero
    valid = np.linalg.norm(edges, axis=1) > 1e-12
    p0 = pts[:-1][valid]
    edges = edges[valid]
    if n_sub <= 1:
        return p0 + 0.5 * edges, edges
    sub = (np.arange(n_sub, dtype=float) + 0.5) / n_sub
    C = (p0[:, None, :] + sub[None, :, None] * edges[:, None, :]).reshape(-1, 3)
    D = np.repeat(edges / n_sub, n_sub, axis=0)
    return C, D


def neumann_L(coils, n_sub=6, wire_radius=None, include_internal=False):
    """
    Autoinductancias L_ii (H) por integral doble de Neumann regularizada con
    término propio analítico exacto para cada segmento recto:

        I_self(L_s, a) = 2 L_s arsinh(L_s / a) - 2 (sqrt(L_s^2 + a^2) - a)

    Por defecto lee `c.wire_radius` de cada bobina (salvo que se pase un
    `wire_radius` explícito > 0). Si `include_internal=True`, suma la
    inductancia interna DC mu_0 * length / (8 pi); a 100 kHz (x >> 1) el
    efecto piel confina la corriente a la superficie (include_internal=False).
    """
    L = np.zeros(len(coils), dtype=float)
    chunk = 512
    for idx, c in enumerate(coils):
        a = float(c.wire_radius) if wire_radius is None else float(wire_radius)
        if a <= 0.0:
            raise ValueError(f"wire_radius debe ser > 0 para bobina {c.cid}")
        C, D = _subdivide(c.pts, n_sub)
        N = len(C)
        seg_len = np.linalg.norm(D, axis=1)
        total = 0.0
        for i0 in range(0, N, chunk):
            i1 = min(i0 + chunk, N)
            R = C[i0:i1, None, :] - C[None, :, :]
            rn = np.sqrt(np.sum(R * R, axis=2) + a * a)
            mat = (D[i0:i1] @ D.T) / rn
            for k in range(i0, i1):
                sl = float(seg_len[k])
                mat[k - i0, k] = (
                    2.0 * sl * math.asinh(sl / a)
                    - 2.0 * (math.sqrt(sl * sl + a * a) - a)
                )
            total += float(mat.sum())
        L[idx] = (MU0 / (4.0 * math.pi)) * total
        if include_internal:
            L[idx] += (MU0 / (8.0 * math.pi)) * c.length
    return L


def neumann_M(coils, n_sub=4):
    """Matriz mutua M_ij (H) por integral doble de Neumann (exactamente simétrica)."""
    n = len(coils)
    M = np.zeros((n, n), dtype=float)
    segs = [_subdivide(c.pts, n_sub) for c in coils]
    chunk = 512
    for i in range(n):
        Ci, Di = segs[i]
        Ni = len(Ci)
        for j in range(i + 1, n):
            Cj, Dj = segs[j]
            total = 0.0
            for i0 in range(0, Ni, chunk):
                i1 = min(i0 + chunk, Ni)
                R = Ci[i0:i1, None, :] - Cj[None, :, :]
                rn = np.linalg.norm(R, axis=2)
                rn[rn < 1e-12] = np.inf
                total += float(((Di[i0:i1] @ Dj.T) / rn).sum())
            m = (MU0 / (4.0 * math.pi)) * total
            M[i, j] = M[j, i] = m
    return M


def coupling_k(M, L):
    """k_ij = M_ij / sqrt(L_ii L_jj) (matriz simétrica, diagonal 1)."""
    denom = np.sqrt(np.outer(L, L))
    k = np.divide(M, denom, out=np.zeros_like(M, dtype=float), where=denom > 0.0)
    np.fill_diagonal(k, 1.0)
    return k


# ------------------------------------------------------------------------------
# R_AC(f): efecto piel exacto (Bessel/Kelvin) + proximidad aditiva (Ferreira 1994)
# ------------------------------------------------------------------------------
def skin_factor_round_wire(x):
    """
    Factor exacto de efecto piel F_skin(x) = R_skin / R_DC en hilo circular de
    radio r_w, con x = r_w / delta, solución exacta de Maxwell-Bessel:

        F_skin(x) = Re[ (z / 2) * J_0(z) / J_1(z) ],   z = (1 - j) x

    Monótona, continua y exacta en todo x >= 0:
      - x << 1 : 1 + x^4 / 48
      - x >> 1 : x / 2 + 1 / 4 + 3 / (64 x)
    """
    x = float(x)
    if x < 1e-3:
        return 1.0 + (x ** 4) / 48.0
    if x > 50.0:
        return 0.5 * x + 0.25 + 3.0 / (64.0 * x)
    z = (1.0 - 1j) * x
    return float(np.real(0.5 * z * jv(0, z) / jv(1, z)))


def proximity_kernel_round_wire(x):
    """
    Núcleo adimensional exacto de pérdidas por proximidad G_p(x) en hilo
    circular sometido a campo transversal uniforme H_rms (Ferreira 1994):

        P'_prox = pi * rho * H_rms^2 * G_p(x)
        G_p(x)  = Re[ -4 z * J_1(z) / J_0(z) ],   z = (1 - j) x

    Límites exactos:
      - x << 1 : x^4
      - x >> 1 : 4 x - 2
    """
    x = float(x)
    if x < 1e-3:
        return x ** 4
    if x > 50.0:
        return 4.0 * x - 2.0
    z = (1.0 - 1j) * x
    return float(np.real(-4.0 * z * jv(1, z) / jv(0, z)))


def r_ac(coils, f, T=T_REF, n_layers=None):
    """
    Resistencia AC por bobina (Ohm) a frecuencia f (Hz) por ortogonalidad de
    Ferreira (1994):
        R_AC = R_DC * (F_skin(x) + F_prox(x))

    donde:
      - F_skin(x): solución exacta de Bessel para hilo circular.
      - F_prox(x): suma de proximidad intra-bobina (m capas con porosidad
        eta_p = 2 r_w / pitch, factor (pi^2/4)*eta_p^2*(4m^2-1)/12) y
        proximidad inter-bobina por holgura real `adj_clearance` (p. ej.
        1.39–1.76 mm en Nivel 1).

    Devuelve (R_ac_array, x_array, delta_m).
    """
    rho = RHO_CU * (1.0 + ALPHA_CU * (T - T_REF))
    omega = 2.0 * math.pi * f
    delta = math.sqrt(2.0 * rho / (MU0 * omega))
    out = np.zeros(len(coils), dtype=float)
    xs = np.zeros(len(coils), dtype=float)
    for k, c in enumerate(coils):
        r_w = float(c.wire_radius)
        x = r_w / delta
        xs[k] = x
        r_dc = rho * float(c.length) / (math.pi * r_w * r_w)
        f_skin = skin_factor_round_wire(x)
        gp = proximity_kernel_round_wire(x)

        m = float(getattr(c, "n_layers", 1) if n_layers is None else n_layers)
        pitch = float(getattr(c, "turn_pitch", 2.4 * r_w))
        eta_p = min(2.0 * r_w / max(pitch, 2.0 * r_w), 1.0)
        coeff_intra = (math.pi ** 2 / 4.0) * (eta_p ** 2) * ((4.0 * m * m - 1.0) / 12.0)

        g_adj = getattr(c, "adj_clearance", None)
        coeff_inter = 0.0
        if g_adj is not None and g_adj > 0.0:
            s_adj = 2.0 * r_w + float(g_adj)
            # ~1/3 del perímetro enfrenta una bobina vecina a distancia s_adj
            coeff_inter = 0.33 * (r_w / (2.0 * s_adj)) ** 2

        f_prox = (coeff_intra + coeff_inter) * gp
        out[k] = r_dc * (f_skin + f_prox)
    return out, xs, delta


# ------------------------------------------------------------------------------
# Sistema RLC acoplado en frecuencia: Z(omega) I = V
# ------------------------------------------------------------------------------
def z_matrix(L, M, R, C, omega):
    """Impedancia de lazo Z_ij = R_i delta_ij + j omega L_ij + delta_ij / (j omega C_i)."""
    L = np.asarray(L, dtype=float)
    M = np.asarray(M, dtype=float)
    R = np.asarray(R, dtype=float)
    C = np.asarray(C, dtype=float)
    n = len(L)
    A = np.diag(L) + M * (1.0 - np.eye(n))
    Z = 1j * omega * A + np.diag(R + 1.0 / (1j * omega * C))
    return Z


def solve_frequency(L, M, R, C, V, omega, rms=False):
    """
    Corrientes fasoriales I = Z(omega)^{-1} V y potencias medias (W).

    Convención por defecto `rms=False` (fasores de PICO, coherente con
    V(t) = V_pico cos(omega t) en `solve_time`):
        S = 0.5 * V * conj(I),   P_in = Re(sum(S)),   P_joule = 0.5 * sum(R |I|^2)
    Con `rms=True`, omite el factor 0.5.
    """
    V = np.asarray(V, dtype=complex)
    R = np.asarray(R, dtype=float)
    Z = z_matrix(L, M, R, C, omega)
    I = np.linalg.solve(Z, V)
    factor = 1.0 if rms else 0.5
    S = factor * V * np.conj(I)
    P_in = float(np.real(S.sum()))
    P_joule = float(factor * np.sum(R * np.abs(I) ** 2))
    return I, P_in, P_joule


# ------------------------------------------------------------------------------
# Sistema RLC acoplado en tiempo (solve_ivp) con balance integral de energía
# ------------------------------------------------------------------------------
def rhs_time(t, y, L, M, R, C, V_func, _lu=None):
    """
    Estados y = [q_1..q_n, i_1..i_n].
    Ecuaciones físicas exactas:
        dq/dt = i
        A di/dt = -R i - q / C + V(t),   con A = diag(L) + M_offdiag
    """
    n = len(L)
    q = y[:n]
    i = y[n:]
    v = q / C
    Vt = np.asarray(V_func(t), dtype=float)
    if Vt.ndim == 0:
        Vt = np.full(n, float(Vt))
    elif Vt.ndim == 2:
        Vt = Vt[:, 0] if Vt.shape[1] == 1 else Vt.ravel()[:n]
    rhs = -R * i - v + Vt
    if _lu is not None:
        di = lu_solve(_lu, rhs)
    else:
        A = np.diag(L) + M * (1.0 - np.eye(n))
        di = np.linalg.solve(A, rhs)
    return np.concatenate([i, di])


def _broadcast_V(V_func, t, n):
    """Evalúa V_func sobre el vector t devolviendo siempre matriz (n, len(t))."""
    t_arr = np.asarray(t, dtype=float)
    Vt = np.asarray(V_func(t_arr), dtype=float)
    if Vt.ndim == 0:
        return np.full((n, t_arr.size), float(Vt))
    if Vt.ndim == 1:
        if Vt.size == n:
            return Vt[:, None] * np.ones((1, t_arr.size))
        if Vt.size == t_arr.size:
            return np.ones((n, 1)) * Vt[None, :]
    if Vt.shape == (n, t_arr.size):
        return Vt
    # Respaldo punto a punto si V_func solo acepta escalar t
    out = np.zeros((n, t_arr.size), dtype=float)
    for k, tk in enumerate(t_arr):
        vk = np.asarray(V_func(float(tk)), dtype=float)
        out[:, k] = float(vk) if vk.ndim == 0 else vk.ravel()[:n]
    return out


def solve_time(L, M, R, C, V_func, t_span, y0, n_eval=2000, rtol=1e-8, atol=1e-10,
               max_step=None):
    """
    Integra el sistema RLC acoplado y verifica el balance de energía de forma
    no tautológica (balance integral E(t)-E(0) vs int(P_in - P_joule) dt).

    Devuelve (t, Y, p_in, p_joule, dE_num, resid_integral_rel_array) donde:
      - Y[:n] = q(t) [C],   Y[n:] = i(t) [A]
      - resid = (E(t) - E(0)) - integral_0^t (p_in - p_joule) dt   [J]
    """
    L = np.asarray(L, dtype=float)
    M = np.asarray(M, dtype=float)
    R = np.asarray(R, dtype=float)
    C = np.asarray(C, dtype=float)
    n = len(L)
    A = np.diag(L) + M * (1.0 - np.eye(n))
    lu = lu_factor(A)

    if max_step is None:
        max_step = (t_span[1] - t_span[0]) / 400.0
    t_eval = np.linspace(t_span[0], t_span[1], n_eval)
    sol = solve_ivp(
        lambda tt, yy: rhs_time(tt, yy, L, M, R, C, V_func, _lu=lu),
        t_span, y0, method="RK45", rtol=rtol, atol=atol,
        max_step=max_step, t_eval=t_eval,
    )
    assert sol.success, f"solve_ivp fallo: {sol.message}"

    t = sol.t
    Y = sol.y
    q = Y[:n]
    i = Y[n:]
    v = q / C[:, None]
    Vt = _broadcast_V(V_func, t, n)
    p_in = np.sum(Vt * i, axis=0)
    p_joule = np.sum(R[:, None] * (i ** 2), axis=0)
    E = 0.5 * np.sum(i * (A @ i), axis=0) + 0.5 * np.sum(q * v, axis=0)
    dE_num = np.gradient(E, t, edge_order=2)
    # Balance integral no tautológico: Delta_E(t) - integral_0^t (p_in - p_joule) dt
    W_net = cumulative_trapezoid(p_in - p_joule, t, initial=0.0)
    resid_energy_J = (E - E[0]) - W_net
    return t, Y, p_in, p_joule, dE_num, resid_energy_J


# ------------------------------------------------------------------------------
# Campo, gradiente, momento dipolar y atenuación
# ------------------------------------------------------------------------------
def field_grid(srcs, grid):
    """Campo B en una malla (Nx,Ny,Nz,3) -> (Nx,Ny,Nz,3)."""
    from magpylib import current
    if srcs and isinstance(srcs[0], Coil):
        srcs = [current.Polyline(vertices=c.pts, current=1.0) for c in srcs]
    g = np.asarray(grid, dtype=float)
    shape = g.shape[:-1]
    pts = g.reshape(-1, 3)
    B = mp_B(srcs, pts)
    return B.reshape(shape + (3,))


def grad_magnitude(B, spacing):
    """|grad |B|| sobre una malla (Nx,Ny,Nz,3) por diferencias centrales 3D."""
    Bmag = np.linalg.norm(B, axis=-1)
    if np.isscalar(spacing):
        dx = dy = dz = float(spacing)
    else:
        dx, dy, dz = (float(s) for s in spacing)
    gx = np.gradient(Bmag, dx, axis=0)
    gy = np.gradient(Bmag, dy, axis=1)
    gz = np.gradient(Bmag, dz, axis=2)
    return np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)


def jacobian_frobenius(B, spacing):
    """Norma de Frobenius del jacobiano 3x3 de B: sqrt(sum_{a,b} (dB_a/dx_b)^2)."""
    if np.isscalar(spacing):
        dx = dy = dz = float(spacing)
    else:
        dx, dy, dz = (float(s) for s in spacing)
    J = np.zeros(B.shape[:-1] + (3, 3))
    for a in range(3):
        J[..., a, 0] = np.gradient(B[..., a], dx, axis=0)
        J[..., a, 1] = np.gradient(B[..., a], dy, axis=1)
        J[..., a, 2] = np.gradient(B[..., a], dz, axis=2)
    return np.sqrt(np.sum(J ** 2, axis=(-2, -1)))


def min_distance_to_coils(points, coils):
    """Distancia euclídea mínima de cada punto (M,3) a los vértices de `coils`."""
    all_verts = np.vstack([c.pts for c in coils])
    pts = np.asarray(points, dtype=float)
    dmin = np.full(len(pts), np.inf, dtype=float)
    chunk = 256
    for i0 in range(0, len(pts), chunk):
        i1 = min(i0 + chunk, len(pts))
        diff = pts[i0:i1, None, :] - all_verts[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        dmin[i0:i1] = np.sqrt(np.min(d2, axis=1))
    return dmin


def dipole_moment(coils, currents):
    """Momento dipolar magnético exacto m = (1/2) sum_k I_k ∮ r x dl [A*m^2]."""
    m = np.zeros(3, dtype=float)
    for c, i in zip(coils, currents):
        pts = c.pts
        r_mid = 0.5 * (pts[:-1] + pts[1:])
        dl = np.diff(pts, axis=0)
        m += 0.5 * float(i) * np.cross(r_mid, dl).sum(axis=0)
    return m


def attenuation_db(B_ref, B_dark):
    """
    Atenuación positiva en dB de |B_dark| respecto a la referencia |B_ref|:
        Att_dB = 20 * log10(|B_ref| / |B_dark|)
    Un valor > 0 dB indica que el Modo Oscuro atenúa el campo lejano.
    """
    return 20.0 * np.log10(np.maximum(np.abs(B_ref), 1e-30) / np.maximum(np.abs(B_dark), 1e-30))
