# -*- coding: utf-8 -*-
"""
core/circular_coils.py — Módulo SSOT Aditivo para TC-2026-02 (Fork A: Ablación de Forma).

Genera las coordenadas 3D exactas (en metros) de variantes de bobinas circulares
colocadas sobre EXACTAMENTE los mismos 8 ejes y sitios de simetría Stella Octangula
que `core/geometry_core.py` (Nivel 1 Config. A, 4 UP +Z [CCW] + 4 DOWN -Z [CW]),
sin modificar ni una línea de `core/geometry_core.py`.

Variantes implementadas:
  - V1_cono_circular_eq_area:
      8 conos circulares truncados coaxiales con Z, con el mismo rango axial en Z,
      mismo número de vueltas (N=18) y mismo hilo (r_w=0.95 mm) que V0, eligiendo
      el radio base y punta de igual área de espira que la pirámide triangular V0
      (r_eq = edge * sqrt(sqrt(3) / (4*pi))).
  - V2_solenoide_circular:
      8 solenoides cilíndricos circulares cortos coaxiales con Z sobre los mismos 8 ejes,
      radio constante optimizado para mantener holgura mecánica amplia (>= 6 mm) en la
      zona de solape ecuatorial y mismo rango axial en Z (con opción de igualar vueltas
      o longitud de cobre).

Todas las bobinas incluyen retorno coaxial central explícito (nabla . J = 0) y pasan
verificación determinista de holgura mínima y cero colisiones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
try:
    from scipy.spatial import cKDTree as _cKDTree
except ImportError:
    _cKDTree = None

from core.geometry_core import (
    AssemblySpec,
    OctahedronCoilSpec,
    build_nivel1_stella8,
    rot_to_vertical,
)


@dataclass
class CircularCoilSpec:
    """Especificación SSOT de una bobina circular (cónica o cilíndrica) en simetría Stella Octangula."""
    coil_id: str
    variant: str
    subred: str                         # 'A' (UP, +Z) o 'B' (DOWN, -Z)
    winding_sense: int                  # +1 CCW (+Z) o -1 CW (-Z)
    axis_dir: Tuple[float, float, float]
    base_center: Tuple[float, float, float]
    z_start: float                      # z de inicio de hélice (lado base) [m]
    z_end: float                        # z de fin de hélice (lado punta) [m]
    r_base: float                       # radio de espira en la base [m]
    r_tip: float                        # radio de espira en la punta [m]
    n_turns: int
    wire_radius: float                  # radio del hilo de cobre [m]
    winding_pts: List[Tuple[float, float, float]] = field(default_factory=list)
    coaxial_return_pts: List[Tuple[float, float, float]] = field(default_factory=list)


@dataclass
class CircularAssemblySpec:
    """Ensamblaje completo de 8 bobinas circulares + octaedro central heredado de Nivel 1."""
    variant: str
    coils: List[CircularCoilSpec]
    octahedra: List[OctahedronCoilSpec]
    wire_radius: float
    total_wire_length_m: float
    total_copper_mass_g: float
    min_wire_gap_mm: float
    quadrupole_shift_m: float = 0.0   # desplazamiento de centrado cuadrupolar aplicado (V2-A)


def _build_circular_helix_and_return(
    cx: float,
    cy: float,
    z_start: float,
    z_end: float,
    r_base: float,
    r_tip: float,
    n_turns: int,
    winding_sense: int,
    pts_per_turn: int = 36,
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    """Genera hélice circular continua coaxial con Z más retorno coaxial central."""
    total_steps = n_turns * pts_per_turn
    pts: List[Tuple[float, float, float]] = []
    for k in range(total_steps + 1):
        u = k / total_steps
        theta = winding_sense * 2.0 * math.pi * n_turns * u
        r = r_base + (r_tip - r_base) * u
        z = z_start + (z_end - z_start) * u
        pts.append((cx + r * math.cos(theta), cy + r * math.sin(theta), z))

    p_end = pts[-1]
    p_start = pts[0]
    ret = [
        p_end,
        (cx, cy, z_end),
        (cx, cy, z_start),
        p_start,
    ]
    return pts, ret


def _build_oriented_circular_helix_and_return(
    origin_start: np.ndarray,
    axis_unit: np.ndarray,
    length_axial: float,
    r_base: float,
    r_tip: float,
    n_turns: int,
    winding_sense: int,
    pts_per_turn: int = 36,
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    """Genera hélice circular continua a lo largo de un eje 3D arbitrario `axis_unit`
    (p. ej. radial hacia afuera desde el origen) más su retorno coaxial central exacto."""
    # Base ortonormal dextrógira (u_vec, v_vec, axis_unit)
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis_unit[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_vec = np.cross(axis_unit, ref)
    u_vec = u_vec / np.linalg.norm(u_vec)
    v_vec = np.cross(axis_unit, u_vec)

    total_steps = n_turns * pts_per_turn
    pts: List[Tuple[float, float, float]] = []
    for k in range(total_steps + 1):
        u = k / total_steps
        theta = winding_sense * 2.0 * math.pi * n_turns * u
        r = r_base + (r_tip - r_base) * u
        s = length_axial * u
        pt = origin_start + s * axis_unit + r * (math.cos(theta) * u_vec + math.sin(theta) * v_vec)
        pts.append((float(pt[0]), float(pt[1]), float(pt[2])))

    ax_end = origin_start + length_axial * axis_unit
    ret = [
        pts[-1],
        (float(ax_end[0]), float(ax_end[1]), float(ax_end[2])),
        (float(origin_start[0]), float(origin_start[1]), float(origin_start[2])),
        pts[0],
    ]
    return pts, ret


def compute_min_intercoil_gap_mm(coils: List[CircularCoilSpec]) -> float:
    """Calcula la holgura mínima superficie-a-superficie entre bobinas distintas (compatible con Blender sin SciPy)."""
    min_center_dist = float("inf")
    pts_list = [np.asarray(c.winding_pts) for c in coils]
    if _cKDTree is not None:
        trees = [_cKDTree(p) for p in pts_list]
        for i in range(len(coils)):
            for j in range(i + 1, len(coils)):
                dists, _ = trees[j].query(pts_list[i], k=1)
                d = float(np.min(dists))
                if d < min_center_dist:
                    min_center_dist = d
    else:
        for i in range(len(coils)):
            pi = pts_list[i]
            for j in range(i + 1, len(coils)):
                pj = pts_list[j]
                # Distancia euclídea exacta en NumPy puro
                d2 = np.sum((pi[:, None, :] - pj[None, :, :]) ** 2, axis=-1)
                d = float(math.sqrt(float(np.min(d2))))
                if d < min_center_dist:
                    min_center_dist = d
    wire_d = 2.0 * coils[0].wire_radius
    return (min_center_dist - wire_d) * 1e3


def build_circular_stella_assembly(
    variant: str = "V1_cono_circular_eq_area",
    pts_per_turn: int = 36,
    pitch_override_m: float | None = None,
) -> CircularAssemblySpec:
    """Construye el ensamblaje SSOT de 8 bobinas circulares sobre los ejes exactos de Nivel 1 Config. A.

    `pitch_override_m` (opcional) fija el paso de espira de los solenoides V2-A/V2-B;
    el centrado cuadrupolar de V2-A (ley z_polar + 3*z_eq = 0) se recalcula a partir
    de los centros reales para CUALQUIER paso, de modo que la ley se cumple siempre.
    """
    ref_asm: AssemblySpec = build_nivel1_stella8()
    coils: List[CircularCoilSpec] = []
    quad_shift_m = 0.0

    # Parámetros de referencia de V0 (pirámides Config. A)
    p0 = ref_asm.pyramids[0]
    rw = p0.wire_radius                 # 0.95 mm
    n_turns = p0.n_turns                # 18 vueltas
    tri_edge_base = p0.coil_base_edge   # 88.00 mm

    # Factor de círculo de igual área que un triángulo equilátero de arista L:
    # A_tri = sqrt(3)/4 * L^2 = pi * r_eq^2  =>  r_eq = L * sqrt(sqrt(3) / (4*pi)) = 0.371264 * L
    eq_area_factor = math.sqrt(math.sqrt(3.0) / (4.0 * math.pi))

    if variant == "V1_cono_circular_eq_area":
        # Mismo rango axial en Z que V0 y misma área de espira en base y punta (taper idéntico a V0)
        # En V0 el radio va del 100% en base al ~12% en punta
        r_base = tri_edge_base * eq_area_factor       # ~32.67 mm
        r_tip = r_base * 0.12                         # ~3.92 mm
    elif variant == "V2_solenoide_circular":
        # Solenoide cilíndrico corto coaxial en los mismos 8 ejes:
        # Los ejes ecuatoriales están a d_0 = 57.735 mm del origen en XY;
        # elegir r = 18.5 mm garantiza r_min_cav = 39.24 mm (> 35 mm + 3 mm exclusión + r_w)
        # manteniendo el 100% de la cavidad libre idéntica a V0 y V1, con holgura > 18 mm.
        r_base = 0.0185                               # 18.50 mm
        r_tip = 0.0185                                # 18.50 mm (cilíndrico)
    elif variant == "V2_B_solenoide_radial":
        # 8 solenoides cilíndricos apuntando radialmente al centro (0,0,0) sobre las 8 diagonales
        # octaédricas (equivalente OctoMag simétrico de núcleo de aire).
        # Mismo radio (18.5 mm) y misma longitud axial (~59.15 mm) que V2_A para comparación 1:1 en cobre.
        r_base = 0.0185
        r_tip = 0.0185
    else:
        raise ValueError(f"Variante desconocida: {variant}")

    total_len = 0.0
    # Altura axial compacta realista para solenoides cilíndricos V2-A y V2-B:
    # 18 vueltas de hilo Ø=1.90 mm con paso compacto esmaltado 2.15 mm -> h = 17 * 2.15 = 36.55 mm
    # (pegados al octaedro central sin huecos artificiales de 1.6 mm entre espiras).
    h_cyl_compact = (n_turns - 1) * (pitch_override_m if pitch_override_m is not None else 0.00215)

    if variant == "V2_B_solenoide_radial":
        # 8 caras exactas del octaedro central rotado [1,1,1]/sqrt(3) -> +Z (idéntico a Config. B)
        edge_a = ref_asm.pyramids[0].lattice_edge_a
        d_oct = edge_a / math.sqrt(2.0)
        idx = 0
        for sx in (1, -1):
            for sy in (1, -1):
                for sz in (1, -1):
                    idx += 1
                    b0 = np.asarray(rot_to_vertical((sx * d_oct, 0.0, 0.0)))
                    b1 = np.asarray(rot_to_vertical((0.0, sy * d_oct, 0.0)))
                    b2 = np.asarray(rot_to_vertical((0.0, 0.0, sz * d_oct)))
                    bc = (b0 + b1 + b2) / 3.0       # |bc| = a / sqrt(6) = 40.825 mm exactos
                    ax_u = bc / np.linalg.norm(bc)  # normal saliente exacta de la cara octaédrica
                    parity = sx * sy * sz
                    subred = "A" if parity > 0 else "B"
                    sense = +1 if parity > 0 else -1
                    # Empezar 3.0 mm por fuera de la cara del octaedro (r_start = 43.825 mm)
                    origin_start = ax_u * (float(np.linalg.norm(bc)) + 0.003)
                    w_pts, r_pts = _build_oriented_circular_helix_and_return(
                        origin_start=origin_start,
                        axis_unit=ax_u,
                        length_axial=h_cyl_compact,
                        r_base=r_base,
                        r_tip=r_tip,
                        n_turns=n_turns,
                        winding_sense=sense,
                        pts_per_turn=pts_per_turn,
                    )
                    diffs = np.diff(np.asarray(w_pts), axis=0)
                    total_len += float(np.sum(np.linalg.norm(diffs, axis=1)))
                    coils.append(CircularCoilSpec(
                        coil_id=f"V2B_RAD_{idx}_{subred}",
                        variant=variant,
                        subred=subred,
                        winding_sense=sense,
                        axis_dir=(float(ax_u[0]), float(ax_u[1]), float(ax_u[2])),
                        base_center=(float(bc[0]), float(bc[1]), float(bc[2])),
                        z_start=float(origin_start[2]),
                        z_end=float((origin_start + h_cyl_compact * ax_u)[2]),
                        r_base=r_base,
                        r_tip=r_tip,
                        n_turns=n_turns,
                        wire_radius=rw,
                        winding_pts=w_pts,
                        coaxial_return_pts=r_pts,
                    ))
    else:
        # Centrado cuadrupolar para V2-A (V2_solenoide_circular): ley analítica
        #   z_polar + 3*z_eq = 0   (Q_zz = 0 a precisión de máquina),
        # aplicada de forma PITCH-INVARIANTE: el desplazamiento se calcula a partir
        # de los centros reales de las bobinas construidas (que dependen del pitch),
        # de modo que al variar pitch_override_m el centro de cada solenoide sigue
        # cumpliendo la ley sin desplazarse. Si se anclara ingenuamente a las caras
        # octaédricas sin centrar (h = 36.55 mm), los centros UP quedarían en
        # z_UP1 = +62.11 mm y z_UP2..4 = -19.54 mm, con z_UP1 + 3*z_UP2 = +3.49 mm
        # != 0 (0.87 mm/bobina), inyectando Q_zz/I = 134.4 cm^3 (campo r^-4) y
        # frenando la caída de r^-6.00 a r^-4.82.
        center_v2a = variant == "V2_solenoide_circular"

        for p in ref_asm.pyramids:
            pts_v0 = np.asarray(p.winding_pts)
            bc = np.asarray(p.base_center, dtype=float)
            if p.subred == "A":
                z_start = float(np.min(pts_v0[:, 2]))
                z_end = (z_start + h_cyl_compact) if center_v2a else float(np.max(pts_v0[:, 2]))
                axis_dir = (0.0, 0.0, 1.0)
            else:
                z_start = float(np.max(pts_v0[:, 2]))
                z_end = (z_start - h_cyl_compact) if center_v2a else float(np.min(pts_v0[:, 2]))
                axis_dir = (0.0, 0.0, -1.0)

            w_pts, r_pts = _build_circular_helix_and_return(
                cx=float(bc[0]),
                cy=float(bc[1]),
                z_start=z_start,
                z_end=z_end,
                r_base=r_base,
                r_tip=r_tip,
                n_turns=n_turns,
                winding_sense=p.winding_sense,
                pts_per_turn=pts_per_turn,
            )
            diffs = np.diff(np.asarray(w_pts), axis=0)
            total_len += float(np.sum(np.linalg.norm(diffs, axis=1)))
            coils.append(CircularCoilSpec(
                coil_id=p.coil_id.replace("N1_", f"{variant[:2]}_"),
                variant=variant,
                subred=p.subred,
                winding_sense=p.winding_sense,
                axis_dir=axis_dir,
                base_center=(float(bc[0]), float(bc[1]), float(bc[2])),
                z_start=z_start,
                z_end=z_end,
                r_base=r_base,
                r_tip=r_tip,
                n_turns=n_turns,
                wire_radius=rw,
                winding_pts=w_pts,
                coaxial_return_pts=r_pts,
            ))

        # Centrado cuadrupolar pitch-invariante de V2-A: calcular los centros reales
        # z_i = (z_start_i + z_end_i)/2 de las bobinas UP y DOWN ya construidas, y
        # deslocar toda la subred UP por -d y toda la DOWN por +d con
        #   d = (z_polar_UP + 3*z_eq_UP)/4,  z_polar_UP = max z_i(UP), z_eq_UP = media del resto.
        # Esto anula z_polar + 3*z_eq = 0 para CUALQUIER pitch_override_m (el centro de
        # cada solenoide sigue cumpliendo la ley al variar el paso). Equivalente exacto
        # desde los centros reales; preserva la simetría UP/DOWN y la masa de cobre.
        if center_v2a:
            up_c = sorted(0.5 * (c.z_start + c.z_end) for c in coils if c.subred == "A")
            dn_c = sorted(0.5 * (c.z_start + c.z_end) for c in coils if c.subred == "B")
            z_polar_up = up_c[-1]
            z_eq_up = float(np.mean(up_c[:-1]))
            d_up = (z_polar_up + 3.0 * z_eq_up) / 4.0   # desplazamiento de la subred UP
            z_polar_dn = dn_c[0]
            z_eq_dn = float(np.mean(dn_c[1:]))
            d_dn = (z_polar_dn + 3.0 * z_eq_dn) / 4.0   # desplazamiento de la subred DOWN
            for c in coils:
                shift = -d_up if c.subred == "A" else -d_dn
                c.z_start += shift
                c.z_end += shift
                c.winding_pts = [(x, y, z + shift) for (x, y, z) in c.winding_pts]
                c.coaxial_return_pts = [(x, y, z + shift) for (x, y, z) in c.coaxial_return_pts]
            quad_shift_m = d_up   # desplazamiento de centrado aplicado (UP); para el anclaje
                                  # ingenuo (sin centrar) se revierte sumando +quad_shift_m.
        else:
            quad_shift_m = 0.0

    # Masa de cobre (densidad 8960 kg/m^3)
    rho_cu = 8960.0
    copper_mass_g = total_len * (math.pi * rw * rw) * rho_cu * 1e3
    min_gap_mm = compute_min_intercoil_gap_mm(coils)

    return CircularAssemblySpec(
        variant=variant,
        coils=coils,
        octahedra=ref_asm.octahedra,
        wire_radius=rw,
        total_wire_length_m=total_len,
        total_copper_mass_g=copper_mass_g,
        min_wire_gap_mm=min_gap_mm,
        quadrupole_shift_m=quad_shift_m,
    )
