"""
geometry_core.py — Single Source of Truth (SSOT) para Tetra-Coil-Research.

Arquitectura canonica coaxial vertical (+Z / -Z) con espiras HORIZONTALES (plano XY):
  - Se rota exactamente la red FCC/IVM llevando la diagonal [1,1,1]/sqrt(3) al eje vertical +Z.
  - TODAS las bobinas piramidales (4+4 en Nivel 1; 32+32 en Nivel 2) tienen:
      * Su base triangular 100% HORIZONTAL (paralela al plano XY).
      * Su eje de bobinado 100% VERTICAL:
          - Mitad ascendentes (`TET_A`, 4 en N1 / 32 en N2): punta mirando ARRIBA (+Z),
            espiras horizontales con giro antihorario (+1, regla mano derecha -> B hacia +Z).
          - Mitad descendentes (`TET_B`, 4 en N1 / 32 en N2): punta mirando ABAJO (-Z),
            espiras horizontales con giro horario (-1, sentido invertido -> B hacia -Z).
  - TODOS los vacios octaedricos (1 central en Nivel 1; 14 internos en Nivel 2) quedan tambien
    de pie coaxiales con Z (caras triangulares superior/inferior horizontales, ecuador hexagonal
    horizontal), alojando bobinas octaedricas complementarias con espiras horizontales en XY
    (conmutables hueco vs relleno).

Python puro (solo `math`/`dataclasses`): ejecucion 100% identica en simulacion EM y Blender 5.3.
"""

from dataclasses import dataclass, field
import math
from typing import Dict, List, Tuple

Vec3 = Tuple[float, float, float]


# ==============================================================================
# ALGEBRA VECTORIAL Y ROTACION EXACTA [1,1,1]/sqrt(3) -> (0,0,+1)
# ==============================================================================
def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_norm(a: Vec3) -> float:
    return math.sqrt(v_dot(a, a))


def v_unit(a: Vec3) -> Vec3:
    n = v_norm(a)
    if n < 1e-15:
        raise ValueError("Vector de longitud nula")
    return (a[0] / n, a[1] / n, a[2] / n)


def v_dist(a: Vec3, b: Vec3) -> float:
    return v_norm(v_sub(a, b))


# Matriz ortonormal exacta R (det=+1) que lleva [1,1,1]/sqrt(3) al eje vertical +Z
_RZ = v_unit((1.0, 1.0, 1.0))
_RX = v_unit((1.0, -1.0, 0.0))
_RY = v_cross(_RZ, _RX)


def rot_to_vertical(p: Vec3) -> Vec3:
    """Rota coordenadas de red cubica al marco canonico con [1,1,1] en +Z vertical."""
    return (v_dot(_RX, p), v_dot(_RY, p), v_dot(_RZ, p))


# ==============================================================================
# ESTRUCTURAS DE DATOS SSOT
# ==============================================================================
@dataclass
class PyramidCoilSpec:
    coil_id: str
    subred: str                         # 'A' (punta ARRIBA +Z) o 'B' (punta ABAJO -Z)
    winding_sense: int                  # +1 (CCW en XY -> B=+Z) para 'A'; -1 (CW en XY -> B=-Z) para 'B'
    star_id: int                        # 0 en Nivel 1; 0..7 en Nivel 2
    cube_ijk: Tuple[int, int, int]      # indice entero unico de celda cubica en red FCC
    cell_base_verts: Tuple[Vec3, Vec3, Vec3]  # 3 vertices exactos de la base HORIZONTAL (misma Z)
    cell_apex_vert: Vec3                # 4o vertice exacto (punta vertical +Z o -Z)
    base_center: Vec3                   # centroide de la base horizontal
    axis_dir: Vec3                      # (0,0,+1) para 'A' o (0,0,-1) para 'B'
    u_axis: Vec3                        # eje horizontal X local (en plano XY, hacia vertice 0)
    v_axis: Vec3                        # eje horizontal Y local (en plano XY, perpendicular a u)
    lattice_edge_a: float               # arista a de la celda tetraedrica regular
    coil_base_edge: float               # arista fisica de la base de la bobina (< a)
    height_tet: float                   # altura completa H = a_coil*sqrt(2/3)
    height_coil: float                  # altura truncada del bobinado/armazon
    corner_fillet_base: float           # redondeo (fillet) en las 3 aristas laterales
    n_turns: int                        # vueltas helicoidales continuas
    wire_radius: float                  # radio del hilo conductor
    rib_radius: float                   # radio de las 3 costillas esqueleticas abiertas
    winding_pts: List[Vec3] = field(default_factory=list)         # trayectoria 3D continua (espiras en XY)
    frame_base_ring: List[Vec3] = field(default_factory=list)     # aro triangular horizontal base
    frame_tip_ring: List[Vec3] = field(default_factory=list)      # aro triangular horizontal punta
    frame_ribs: List[Tuple[Vec3, Vec3]] = field(default_factory=list)  # 3 costillas laterales


@dataclass
class OctahedronCoilSpec:
    oct_id: str
    role: str                           # 'star_center' o 'bridge_axial'
    center: Vec3
    lattice_edge_a: float
    vertices: Tuple[Vec3, Vec3, Vec3, Vec3, Vec3, Vec3]
    wire_radius: float
    scale_in_void: float
    # Bobina octaedrica horizontal (espiras paralelas a XY: triangulo inferior -> hexagono -> triangulo superior)
    coil_windings: List[List[Vec3]] = field(default_factory=list)


@dataclass
class AssemblySpec:
    name: str
    level: int                          # 1 (8 modulos) o 2 (64 modulos)
    lattice_edge_a: float
    pyramids: List[PyramidCoilSpec]
    octahedra: List[OctahedronCoilSpec]
    lattice_vertices: List[Vec3]
    # Modo O-2 (opcional): 8 sub-tetraedros fractales exactos de arista a/2 (4 UP + 4 DOWN en XY)
    # alojados dentro del vacio octaedrico central con cero colisiones
    o2_inner_subtets: List[PyramidCoilSpec] = field(default_factory=list)


# ==============================================================================
# MUESTREO DE ESPIRA TRIANGULAR CON FILLETS (HORIZONTALES EN XY, SENTIDO +1/-1)
# ==============================================================================
def sample_rounded_tri_2d(side: float, corner_r: float, frac: float, sense: int = 1) -> Tuple[float, float]:
    """
    Muestrea un punto 2D C1-continuo en un triangulo equilatero con esquinas redondeadas.
    `sense = +1`: recorrido antihorario (CCW en XY, para piramides con punta +Z).
    `sense = -1`: recorrido horario (CW en XY, invertido para piramides con punta -Z).
    """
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
    else:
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


def local_to_world(origin: Vec3, u: Vec3, v: Vec3, axis: Vec3, x: float, y: float, h: float) -> Vec3:
    """Transforma (x, y en plano XY horizontal, h a lo largo de axis_dir) a mundo."""
    return (
        origin[0] + u[0] * x + v[0] * y + axis[0] * h,
        origin[1] + u[1] * x + v[1] * y + axis[1] * h,
        origin[2] + u[2] * x + v[2] * y + axis[2] * h,
    )


def _populate_pyramid_geometry(
    spec: PyramidCoilSpec,
    samples_per_turn: int = 36,
    h_lift_from_base: float = 0.0,
) -> None:
    """
    Calcula la helice continua 3D con espiras paralelas al plano XY horizontal:
      - Para `subred == 'A'` (punta ARRIBA +Z): asciende desde base inferior hacia punta +Z (giro +1 CCW).
      - Para `subred == 'B'` (punta ABAJO -Z): desciende desde base superior hacia punta -Z (giro -1 CW).
    """
    h_tet = spec.height_tet
    h_coil = spec.height_coil
    h_start = h_lift_from_base + spec.wire_radius * 1.4
    h_end = h_lift_from_base + h_coil - spec.wire_radius * 1.4
    total_steps = spec.n_turns * samples_per_turn

    pts: List[Vec3] = []
    for i in range(total_steps + 1):
        t = i / total_steps
        h = h_start + t * (h_end - h_start)
        h_rel = h - h_lift_from_base
        scale = 1.0 - (h_rel / h_tet)
        side_now = scale * spec.coil_base_edge
        rc_now = max(spec.wire_radius * 1.15, scale * spec.corner_fillet_base)
        frac = (i % samples_per_turn) / samples_per_turn
        lx, ly = sample_rounded_tri_2d(side_now, rc_now, frac, sense=spec.winding_sense)
        pts.append(local_to_world(spec.base_center, spec.u_axis, spec.v_axis, spec.axis_dir, lx, ly, h))
    spec.winding_pts = pts

    # Armazon esqueletico abierto (3 costillas internas + aro base horizontal + aro punta horizontal)
    inset_side = spec.wire_radius * 2.0 * math.sqrt(3.0) * 1.15
    s_base_frame = max(0.004, spec.coil_base_edge - inset_side)
    scale_tip = 1.0 - (h_coil / h_tet)
    s_tip_frame = max(0.003, scale_tip * spec.coil_base_edge - inset_side * 0.7)

    R_bf = s_base_frame / math.sqrt(3.0)
    R_tf = s_tip_frame / math.sqrt(3.0)

    base_corners: List[Vec3] = []
    tip_corners: List[Vec3] = []
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0
        ca, sa = math.cos(ang), math.sin(ang)
        pb = local_to_world(spec.base_center, spec.u_axis, spec.v_axis, spec.axis_dir, R_bf * ca, R_bf * sa, h_lift_from_base)
        pt = local_to_world(spec.base_center, spec.u_axis, spec.v_axis, spec.axis_dir, R_tf * ca, R_tf * sa, h_lift_from_base + h_coil)
        base_corners.append(pb)
        tip_corners.append(pt)

    spec.frame_base_ring = base_corners
    spec.frame_tip_ring = tip_corners
    spec.frame_ribs = [(base_corners[k], tip_corners[k]) for k in range(3)]


# ==============================================================================
# BOBINA OCTAEDRICA COMPLEMENTARIA HORIZONTAL (COAXIAL Z, PLANO XY)
# ==============================================================================
def _build_octahedron_spec(
    oct_id: str,
    role: str,
    center_raw: Vec3,
    edge_a: float,
    scale_in_void: float,
    n_turns: int,
    wire_radius: float,
) -> OctahedronCoilSpec:
    """
    Construye un vacio octaedrico regular de pie coaxial con +Z (triangulo inferior horizontal,
    ecuador hexagonal horizontal, triangulo superior horizontal invertido) y su bobina
    complementaria enrollada en ESPIRAS HORIZONTALES paralelas al plano XY.
    """
    d = edge_a / math.sqrt(2.0)
    cxr, cyr, czr = center_raw
    raw_verts = (
        (cxr + d, cyr, czr), (cxr - d, cyr, czr),
        (cxr, cyr + d, czr), (cxr, cyr - d, czr),
        (cxr, cyr, czr + d), (cxr, cyr, czr - d),
    )
    verts = tuple(rot_to_vertical(v) for v in raw_verts)
    center = rot_to_vertical(center_raw)

    # Separar los 3 vertices superiores (z = z_c + h/2) y los 3 inferiores (z = z_c - h/2)
    top3 = sorted([v for v in verts if v[2] > center[2]], key=lambda p: math.atan2(p[1] - center[1], p[0] - center[0]))
    bot3 = sorted([v for v in verts if v[2] < center[2]], key=lambda p: math.atan2(p[1] - center[1], p[0] - center[0]))
    assert len(top3) == 3 and len(bot3) == 3

    # En el octaedro antiprismatico, cada vertice inferior k se conecta a dos vertices superiores
    # formando 6 aristas laterales ordenadas angularmente alrededor de Z.
    # Encontrar las 6 aristas laterales (pares (b, t) de longitud edge_a) ordenadas por angulo medio en XY:
    side_edges = []
    for b in bot3:
        for t in top3:
            if abs(v_dist(b, t) - edge_a) < 1e-6:
                mid = v_scale(v_add(b, t), 0.5)
                ang = math.atan2(mid[1] - center[1], mid[0] - center[0])
                side_edges.append((ang, b, t))
    side_edges.sort(key=lambda item: item[0])
    assert len(side_edges) == 6

    # La seccion horizontal del octaedro a fraccion s in [0, 1] (de base inferior a superior)
    # tiene exactamente 6 vertices: b + s*(t - b) sobre las 6 aristas laterales!
    # En s=0.5 es un hexagono regular perfecto; hacia s=0/1 se cierra suavemente en triangulo.
    # Escalamos cada punto hacia `center` por `scale_in_void` => confinamiento estricto garantizado!
    s_min, s_max = 0.14, 0.86
    samples_per_turn = 30
    total_s = n_turns * samples_per_turn
    pts: List[Vec3] = []
    for i in range(total_s + 1):
        u_prog = i / total_s
        s_h = s_min + u_prog * (s_max - s_min)
        # 6 vertices del corte horizontal a altura s_h escalados por scale_in_void
        hex_ring = []
        for (_, b, t) in side_edges:
            p_raw = (
                b[0] + s_h * (t[0] - b[0]),
                b[1] + s_h * (t[1] - b[1]),
                b[2] + s_h * (t[2] - b[2]),
            )
            p_sc = v_add(center, v_scale(v_sub(p_raw, center), scale_in_void))
            hex_ring.append(p_sc)
        # Interpolar suavemente a lo largo del perimetro del hexagono horizontal
        frac = (i % samples_per_turn) / samples_per_turn
        seg_f = frac * 6.0
        seg = int(seg_f) % 6
        lt = seg_f - seg
        p0 = hex_ring[seg]
        p1 = hex_ring[(seg + 1) % 6]
        pts.append((
            p0[0] + (p1[0] - p0[0]) * lt,
            p0[1] + (p1[1] - p0[1]) * lt,
            p0[2] + (p1[2] - p0[2]) * lt,
        ))

    return OctahedronCoilSpec(
        oct_id=oct_id,
        role=role,
        center=center,
        lattice_edge_a=edge_a,
        vertices=verts,
        wire_radius=wire_radius,
        scale_in_void=scale_in_void,
        coil_windings=[pts],
    )


# ==============================================================================
# CONSTRUCTORES CANONICOS COAXIALES VERTICALES: NIVEL 1 (8) Y NIVEL 2 (64)
# ==============================================================================
def _build_stella_8_around(
    center_oct_raw: Vec3,
    star_id: int,
    grid_oct_ijk: Tuple[int, int, int],
    edge_a: float,
    coil_base_edge: float,
    height_fraction: float,
    corner_fillet_base: float,
    n_turns: int,
    wire_radius: float,
    rib_radius: float,
    samples_per_turn: int,
    id_prefix: str,
) -> List[PyramidCoilSpec]:
    """
    Construye exactamente 8 bobinas piramidales regulares en el marco rotado ([1,1,1] -> +Z):
      - 4 piramides TET_A con base HORIZONTAL (XY) y punta mirando ARRIBA (+Z), giro +1 (CCW).
      - 4 piramides TET_B con base HORIZONTAL (XY) y punta mirando ABAJO (-Z), giro -1 (CW).
    """
    d = edge_a / math.sqrt(2.0)
    cxr, cyr, czr = center_oct_raw
    gu, gv, gw = grid_oct_ijk
    h_lift = (edge_a - coil_base_edge) * 0.14

    pyramids: List[PyramidCoilSpec] = []
    cnt_a, cnt_b = 0, 0
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                raw4 = [
                    (cxr + sx * d, cyr, czr),
                    (cxr, cyr + sy * d, czr),
                    (cxr, cyr, czr + sz * d),
                    (cxr + sx * d, cyr + sy * d, czr + sz * d),
                ]
                rot4 = [rot_to_vertical(p) for p in raw4]

                # Identificar automaticamente los 3 vertices con la MISMA cota Z (base horizontal XY!)
                # y el 4o vertice que es la punta vertical (+Z o -Z)!
                z_groups: Dict[float, List[Vec3]] = {}
                for pt in rot4:
                    zk = round(pt[2], 7)
                    z_groups.setdefault(zk, []).append(pt)
                base_list = [g for g in z_groups.values() if len(g) == 3][0]
                apex = [g for g in z_groups.values() if len(g) == 1][0][0]

                base_c = (
                    sum(p[0] for p in base_list) / 3.0,
                    sum(p[1] for p in base_list) / 3.0,
                    sum(p[2] for p in base_list) / 3.0,
                )

                # Ordenar los 3 vertices de la base en sentido antihorario (+Z arriba) en plano XY
                base_sorted = sorted(base_list, key=lambda p: math.atan2(p[1] - base_c[1], p[0] - base_c[0]))
                p0, p1, p2 = base_sorted[0], base_sorted[1], base_sorted[2]

                is_up = apex[2] > base_c[2]
                axis_dir = (0.0, 0.0, 1.0) if is_up else (0.0, 0.0, -1.0)
                subred = "A" if is_up else "B"
                winding_sense = +1 if is_up else -1

                # Base ortonormal en plano XY horizontal (u hacia vertice 0, v = (+Z) x u en XY)
                u_ax = v_unit((p0[0] - base_c[0], p0[1] - base_c[1], 0.0))
                v_ax = (-u_ax[1], u_ax[0], 0.0)

                ci = gu if sx == 1 else gu - 1
                cj = gv if sy == 1 else gv - 1
                ck = gw if sz == 1 else gw - 1

                if subred == "A":
                    cnt_a += 1
                    cid = f"{id_prefix}_UP{cnt_a}"
                else:
                    cnt_b += 1
                    cid = f"{id_prefix}_DN{cnt_b}"

                h_tet = coil_base_edge * math.sqrt(2.0 / 3.0)
                h_coil = height_fraction * h_tet

                spec = PyramidCoilSpec(
                    coil_id=cid,
                    subred=subred,
                    winding_sense=winding_sense,
                    star_id=star_id,
                    cube_ijk=(ci, cj, ck),
                    cell_base_verts=(p0, p1, p2),
                    cell_apex_vert=apex,
                    base_center=base_c,
                    axis_dir=axis_dir,
                    u_axis=u_ax,
                    v_axis=v_ax,
                    lattice_edge_a=edge_a,
                    coil_base_edge=coil_base_edge,
                    height_tet=h_tet,
                    height_coil=h_coil,
                    corner_fillet_base=corner_fillet_base,
                    n_turns=n_turns,
                    wire_radius=wire_radius,
                    rib_radius=rib_radius,
                )
                _populate_pyramid_geometry(spec, samples_per_turn=samples_per_turn, h_lift_from_base=h_lift)
                pyramids.append(spec)
    return pyramids


def build_octahedron_subtets_o2(
    center_oct_raw: Vec3 = (0.0, 0.0, 0.0),
    edge_a: float = 0.100,
    sub_coil_base_edge: float = 0.041,
    height_fraction: float = 0.82,
    corner_fillet_base: float = 0.0014,
    n_turns: int = 10,
    wire_radius: float = 0.00058,
    rib_radius: float = 0.00085,
    samples_per_turn: int = 24,
    id_prefix: str = "O2_IN",
) -> List[PyramidCoilSpec]:
    """
    Modo O-2: Construye exactamente 8 sub-tetraedros regulares de arista a/2
    (4 UP +Z [CCW] + 4 DOWN -Z [CW], todos con bases y espiras HORIZONTALES en XY)
    que encajan al milimetro dentro del octaedro regular de arista `edge_a`,
    convergiendo todos al centro del octaedro sin solapes ni colisiones.
    """
    d = edge_a / math.sqrt(2.0)
    a_sub = edge_a * 0.5
    cxr, cyr, czr = center_oct_raw
    h_lift = (a_sub - sub_coil_base_edge) * 0.16

    subtets: List[PyramidCoilSpec] = []
    cnt_a, cnt_b = 0, 0
    for idx_q, (sx, sy, sz) in enumerate(
        (sx, sy, sz) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)
    ):
        # Vertices exactos del sub-tetraedro de arista a/2: centro + 3 puntos medios de aristas de la cara
        raw4 = [
            (cxr, cyr, czr),
            (cxr + sx * d * 0.5, cyr + sy * d * 0.5, czr),
            (cxr + sx * d * 0.5, cyr, czr + sz * d * 0.5),
            (cxr, cyr + sy * d * 0.5, czr + sz * d * 0.5),
        ]
        rot4 = [rot_to_vertical(p) for p in raw4]

        z_groups: Dict[float, List[Vec3]] = {}
        for pt in rot4:
            z_groups.setdefault(round(pt[2], 7), []).append(pt)
        base_list = [g for g in z_groups.values() if len(g) == 3][0]
        apex = [g for g in z_groups.values() if len(g) == 1][0][0]

        base_c = (
            sum(p[0] for p in base_list) / 3.0,
            sum(p[1] for p in base_list) / 3.0,
            sum(p[2] for p in base_list) / 3.0,
        )
        base_sorted = sorted(base_list, key=lambda p: math.atan2(p[1] - base_c[1], p[0] - base_c[0]))
        p0, p1, p2 = base_sorted[0], base_sorted[1], base_sorted[2]

        is_up = apex[2] > base_c[2]
        axis_dir = (0.0, 0.0, 1.0) if is_up else (0.0, 0.0, -1.0)
        subred = "A" if is_up else "B"
        winding_sense = +1 if is_up else -1

        u_ax = v_unit((p0[0] - base_c[0], p0[1] - base_c[1], 0.0))
        v_ax = (-u_ax[1], u_ax[0], 0.0)

        if subred == "A":
            cnt_a += 1
            cid = f"{id_prefix}_UP{cnt_a}"
        else:
            cnt_b += 1
            cid = f"{id_prefix}_DN{cnt_b}"

        h_tet = sub_coil_base_edge * math.sqrt(2.0 / 3.0)
        h_coil = height_fraction * h_tet

        spec = PyramidCoilSpec(
            coil_id=cid,
            subred=subred,
            winding_sense=winding_sense,
            star_id=-1,
            cube_ijk=(100 + sx, 100 + sy, 100 + sz),
            cell_base_verts=(p0, p1, p2),
            cell_apex_vert=apex,
            base_center=base_c,
            axis_dir=axis_dir,
            u_axis=u_ax,
            v_axis=v_ax,
            lattice_edge_a=a_sub,
            coil_base_edge=sub_coil_base_edge,
            height_tet=h_tet,
            height_coil=h_coil,
            corner_fillet_base=corner_fillet_base,
            n_turns=n_turns,
            wire_radius=wire_radius,
            rib_radius=rib_radius,
        )
        _populate_pyramid_geometry(spec, samples_per_turn=samples_per_turn, h_lift_from_base=h_lift)
        subtets.append(spec)
    return subtets


def build_nivel1_stella8(
    edge_a: float = 0.100,
    coil_base_edge: float = 0.088,
    height_fraction: float = 0.86,
    corner_fillet_base: float = 0.0030,
    n_turns: int = 18,
    wire_radius: float = 0.00095,
    rib_radius: float = 0.0016,
    oct_scale_in_void: float = 0.72,
    oct_n_turns: int = 14,
    oct_wire_radius: float = 0.00085,
    samples_per_turn: int = 36,
) -> AssemblySpec:
    """Nivel 1 coaxial vertical: 4 UP + 4 DOWN + O-1 (1 octaedro) + O-2 (8 sub-tetraedros a/2)."""
    pyramids = _build_stella_8_around(
        center_oct_raw=(0.0, 0.0, 0.0),
        star_id=0,
        grid_oct_ijk=(0, 0, 0),
        edge_a=edge_a,
        coil_base_edge=coil_base_edge,
        height_fraction=height_fraction,
        corner_fillet_base=corner_fillet_base,
        n_turns=n_turns,
        wire_radius=wire_radius,
        rib_radius=rib_radius,
        samples_per_turn=samples_per_turn,
        id_prefix="N1",
    )
    oct0 = _build_octahedron_spec(
        oct_id="N1_OCT_0",
        role="star_center",
        center_raw=(0.0, 0.0, 0.0),
        edge_a=edge_a,
        scale_in_void=oct_scale_in_void,
        n_turns=oct_n_turns,
        wire_radius=oct_wire_radius,
    )
    o2_subtets = build_octahedron_subtets_o2(
        center_oct_raw=(0.0, 0.0, 0.0),
        edge_a=edge_a,
        sub_coil_base_edge=edge_a * 0.41,
        samples_per_turn=24,
        id_prefix="N1_O2",
    )
    vset = {}
    for p in pyramids:
        for v in (*p.cell_base_verts, p.cell_apex_vert):
            vset[(round(v[0], 6), round(v[1], 6), round(v[2], 6))] = v
    return AssemblySpec(
        name="Nivel1_Stella8_CoaxialZ",
        level=1,
        lattice_edge_a=edge_a,
        pyramids=pyramids,
        octahedra=[oct0],
        lattice_vertices=list(vset.values()),
        o2_inner_subtets=o2_subtets,
    )


def build_nivel2_matriz64(
    edge_a: float = 0.060,
    coil_base_edge: float = 0.050,
    height_fraction: float = 0.84,
    corner_fillet_base: float = 0.0018,
    n_turns: int = 10,
    wire_radius: float = 0.00062,
    rib_radius: float = 0.00095,
    oct_scale_in_void: float = 0.68,
    oct_n_turns: int = 8,
    oct_wire_radius: float = 0.00058,
    samples_per_turn: int = 24,
) -> AssemblySpec:
    """Nivel 2 coaxial vertical: 32 piramides UP (+Z) + 32 piramides DOWN (-Z) + 14 octaedros horizontales."""
    d = edge_a / math.sqrt(2.0)
    pyramids: List[PyramidCoilSpec] = []
    octahedra: List[OctahedronCoilSpec] = []

    star_idx = 0
    for gx in (-1, 1):
        for gy in (-1, 1):
            for gz in (-1, 1):
                c_raw = (gx * d, gy * d, gz * d)
                pyrs = _build_stella_8_around(
                    center_oct_raw=c_raw,
                    star_id=star_idx,
                    grid_oct_ijk=(gx, gy, gz),
                    edge_a=edge_a,
                    coil_base_edge=coil_base_edge,
                    height_fraction=height_fraction,
                    corner_fillet_base=corner_fillet_base,
                    n_turns=n_turns,
                    wire_radius=wire_radius,
                    rib_radius=rib_radius,
                    samples_per_turn=samples_per_turn,
                    id_prefix=f"N2_S{star_idx}",
                )
                pyramids.extend(pyrs)
                octahedra.append(_build_octahedron_spec(
                    oct_id=f"N2_OCT_S{star_idx}",
                    role="star_center",
                    center_raw=c_raw,
                    edge_a=edge_a,
                    scale_in_void=oct_scale_in_void,
                    n_turns=oct_n_turns,
                    wire_radius=oct_wire_radius,
                ))
                star_idx += 1

    bridge_coords = [
        ("PX", ( d, 0.0, 0.0)), ("NX", (-d, 0.0, 0.0)),
        ("PY", (0.0,  d, 0.0)), ("NY", (0.0, -d, 0.0)),
        ("PZ", (0.0, 0.0,  d)), ("NZ", (0.0, 0.0, -d)),
    ]
    for tag, c_br in bridge_coords:
        octahedra.append(_build_octahedron_spec(
            oct_id=f"N2_OCT_BR_{tag}",
            role="bridge_axial",
            center_raw=c_br,
            edge_a=edge_a,
            scale_in_void=oct_scale_in_void,
            n_turns=oct_n_turns,
            wire_radius=oct_wire_radius,
        ))

    vset = {}
    for p in pyramids:
        for v in (*p.cell_base_verts, p.cell_apex_vert):
            vset[(round(v[0], 6), round(v[1], 6), round(v[2], 6))] = v

    return AssemblySpec(
        name="Nivel2_Matriz64_CoaxialZ",
        level=2,
        lattice_edge_a=edge_a,
        pyramids=pyramids,
        octahedra=octahedra,
        lattice_vertices=list(vset.values()),
    )


# ==============================================================================
# VERIFICACION MATEMATICA DE INVARIANTES, PLANO XY Y CERO COLISIONES
# ==============================================================================
def _point_inside_tetrahedron_margin(pt: Vec3, verts: Tuple[Vec3, Vec3, Vec3, Vec3]) -> float:
    center = tuple(sum(v[k] for v in verts) / 4.0 for k in range(3))
    min_d = 1e9
    for opp_idx in range(4):
        face = [verts[i] for i in range(4) if i != opp_idx]
        n = v_unit(v_cross(v_sub(face[1], face[0]), v_sub(face[2], face[0])))
        if v_dot(n, v_sub(center, face[0])) < 0.0:
            n = v_scale(n, -1.0)
        dist = v_dot(v_sub(pt, face[0]), n)
        if dist < min_d:
            min_d = dist
    return min_d


def _point_inside_octahedron_margin(pt: Vec3, oct_c: OctahedronCoilSpec) -> float:
    """Distancia minima firmada de `pt` a las 8 caras del octaedro regular `oct_c`."""
    c = oct_c.center
    # Normales de las 8 caras = R @ (+-1, +-1, +-1)/sqrt(3); distancia del centro a cada cara = a/sqrt(6)
    r_in = oct_c.lattice_edge_a / math.sqrt(6.0)
    min_d = 1e9
    rel = v_sub(pt, c)
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            for sz in (1.0, -1.0):
                n_out = rot_to_vertical(v_unit((sx, sy, sz)))
                dist = r_in - v_dot(rel, n_out)
                if dist < min_d:
                    min_d = dist
    return min_d


def verify_assembly_geometry(asm: AssemblySpec) -> Dict[str, float]:
    """
    Verifica TODOS los invariantes geometricos y la condicion coaxial horizontal XY:
      1. Celdas cubicas 100% disjuntas.
      2. Paridad exacta UP/DOWN: 4 UP + 4 DOWN (Nivel 1) o 32 UP + 32 DOWN (Nivel 2).
      3. Todas las bases son estrictamente HORIZONTALES (misma Z) y todos los ejes son (0,0,+-1).
      4. Sentido de giro en plano XY estrictamente +1 (CCW) para UP y -1 (CW) para DOWN.
      5. Aristas regulares exactas (tol 1e-9) y CERO colisiones en piramides y octaedros.
    """
    a = asm.lattice_edge_a
    cubes = [p.cube_ijk for p in asm.pyramids]
    assert len(cubes) == len(set(cubes)), "ERROR: Celdas tetraedricas duplicadas!"

    n_up = sum(1 for p in asm.pyramids if p.subred == "A")
    n_dn = sum(1 for p in asm.pyramids if p.subred == "B")
    expected_half = 4 if asm.level == 1 else 32
    assert n_up == expected_half and n_dn == expected_half, f"Conteo UP/DOWN invalido: {n_up}+{n_dn}"

    min_pyr_margin = 1e9
    max_edge_err = 0.0
    max_base_z_spread = 0.0

    for p in asm.pyramids:
        # Verificar base horizontal exacta en XY
        zs = [v[2] for v in p.cell_base_verts]
        z_spread = max(zs) - min(zs)
        if z_spread > max_base_z_spread:
            max_base_z_spread = z_spread
        assert z_spread < 1e-12, f"Base no horizontal en {p.coil_id}: spread={z_spread}"

        # Verificar eje estrictamente vertical +Z o -Z y sentido de giro coherente
        if p.subred == "A":
            assert p.axis_dir == (0.0, 0.0, 1.0) and p.winding_sense == +1
        else:
            assert p.axis_dir == (0.0, 0.0, -1.0) and p.winding_sense == -1

        # Verificar signo del area firmada (momento magnetico Z) de la helice proyectada en XY
        area_z = 0.0
        bx, by = p.base_center[0], p.base_center[1]
        for i in range(len(p.winding_pts) - 1):
            x0, y0 = p.winding_pts[i][0] - bx, p.winding_pts[i][1] - by
            x1, y1 = p.winding_pts[i + 1][0] - bx, p.winding_pts[i + 1][1] - by
            area_z += (x0 * y1 - y0 * x1)
        if p.subred == "A":
            assert area_z > 0.0, f"Sentido giro XY incorrecto en {p.coil_id} (esperado CCW > 0)"
        else:
            assert area_z < 0.0, f"Sentido giro XY incorrecto en {p.coil_id} (esperado CW < 0)"

        # Aristas regulares + confinamiento estricto dentro de la celda
        verts4 = (*p.cell_base_verts, p.cell_apex_vert)
        for i in range(4):
            for j in range(i + 1, 4):
                err = abs(v_dist(verts4[i], verts4[j]) - a)
                if err > max_edge_err:
                    max_edge_err = err
        for pt in p.winding_pts:
            m = _point_inside_tetrahedron_margin(pt, verts4) - p.wire_radius
            if m < min_pyr_margin:
                min_pyr_margin = m

    assert max_edge_err < 1e-9, f"Error de arista regular: {max_edge_err}"
    assert min_pyr_margin > 0.0, f"COLISION piramide: margen={min_pyr_margin*1000:.3f} mm"

    # Confinamiento estricto de las bobinas octaedricas dentro de sus vacios
    min_oct_margin = 1e9
    for oct_c in asm.octahedra:
        for loop in oct_c.coil_windings:
            for pt in loop:
                m = _point_inside_octahedron_margin(pt, oct_c) - oct_c.wire_radius
                if m < min_oct_margin:
                    min_oct_margin = m
    assert min_oct_margin > 0.0, f"COLISION octaedro: margen={min_oct_margin*1000:.3f} mm"

    # Confinamiento estricto del Modo O-2 (8 sub-tetraedros fractales a/2 dentro del octaedro central)
    min_o2_margin = 1e9
    if asm.o2_inner_subtets:
        assert len(asm.o2_inner_subtets) == 8
        n_o2_up = sum(1 for p in asm.o2_inner_subtets if p.subred == "A")
        n_o2_dn = sum(1 for p in asm.o2_inner_subtets if p.subred == "B")
        assert n_o2_up == 4 and n_o2_dn == 4
        for p in asm.o2_inner_subtets:
            zs = [v[2] for v in p.cell_base_verts]
            assert (max(zs) - min(zs)) < 1e-12
            verts4 = (*p.cell_base_verts, p.cell_apex_vert)
            for i in range(4):
                for j in range(i + 1, 4):
                    assert abs(v_dist(verts4[i], verts4[j]) - a * 0.5) < 1e-9
            for pt in p.winding_pts:
                m_cell = _point_inside_tetrahedron_margin(pt, verts4) - p.wire_radius
                m_oct = _point_inside_octahedron_margin(pt, asm.octahedra[0]) - p.wire_radius
                m = min(m_cell, m_oct)
                if m < min_o2_margin:
                    min_o2_margin = m
        assert min_o2_margin > 0.0, f"COLISION Modo O-2: margen={min_o2_margin*1000:.3f} mm"

    return {
        "n_pyramids": len(asm.pyramids),
        "n_UP_plusZ": n_up,
        "n_DOWN_minusZ": n_dn,
        "n_octahedra": len(asm.octahedra),
        "n_o2_subtets": len(asm.o2_inner_subtets),
        "n_lattice_vertices": len(asm.lattice_vertices),
        "max_edge_error_m": max_edge_err,
        "max_base_z_spread_m": max_base_z_spread,
        "min_pyramid_clearance_mm": min_pyr_margin * 1000.0,
        "min_octahedron_clearance_mm": min_oct_margin * 1000.0,
        "min_o2_subtet_clearance_mm": (min_o2_margin * 1000.0) if asm.o2_inner_subtets else 0.0,
    }
