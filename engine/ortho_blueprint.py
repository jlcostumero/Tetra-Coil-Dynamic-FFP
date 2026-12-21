# -*- coding: utf-8 -*-
"""
engine/ortho_blueprint.py — Plantilla reutilizable de planos ortográficos
acotados (planta XY + alzado XZ) para toda la familia de papers Tetra-Coil.

Estilo de plano técnico de ingeniería igualado a `fig_t015_vistas_ortogonales`
de TC-2026-01: rejilla fina, colores diferenciados UP (cobre cálido) / DOWN
(azul-plata frío), cavidad central octaédrica punteada, cotas con flechas
doble-punta y cajas de texto redondeadas.

Estrictamente ADITIVO en el núcleo compartido: no altera firmas ni resultados
de TC-2026-01. Compatible con cualquier lista de bobinas del SSOT
(`core/geometry_core.py` pirámides y `core/circular_coils.py` circulares).

Uso típico:
    from engine.ortho_blueprint import draw_orthographic_blueprints
    draw_orthographic_blueprints(
        coils=[...],            # lista de objetos con .winding_pts y .subred
        octahedron=asm.octahedra[0],   # opcional: vacío central
        title="...",
        out_pdf=".../fig.pdf", out_png=".../fig.png",
    )
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

# Colores del plano técnico (idénticos a TC-2026-01 fig_t015)
COL_UP = "#c85a17"      # cobre cálido (subred A, +Z, CCW)
COL_DN = "#1f6f9f"      # azul-plata frío (subred B, -Z, CW)
COL_OCT = "#2e8b57"     # verde esmeralda (octaedro / cavidad)
COL_FRAME = "#444444"


def _purge_png_metadata(path: Path) -> None:
    """Deja sólo IHDR/PLTE/IDAT/IEND (elimina eXIf/tEXt/iTXt/zTXt)."""
    import struct
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return
    out = bytearray(data[:8])
    pos = 8
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        chunk = data[pos:pos + 12 + ln]
        if ctype.decode("latin1") not in ("eXIf", "tEXt", "iTXt", "zTXt"):
            out += chunk
        pos += 12 + ln
    Path(path).write_bytes(bytes(out))


def _proj_xy(pts):
    arr = np.asarray(pts, dtype=float) * 1e3
    return arr[:, 0], arr[:, 1]


def _proj_xz(pts):
    arr = np.asarray(pts, dtype=float) * 1e3
    return arr[:, 0], arr[:, 2]


def _draw_octahedron_edges(ax, oct_spec, proj_fn, color=COL_FRAME, lw=1.0, ls="--", alpha=0.65):
    """Aristas del octaedro central (vacío) proyectadas al plano dado."""
    verts = np.asarray(oct_spec.vertices, dtype=float)
    a = float(oct_spec.lattice_edge_a)
    for i in range(len(verts)):
        for j in range(i + 1, len(verts)):
            if abs(np.linalg.norm(verts[i] - verts[j]) - a) < 1e-5:
                u, v = proj_fn(np.array([verts[i], verts[j]]))
                ax.plot(u, v, color=color, lw=lw, ls=ls, alpha=alpha, zorder=2)


def _dim_h(ax, x0, x1, y, label, color="k", fs=7.3):
    """Cota horizontal con flechas doble-punta y etiqueta centrada debajo."""
    ax.annotate("", xy=(x0, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="<->", color=color, lw=1.0))
    ax.text((x0 + x1) / 2, y - 4, label, ha="center", va="top", fontsize=fs, color=color)


def _dim_v(ax, y0, y1, x, label, color="k", fs=7.3, rot=90):
    """Cota vertical con flechas doble-punta y etiqueta rotada."""
    ax.annotate("", xy=(x, y0), xytext=(x, y1),
                arrowprops=dict(arrowstyle="<->", color=color, lw=1.0))
    ax.text(x + 3, (y0 + y1) / 2, label, rotation=rot, va="center", ha="left",
            fontsize=fs, color=color)


def draw_orthographic_blueprints(coils, octahedron=None, title="",
                                 out_pdf=None, out_png=None,
                                 xlim=125, ylim=125, figsize=(12, 10.5),
                                 dims_xy=None, dims_xz=None,
                                 legend_handles=None, suptitle_fs=11.5):
    """Genera planta XY (fila 0) y alzado XZ (fila 1) acotadas de una lista
    de bobinas SSOT. Devuelve la figura matplotlib.

    Parámetros
    ----------
    coils : list
        Objetos con `.winding_pts` (Nx3 en metros) y `.subred` ('A'/'B').
        Acepta pirámides (`geometry_core`) y bobinas circulares
        (`circular_coils`) indistintamente.
    octahedron : objeto con `.vertices` y `.lattice_edge_a`, opcional.
    dims_xy / dims_xz : dict de cotas a dibujar (ver helper `_dim_*`).
    """
    plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.2})
    fig, axes = plt.subplots(2, 1, figsize=figsize)

    views = [
        (axes[0], "Planta XY (eje +Z hacia el lector)", "X [mm]", "Y [mm]", _proj_xy),
        (axes[1], "Alzado XZ (espiras horizontales en XY)", "X [mm]", "Z [mm]", _proj_xz),
    ]
    for ax, vtitle, xl, yl, pfn in views:
        if octahedron is not None:
            _draw_octahedron_edges(ax, octahedron, pfn, color="#333333", lw=1.1, ls="--", alpha=0.65)
        for c in coils:
            col = COL_UP if getattr(c, "subred", "A") == "A" else COL_DN
            u, v = pfn(c.winding_pts)
            ax.plot(u, v, color=col, lw=0.75, alpha=0.88, zorder=3)
        ax.set_aspect("equal")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(vtitle, fontweight="bold")
        ax.set_xlim(-xlim, xlim)
        ax.set_ylim(-ylim, ylim)

    if dims_xy:
        dims_xy(axes[0])
    if dims_xz:
        dims_xz(axes[1])

    if legend_handles:
        axes[1].legend(handles=legend_handles, loc="lower left", fontsize=7.5, framealpha=0.92)

    if title:
        fig.suptitle(title, fontsize=suptitle_fs, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])

    if out_pdf:
        fig.savefig(out_pdf, bbox_inches="tight")
    if out_png:
        fig.savefig(out_png, dpi=180, bbox_inches="tight", metadata={"Software": None})
        _purge_png_metadata(Path(out_png))
    plt.close(fig)
    return fig


def default_legend():
    return [
        Line2D([0], [0], color=COL_UP, lw=2.0, label="Subred A: UP (+Z, CCW)"),
        Line2D([0], [0], color=COL_DN, lw=2.0, label="Subred B: DOWN (-Z, CW)"),
        Line2D([0], [0], color="#333333", lw=1.2, ls="--", label="Vacío octaédrico central"),
    ]
