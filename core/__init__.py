"""Tetra-Coil-Research core geometry package (Single Source of Truth)."""
from .geometry_core import (
    PyramidCoilSpec,
    OctahedronCoilSpec,
    AssemblySpec,
    build_nivel1_stella8,
    build_nivel2_matriz64,
    verify_assembly_geometry,
)

__all__ = [
    "PyramidCoilSpec",
    "OctahedronCoilSpec",
    "AssemblySpec",
    "build_nivel1_stella8",
    "build_nivel2_matriz64",
    "verify_assembly_geometry",
]
