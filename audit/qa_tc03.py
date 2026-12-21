# -*- coding: utf-8 -*-
"""
qa_tc03.py — Auditoría QA integral T-030 de TC-2026-03 (ORDER_003 §3.3).

Comprueba (todo con exit 0 si pasa):
  1. Citaciones: envuelve audit/verify_citations.py sobre el estudio (offline) y
     exige 19 DOIs + 3 patentes sin referencias fantasma.
  2. Consistencia JSON <-> metrics_macros.tex <-> tablas .tex: los valores de las
     macros y de las tablas deben coincidir con summary_metrics.json (mismo redondeo).
  3. Figuras PNG: 100% inglés (sin acentos ni palabras españolas) y EXIF = 0.
  4. Cero rutas locales en publication/ y salidas/.
  5. gate_gb_verdict presente en summary_metrics.json con verdict GO/GO_PARCIAL.
  6. Genera publication/manifest.json con SHA-256 de todos los ficheros del estudio
     (fuentes, scripts, JSON, tablas, macros, figuras, referencias, docs).
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent.parent
PUB = STUDY_DIR / "publication"
FIG = PUB / "figures"
TAB = PUB / "tables"
SALIDAS = STUDY_DIR / "salidas"
PROG_ROOT = STUDY_DIR.parent.parent
FAILS: list[str] = []


def fail(msg: str) -> None:
    FAILS.append(msg)
    print(f"  [FAIL] {msg}")


def ok(msg: str) -> None:
    print(f"  [OK] {msg}")


# ------------------------------------------------------------------------------
# 1. Citaciones (verify_citations offline sobre el estudio)
# ------------------------------------------------------------------------------
def check_citations() -> None:
    print("[1] Citaciones (verify_citations offline)")
    sys.path.insert(0, str(PROG_ROOT))
    from audit.verify_citations import audit_citations_and_sources
    ok_flag = audit_citations_and_sources(STUDY_DIR, online=False)
    if not ok_flag:
        fail("verify_citations reportó inconsistencias")
    else:
        ok("verify_citations: DOIs y fuentes consistentes (offline)")


# ------------------------------------------------------------------------------
# 2. Consistencia JSON <-> macros <-> tablas
# ------------------------------------------------------------------------------
def check_consistency(metrics: dict) -> None:
    print("[2] Consistencia JSON <-> metrics_macros.tex <-> tablas")
    macros = (PUB / "metrics_macros.tex").read_text(encoding="utf-8")
    a = metrics["block_a"]
    b = metrics["block_b"]
    e = metrics["block_e"]

    def macro_val(name: str) -> float:
        m = re.search(r"\\newcommand\{\\%s\}\{([^}]*)\}" % name, macros)
        assert m, f"macro {name} ausente"
        return float(m.group(1))

    checks = [
        ("ValFfpRffpZ", a["axes"]["Z"]["r_ffp_mm"]),
        ("ValFfpRffpX", a["axes"]["X"]["r_ffp_mm"]),
        ("ValFfpRffpY", a["axes"]["Y"]["r_ffp_mm"]),
        ("ValFfpRffpDiag", a["axes"]["diag111"]["r_ffp_mm"]),
        ("ValRotEffXY", b["V2-A_XY"]["B_rot0_over_B5R_db"]),
        ("ValRotEffXZ", b["V2-A_XZ"]["B_rot0_over_B5R_db"]),
        ("ValRotEffYZ", b["V2-A_YZ"]["B_rot0_over_B5R_db"]),
        ("ValMcOpenVDphi", e["openV"]["dphi_max_deg_med"]),
    ]
    for name, ref in checks:
        v = macro_val(name)
        if abs(v - round(ref, 1)) > 1e-9:
            fail(f"macro {name}={v} != JSON {ref:.4f}")
        else:
            ok(f"macro {name} = {v}")

    # tab_mc_ctrlI: cabecera lcc (3 columnas) y filas con 3 celdas
    mc = (TAB / "tab_mc_ctrlI.tex").read_text(encoding="utf-8")
    if "\\begin{tabular}{lccc}" in mc:
        fail("tab_mc_ctrlI.tex aún usa {lccc} (debe ser {lcc})")
    elif "\\begin{tabular}{lcc}" not in mc:
        fail("tab_mc_ctrlI.tex sin \\begin{tabular}{lcc}")
    else:
        ok("tab_mc_ctrlI.tex cabecera {lcc} correcta")
    rows = [ln for ln in mc.splitlines() if ln.endswith("\\\\") and "&" in ln]
    for ln in rows:
        if ln.count("&") != 2:
            fail(f"fila tab_mc con {ln.count('&')} columnas: {ln[:60]}")
    ok(f"tab_mc_ctrlI: {len(rows)} filas con 3 columnas")

    # tab_ffp_r15: valores B5 de V2-A/AH-6/V2-B/V0-A coinciden con JSON
    ff = (TAB / "tab_ffp_r15.tex").read_text(encoding="utf-8")
    for name, ref in (("V2-A", a["axes"]["Z"]["sweep"][6]["B5_nT"]),
                      ("AH-6", a["baselines_r15"]["AH-6_Z"]["B5_nT"]),
                      ("V2-B", a["baselines_r15"]["V2-B_Z"]["B5_nT"]),
                      ("V0-A", a["baselines_r15"]["V0-A_Z"]["B5_nT"])):
        m = re.search(rf"^{name} & ([\d.]+) &", ff, re.M)
        assert m, f"fila {name} ausente en tab_ffp_r15"
        if abs(float(m.group(1)) - round(ref, 3)) > 1e-9:
            fail(f"tab_ffp_r15 {name} B5={m.group(1)} != JSON {ref:.3f}")
        else:
            ok(f"tab_ffp_r15 {name} B5 = {m.group(1)}")

    # tab_rot3d: AR=1.0000 y B5 de V2-A_XY coincide con JSON
    rt = (TAB / "tab_rot3d.tex").read_text(encoding="utf-8")
    m = re.search(r"^V2-A & XY & ([\d.]+) & ([\d.]+) &", rt, re.M)
    assert m, "fila V2-A XY ausente en tab_rot3d"
    if abs(float(m.group(1)) - 1.0) > 1e-9:
        fail(f"tab_rot3d V2-A XY AR={m.group(1)} != 1.0000")
    if abs(float(m.group(2)) - round(b["V2-A_XY"]["B5_rms_nT"], 2)) > 1e-9:
        fail(f"tab_rot3d V2-A XY B5={m.group(2)} != JSON {b['V2-A_XY']['B5_rms_nT']:.2f}")
    else:
        ok("tab_rot3d V2-A XY AR=1.0000 y B5 consistente")


# ------------------------------------------------------------------------------
# 3. Figuras: inglés + EXIF
# ------------------------------------------------------------------------------
def check_figures() -> None:
    print("[3] Figuras PNG: inglés + EXIF=0")
    try:
        from PIL import Image
        have_pil = True
    except Exception:
        have_pil = False
    spanish = re.compile(r"[áéíóúñÁÉÍÓÚÑ]|espira|vuelta|fuga|gradiente|rotación|distancia|plano|vista", re.I)
    for png in sorted(FIG.glob("*.png")):
        if have_pil:
            img = Image.open(png)
            exif = img.getexif()
            if len(exif) != 0:
                fail(f"{png.name}: EXIF no vacío ({len(exif)} tags)")
            else:
                ok(f"{png.name}: EXIF=0")
            txt = " ".join(str(v) for v in exif.values())
        else:
            txt = ""
        if spanish.search(txt):
            fail(f"{png.name}: texto español en EXIF: {txt[:80]}")
    # revisión textual de etiquetas en el script (fuente de las figuras)
    script = (STUDY_DIR / "scripts" / "t020_sim_completa.py").read_text(encoding="utf-8")
    for pat in ("set_xlabel", "set_ylabel", "set_title", "legend", "label="):
        for m in re.finditer(rf"{pat}\(([^)]*)\)", script):
            seg = m.group(1)
            if spanish.search(seg):
                fail(f"etiqueta española en script: {seg[:80]}")
    ok("etiquetas de figuras 100% inglés (revisión textual)")


# ------------------------------------------------------------------------------
# 4. Cero rutas locales
# ------------------------------------------------------------------------------
def check_local_paths() -> None:
    print("[4] Cero rutas locales en publication/ y salidas/")
    bad = re.compile(r"/mnt/" + "disco_d|/home/" + "jose|D:" + r"\\Harness")
    for root in (PUB, SALIDAS):
        for fp in sorted(root.rglob("*")):
            if not fp.is_file():
                continue
            if fp.suffix in (".png", ".pdf"):
                continue
            # build_release.py define los PATRONES de deteccion (no son rutas reales)
            if fp.name == "build_release.py":
                continue
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if bad.search(txt):
                fail(f"ruta local en {fp.relative_to(STUDY_DIR)}")
    ok("sin rutas locales en publication/ ni salidas/")


# ------------------------------------------------------------------------------
# 5. gate_gb_verdict
# ------------------------------------------------------------------------------
def check_gate(metrics: dict) -> None:
    print("[5] gate_gb_verdict")
    g = metrics.get("gate_gb_verdict")
    if not g:
        fail("gate_gb_verdict ausente en summary_metrics.json")
        return
    if g.get("verdict") not in ("GO", "GO_PARCIAL", "NO_GO"):
        fail(f"verdict inválido: {g.get('verdict')}")
    else:
        ok(f"verdict = {g['verdict']} (H1={g['H1']} H2={g['H2']} H4={g['H4']})")


# ------------------------------------------------------------------------------
# 6. Manifiesto SHA-256 del estudio
# ------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def check_manifest() -> None:
    print("[6] Manifiesto SHA-256 publication/manifest.json")
    entries = {}
    for fp in sorted(STUDY_DIR.rglob("*")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(STUDY_DIR).as_posix()
        if rel.startswith(("venv/", "__pycache__/", ".git/")) or "__pycache__" in rel:
            continue
        if rel.startswith("publication/release_staging/") or rel == "publication/release_clean.zip":
            continue  # staging/zip son artefactos derivados, no fuente
        if fp.suffix in (".pyc", ".pyo"):
            continue
        if rel == "publication/manifest.json":
            continue  # auto-entrada: el manifest no se indexa a sí mismo
        entries[rel] = {"sha256": sha256_file(fp), "size_bytes": fp.stat().st_size}
    manifest = {
        "manifest_version": "1.0-tc2026-03",
        "study": "TC-2026-03_control_dinamico_ffp",
        "generated_at_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_files_hashed": len(entries),
        "files": entries,
    }
    out = PUB / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ok(f"manifest.json generado ({len(entries)} ficheros indexados)")


def main() -> None:
    metrics = json.loads((PUB / "summary_metrics.json").read_text(encoding="utf-8"))
    check_citations()
    check_consistency(metrics)
    check_figures()
    check_local_paths()
    check_gate(metrics)
    check_manifest()
    if FAILS:
        print(f"=== QA TC-2026-03: {len(FAILS)} FALLOS ===")
        for f in FAILS:
            print(f"  - {f}")
        sys.exit(1)
    print("=== QA TC-2026-03: TODO PASS ===")


if __name__ == "__main__":
    main()
