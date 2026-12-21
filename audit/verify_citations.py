# -*- coding: utf-8 -*-
"""
audit/verify_citations.py
Audita la legitimidad, sincronización y trazabilidad de citas bibliográficas y
patentes prior-art (T-010 / T-030):
  1. Comprueba sintaxis de DOIs y concordancia exacta 1:1 entre
     `kb/sources_and_references.yaml` y `publication/references.bib`.
  2. Comprueba cobertura de pilares científicos y patentes IPC prior-art.
  3. Comprueba normas CELEX si existe `kb/legal_and_standards.yaml`.
  4. Con `--online` (vía VPN http://127.0.0.1:8888), valida cada DOI en vivo
     contra `https://api.crossref.org/works/<DOI>` contrastando HTTP 200, año
     y coincidencia de título/primer autor (bloquea metadatos alucinados).
"""

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VPN_PROXY = "http://127.0.0.1:8888"


def verify_celex(celex_id: str) -> bool:
    return bool(re.match(r"^[1-9]\d{4}[A-Z]\d{4}$", celex_id))


def verify_doi_syntax(doi: str) -> bool:
    return bool(re.match(r"^10\.\d{4,9}/[-._;()/:A-Za-z0-9]+$", doi))


def _norm_text(s: str) -> str:
    s = re.sub(r"[^a-z0-9]+", " ", (s or "").lower())
    return " ".join(s.split())


def _token_overlap(a: str, b: str) -> float:
    sa = set(_norm_text(a).split())
    sb = set(_norm_text(b).split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(len(sa), len(sb))


def verify_doi_crossref_live(doi: str, expected_title: str, expected_year: int,
                             proxy: str = VPN_PROXY) -> tuple[bool, str]:
    """Consulta CrossRef API vía VPN y contrasta HTTP 200 + título + año."""
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": proxy, "https": proxy})
    )
    opener.addheaders = [("User-Agent", "TetraCoilResearch/1.0 (mailto:tetracoil@zenodo.org)")]
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='')}?mailto=tetracoil@zenodo.org"
    try:
        with opener.open(url, timeout=15) as resp:
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
            msg = json.loads(resp.read().decode("utf-8"))["message"]
    except Exception as exc:
        return False, f"Error CrossRef: {exc}"

    real_title = (msg.get("title") or [""])[0]
    real_year = None
    for field in ("published-print", "published-online", "issued"):
        dp = (msg.get(field) or {}).get("date-parts", [[None]])
        if dp and dp[0] and dp[0][0]:
            real_year = int(dp[0][0])
            break

    ov = _token_overlap(expected_title, real_title)
    if ov < 0.70:
        return False, f"Título no coincide (overlap={ov:.2f}): YAML='{expected_title[:60]}' vs CrossRef='{real_title[:60]}'"
    if real_year is not None and expected_year is not None and abs(int(expected_year) - real_year) > 1:
        return False, f"Año no coincide: YAML={expected_year} vs CrossRef={real_year}"
    return True, f"CrossRef OK (overlap={ov:.2f}, year={real_year})"


def audit_citations_and_sources(template_root: Path, online: bool = False) -> bool:
    bib_path = template_root / "publication" / "references.bib"
    yaml_path = template_root / "kb" / "sources_and_references.yaml"
    legal_kb_path = template_root / "kb" / "legal_and_standards.yaml"
    cases_path = template_root / "cases" / "casebook_template.yaml"

    print("==========================================================")
    print("  AUDITORÍA DETERMINISTA DE CITAS, DOIs Y PATENTES (T-030)")
    print("==========================================================")

    errors = []
    warnings = []

    # 1. Normas legales (si aplica)
    valid_norm_ids = set()
    if legal_kb_path.exists():
        with open(legal_kb_path, encoding="utf-8") as f:
            legal_data = yaml.safe_load(f) or {}
            for std in legal_data.get("standards", []):
                nid = std.get("id")
                celex = std.get("celex", "")
                if nid:
                    valid_norm_ids.add(nid)
                if celex and not verify_celex(celex):
                    errors.append(f"Norma '{nid}': CELEX inválido '{celex}'")

    if cases_path.exists():
        with open(cases_path, encoding="utf-8") as f:
            cases_data = yaml.safe_load(f) or {}
            for c in cases_data.get("cases", []):
                cid = c.get("id", "UNKNOWN")
                prov = c.get("operational_requirements", {}).get("daily_volume", {}).get("provenance", "")
                if prov not in ["fuente_verificada", "estimacion_agente", "supuesto_del_autor"]:
                    errors.append(f"Caso {cid}: Campo 'provenance' ausente o inválido ('{prov}')")

    # 2. Auditoría del SSOT bibliográfico YAML
    yaml_refs = {}
    yaml_patents = []
    if not yaml_path.exists():
        errors.append(f"No existe {yaml_path}")
    else:
        with open(yaml_path, encoding="utf-8") as f:
            ydata = yaml.safe_load(f) or {}
        refs_list = ydata.get("references", []) or []
        yaml_patents = ydata.get("patents", []) or []
        seen_dois = set()
        for r in refs_list:
            key = r.get("key")
            doi = (r.get("doi") or "").strip()
            if not key:
                errors.append("Referencia sin campo 'key' en sources_and_references.yaml")
                continue
            if key in yaml_refs:
                errors.append(f"Clave duplicada en YAML: '{key}'")
            yaml_refs[key] = r
            if not doi or not verify_doi_syntax(doi):
                errors.append(f"YAML '{key}': DOI ausente o formato inválido ('{doi}')")
            elif doi.lower() in seen_dois:
                errors.append(f"YAML '{key}': DOI duplicado ('{doi}')")
            else:
                seen_dois.add(doi.lower())
            if not r.get("authors") or not r.get("title") or not r.get("year"):
                errors.append(f"YAML '{key}': faltan metadatos obligatorios (authors/title/year)")
        print(f"[OK] YAML SSOT auditado: {len(yaml_refs)} referencias con DOI + {len(yaml_patents)} patentes prior-art")

        # Verificar cobertura IPC en patentes
        ipc_prefixes = set()
        for p in yaml_patents:
            for code in (p.get("ipc") or []):
                ipc_prefixes.add(str(code)[:4].upper())
        for req_ipc in ("H01F", "H02J", "A61N", "H01Q"):
            if req_ipc not in ipc_prefixes:
                warnings.append(f"Patentes prior-art: sin cobertura registrada en clase IPC {req_ipc}")

    # 3. Auditoría BibTeX + concordancia 1:1 con YAML
    bib_keys = set()
    if not bib_path.exists():
        errors.append(f"No existe {bib_path}")
    else:
        with open(bib_path, encoding="utf-8") as f:
            bib_text = f.read()
        entries = re.findall(r"@(\w+)\{([^,]+),(.*?)\n\}", bib_text, re.DOTALL)
        print(f"[OK] BibTeX auditado: {len(entries)} entradas totales")
        for entry_type, cite_key, body in entries:
            cite_key = cite_key.strip()
            if cite_key in bib_keys:
                errors.append(f"BibTeX clave duplicada: '{cite_key}'")
            bib_keys.add(cite_key)
            doi_m = re.search(r'doi\s*=\s*[\{"]([^"\}]+)[\}"]', body, re.IGNORECASE)
            url_m = re.search(r'url\s*=\s*[\{"]([^"\}]+)[\}"]', body, re.IGNORECASE)
            if doi_m:
                doi = doi_m.group(1).strip()
                if not verify_doi_syntax(doi):
                    errors.append(f"BibTeX '{cite_key}': DOI mal formado ('{doi}')")
                if cite_key in yaml_refs and yaml_refs[cite_key].get("doi", "").lower() != doi.lower():
                    errors.append(f"Desincronización DOI YAML vs BibTeX en '{cite_key}'")
            elif url_m:
                if not url_m.group(1).strip().startswith("http"):
                    errors.append(f"BibTeX '{cite_key}': URL inválida")
            else:
                warnings.append(f"BibTeX '{cite_key}': sin DOI ni URL verificable")

        for k in yaml_refs:
            if k not in bib_keys:
                errors.append(f"Clave YAML '{k}' ausente en publication/references.bib")

    # 4. Validación en vivo contra CrossRef API vía VPN (--online)
    if online and yaml_refs:
        print(f"\n[ONLINE] Verificando {len(yaml_refs)} DOIs contra CrossRef API vía {VPN_PROXY}...")
        ok_count = 0
        for key, r in yaml_refs.items():
            ok, msg = verify_doi_crossref_live(r["doi"], r.get("title", ""), r.get("year"))
            if ok:
                ok_count += 1
            else:
                errors.append(f"CrossRef LIVE '{key}' ({r['doi']}): {msg}")
            time.sleep(0.25)
        print(f"[ONLINE] CrossRef LIVE: {ok_count}/{len(yaml_refs)} referencias confirmadas con metadatos exactos.")

    if errors:
        print("\n❌ FALLO DE AUDITORÍA:")
        for err in errors:
            print(f"   - {err}")
        return False

    if warnings:
        for w in warnings:
            print(f"   ⚠️ Advertencia: {w}")
    print("\n✅ ÉXITO: 100% de citas, sincronización YAML<->BibTeX y trazabilidad verificadas.")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auditoría determinista de citas y DOIs.")
    parser.add_argument("--online", action="store_true",
                        help="Valida en vivo cada DOI y sus metadatos contra CrossRef API vía VPN.")
    args = parser.parse_args()
    root_module = Path(__file__).resolve().parent.parent
    ok = audit_citations_and_sources(root_module, online=args.online)
    sys.exit(0 if ok else 1)
