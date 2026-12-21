# TC-2026-03 — Dynamic 3D Amplitude and Phase Control for Far-Field Self-Shielded Field-Free Points and Rotating Fields in a Stella Octangula Coil Array

Fork B of the parent study TC-2026-02 (eight-coil Stella Octangula array, Config. A coaxial ±Z, quadrupole-centered). This study extends the static dark-mode result to **dynamic 3D control**: steerable field-free points (FFPs), exact circularly polarized rotating fields, and Pareto frontiers under independent amplitude/phase control at equal dissipated power.

## Key Results

| Metric | V2-A (this work) | Best baseline | Advantage |
|--------|------------------|---------------|-----------|
| FFP displacement r₀ = 15 mm, B₅R | 2.378 nT | 10.675 nT (V2-B) | +13.04 dB |
| Rotating field AR (XY plane) | 1.000000 | — | exact circular |
| Far-field decay exponent | r⁻⁵·⁰⁰ | r⁻³·⁰⁰ (dipole) | octupolar |
| Useful/leakage ratio (XY) | 77.9 dB | 58.1 dB (XYZ) | +19.8 dB |
| Power penalty vs V2-B | −6.29 dB | — | < 12 dB budget |
| Monte Carlo Ctrl-I att₅ p05 | +34.2 dB | — | robust |

## Package Contents

- `paper_tc202603.tex` / `paper_tc202603.pdf` — IMRaD manuscript (English, 10 pp.).
- `metrics_macros.tex` — SSOT macros (zero hardcoded numbers in the manuscript).
- `summary_metrics.json` — deterministic metrics + Monte Carlo (numeric SSOT).
- `references.bib` — 19 BibTeX entries (18 cited, all DOI-verified).
- `figures/` — 6 figures (PNG, EXIF-free, 100% English labels).
- `tables/` — 5 auto-generated LaTeX tables from JSON.
- `manifest.json` — SHA-256 reproducibility manifest.

## Reproducibility

```bash
simulacion/venv/bin/python3 scripts/t020_sim_completa.py            # full simulation (~17 min)
simulacion/venv/bin/python3 scripts/t020_sim_completa.py --plot-only  # figures + macros from JSON
simulacion/venv/bin/python3 audit/recalculo_independiente_tc03.py    # independent numpy-only verification (45/45)
simulacion/venv/bin/python3 audit/qa_tc03.py                         # integral QA + manifest
```

Manuscript compilation (Tectonic 0.17.0, image `investigador-autonomo:latest` + VPN):

```bash
docker run --rm --network container:vpn_proton -v "$PWD:/w" -w /w \
  investigador-autonomo:latest tectonic --keep-logs paper_tc202603.tex
```

## Citation and DOI

- **Repository:** [`jlcostumero/Tetra-Coil-Dynamic-FFP`](https://github.com/jlcostumero/Tetra-Coil-Dynamic-FFP) — Release `v1.0.0` (pending).
- **Zenodo Concept DOI:** pending (will be minted on first GitHub Release).
- **Parent study TC-2026-02:** DOI [`10.5281/zenodo.25338225`](https://doi.org/10.5281/zenodo.25338225).
- **Grandparent study TC-2026-01:** DOI [`10.5281/zenodo.25249330`](https://doi.org/10.5281/zenodo.25249330).

## License

CC-BY-4.0 (see `LICENSE`). Author: José Luis Costumero Burgos — Independent researcher,
ORCID 0009-0009-6913-6954.
