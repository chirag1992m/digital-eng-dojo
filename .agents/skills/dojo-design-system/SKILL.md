---
name: dojo-design-system
description: >-
  Enforce Digital Eng Dojo's design system (DESIGN.md and web/tokens.css) on
  every frontend UI creation or modification in this repository. Use whenever
  editing web/*.css, web/*.html, web/*.js, or reviewing UI alignment, spacing,
  typography, dark mode, or responsive breakpoints.
---

# Digital Eng Dojo Frontend Design System

## 1. Load Before Editing
Read [DESIGN.md](../../../DESIGN.md) and [web/tokens.css](../../../web/tokens.css) before creating or modifying any UI file.

## 2. Enforce Token-Only UI
- Use `--ds-*` tokens from `web/tokens.css` exclusively for spacing, sizing, containers, radii, border widths, typography, aspect ratios, elevations, and z-index.
- Do not hard-code length literals in CSS or inline `style="..."` attributes (inline styles are allowed only for runtime data values such as progress percentages or chart series colors).
- Follow every rule in `DESIGN.md` (breakpoints, typography hierarchy, paired elevations, whitespace, and accessibility).

## 3. Static Validation
Run after every UI change and fix all violations before continuing:

```bash
python3 tools/check_design_tokens.py <changed-files...>
python3 tools/check_design_tokens.py --tokens-only
```

If animated lessons under `routes/*/lessons/*.js` changed, also run `node tools/check_lessons.mjs`.

## 4. Visual Verification (With Static Fallback)

### If browser + vision tools are available
1. Capture the affected route(s) across mobile (`xxs`), tablet (`s`), and desktop (`m`, `l`) breakpoints using [capture_ui.py](./scripts/capture_ui.py) (add `--dark` when changing theme/elevation/contrast):
   ```bash
   python3 .agents/skills/dojo-design-system/scripts/capture_ui.py --routes "<route>" --out /tmp/dojo-ui-audit
   ```
2. Inspect every screenshot with vision (`read_file`) against `DESIGN.md`: alignment/key lines, whitespace and density balance, typographic hierarchy, light/dark elevation contrast, and mobile breakpoint behavior (no overflow or clipping).
3. Auto-fix any violations, re-run `tools/check_design_tokens.py`, and re-capture until clean.

### If render or vision tools are unavailable
If `capture_ui.py` exits with code `2` or image inspection is unavailable:
1. Run `python3 tools/check_design_tokens.py` across modified files.
2. Audit modified CSS/DOM statically against `DESIGN.md` (breakpoints `<1024px` and `<480px`, `min-width: 0` overflow guards, heading levels, and paired elevation tokens).
3. Report remaining visual risks (mobile overflow, dark-mode contrast, alignment) explicitly.
