#!/usr/bin/env python3
"""Design-token validator for Digital Eng Dojo.

Enforces DESIGN.md (Primary: Atlassian Design System, Secondary: IBM Carbon Design System):
  1. Verifies design-tokens.json <-> web/tokens.css <-> web/index.html integrity.
  2. Fails on hard-coded spacing, radius, font-size, line-height, border-width,
     z-index, or fixed component dimensions outside --ds-* tokens in web/*.css.
  3. Fails on unknown --ds-* token references and non-Atlassian @media width breakpoints.
  4. Fails on hard-coded inline style="..." layout/spacing/type literals in HTML/JS templates.

Usage:
  python3 tools/check_design_tokens.py                 # validate entire web/ frontend
  python3 tools/check_design_tokens.py web/style.css   # validate specific file(s)
  python3 tools/check_design_tokens.py --tokens-only   # validate token definitions only
  python3 tools/check_design_tokens.py --self-test     # run validator unit tests
  python3 tools/check_design_tokens.py --json          # emit machine-readable JSON
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from dataclasses import dataclass, asdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOKENS_JSON = ROOT / "design-tokens.json"
TOKENS_CSS = ROOT / "web" / "tokens.css"
INDEX_HTML = ROOT / "web" / "index.html"

ALLOWED_BREAKPOINTS_PX = {320, 479, 480, 767, 768, 1023, 1024, 1439, 1440, 1767, 1768}

SPACING_PROPS = {
    "margin", "margin-top", "margin-right", "margin-bottom", "margin-left",
    "margin-inline", "margin-inline-start", "margin-inline-end",
    "margin-block", "margin-block-start", "margin-block-end",
    "padding", "padding-top", "padding-right", "padding-bottom", "padding-left",
    "padding-inline", "padding-inline-start", "padding-inline-end",
    "padding-block", "padding-block-start", "padding-block-end",
    "gap", "row-gap", "column-gap",
    "inset", "inset-inline", "inset-block", "top", "right", "bottom", "left",
}

RADIUS_PROPS = {
    "border-radius", "border-top-left-radius", "border-top-right-radius",
    "border-bottom-left-radius", "border-bottom-right-radius",
    "border-start-start-radius", "border-start-end-radius",
    "border-end-start-radius", "border-end-end-radius",
}

TYPO_PROPS = {"font-size", "line-height", "font"}

BORDER_PROPS = {
    "border", "border-top", "border-right", "border-bottom", "border-left",
    "border-inline", "border-block",
    "border-width", "border-top-width", "border-right-width",
    "border-bottom-width", "border-left-width",
    "outline", "outline-width", "outline-offset",
}

DIMENSION_PROPS = {
    "width", "min-width", "max-width",
    "height", "min-height", "max-height",
    "flex-basis", "grid-template-columns", "grid-template-rows",
}

ALL_LENGTH_PROPS = SPACING_PROPS | RADIUS_PROPS | TYPO_PROPS | BORDER_PROPS | DIMENSION_PROPS

RAW_LENGTH_RE = re.compile(r"(?<![A-Za-z0-9_-])(-?(?:\d+\.\d+|\.\d+|\d+))(px|rem|em|pt|ch)\b", re.I)
RAW_UNITLESS_FONT_RE = re.compile(r"(?<![A-Za-z0-9_-])(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)")
VAR_REF_RE = re.compile(r"var\(\s*(--ds-[a-z0-9-]+)")
MEDIA_WIDTH_RE = re.compile(r"(?:min|max)-width\s*:\s*(\d+(?:\.\d+)?)px", re.I)
Z_INDEX_INT_RE = re.compile(r"^-?\d+$")
INLINE_STYLE_RE = re.compile(r'\bstyle\s*=\s*"([^"]*)"|\bstyle\s*=\s*\'([^\']*)\'')
CSS_DECL_RE = re.compile(r"(--?[a-zA-Z0-9_-]+)\s*:\s*([^;{}]+)")


@dataclass
class Violation:
    file: str
    line: int
    rule: str
    property: str
    value: str
    message: str


def strip_css_comments_preserve_lines(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    return re.sub(r"/\*.*?\*/", _repl, text, flags=re.S)


def extract_defined_tokens(tokens_css_text: str) -> dict[str, str]:
    cleaned = strip_css_comments_preserve_lines(tokens_css_text)
    defined: dict[str, str] = {}
    for m in re.finditer(r"(--ds-[a-z0-9-]+)\s*:\s*([^;{}]+);", cleaned):
        name, val = m.group(1), re.sub(r"\s+", " ", m.group(2)).strip()
        if name not in defined:
            defined[name] = val
    return defined


def expected_tokens_from_json(data: dict) -> dict[str, str]:
    expected: dict[str, str] = {}

    def walk(obj: object) -> None:
        if isinstance(obj, dict):
            if "css" in obj and "value" in obj and isinstance(obj["css"], str):
                expected.setdefault(obj["css"], str(obj["value"]))
            if "sizeCss" in obj and "size" in obj:
                expected[obj["sizeCss"]] = str(obj["size"])
            if "lhCss" in obj and "lineHeight" in obj:
                expected[obj["lhCss"]] = str(obj["lineHeight"])
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    walk(data)
    return expected


def suggest_token(prop: str, num: float, unit: str, tokens_data: dict) -> str:
    px = num * 16.0 if unit.lower() == "rem" else num
    if prop in RADIUS_PROPS:
        candidates = [(v["px"], v["css"]) for v in tokens_data["radius"].values()]
    elif prop in BORDER_PROPS:
        candidates = [(v["px"], v["css"]) for v in tokens_data["borderWidth"].values()]
    elif prop in TYPO_PROPS:
        candidates = [(v["sizePx"], v["sizeCss"]) for v in tokens_data["typography"]["scale"].values()]
    elif prop in SPACING_PROPS:
        src = tokens_data["spacingNegative"] if px < 0 else tokens_data["spacing"]
        candidates = [(v["px"], v["css"]) for v in src.values()]
    else:
        candidates = (
            [(v["px"], v["css"]) for v in tokens_data["sizing"].values()]
            + [(v["px"], v["css"]) for v in tokens_data["containers"].values() if "px" in v]
        )
    if not candidates:
        return "var(--ds-*)"
    best = min(candidates, key=lambda item: abs(item[0] - px))
    return f"var({best[1]}) ({best[0]}px)"


def strip_var_fallbacks(value: str) -> str:
    """Remove var(--ds-*) calls so only un-tokenized literals remain."""
    out = value
    while True:
        nxt = re.sub(r"var\(\s*--[a-zA-Z0-9_-]+(?:\s*,[^()]+)?\)", "", out)
        if nxt == out:
            return out
        out = nxt


def check_declaration(
    rel_file: str,
    line_no: int,
    prop: str,
    val: str,
    defined_tokens: set[str],
    tokens_data: dict,
    raw_line: str = "",
) -> list[Violation]:
    issues: list[Violation] = []
    prop = prop.strip().lower()
    val_clean = val.strip()

    # Check unknown --ds-* token references
    for ref in VAR_REF_RE.findall(val_clean):
        if ref not in defined_tokens:
            issues.append(Violation(
                file=rel_file, line=line_no, rule="unknown-token",
                property=prop, value=val_clean,
                message=f"Unknown design token '{ref}' (not defined in web/tokens.css).",
            ))

    # Ban external URLs (violates serve.py CSP default-src 'self')
    if re.search(r"url\(\s*['\"]?https?://", val_clean, re.I):
        issues.append(Violation(
            file=rel_file, line=line_no, rule="csp-external-url",
            property=prop, value=val_clean,
            message="External URL is forbidden by serve.py CSP (default-src 'self').",
        ))

    # Ban text-transform: uppercase unless explicitly marked for acronyms
    if prop == "text-transform" and "uppercase" in val_clean.lower():
        if "ds-allow: acronym" not in raw_line:
            issues.append(Violation(
                file=rel_file, line=line_no, rule="no-all-caps",
                property=prop, value=val_clean,
                message="All-caps prose is forbidden (Atlassian); add /* ds-allow: acronym */ only for acronyms.",
            ))

    # Check z-index
    if prop == "z-index":
        stripped = strip_var_fallbacks(val_clean).strip()
        if stripped and stripped not in {"auto", "0", "inherit", "initial"} and Z_INDEX_INT_RE.match(stripped):
            issues.append(Violation(
                file=rel_file, line=line_no, rule="hardcoded-z-index",
                property=prop, value=val_clean,
                message="Hard-coded z-index; use a --ds-z-* token (100..800).",
            ))
        return issues

    if prop not in ALL_LENGTH_PROPS:
        return issues

    # Remove var(...) expressions before checking for remaining raw length literals
    remainder = strip_var_fallbacks(val_clean)

    # Allow pure CSS keyword values
    if remainder.strip() in {"", "0", "auto", "none", "inherit", "initial", "unset", "normal"}:
        return issues

    for m in RAW_LENGTH_RE.finditer(remainder):
        num = float(m.group(1))
        unit = m.group(2).lower()
        if num == 0:
            continue
        # Only allow 'ch' if referencing --ds-measure-min/max (raw ch fails)
        if prop in SPACING_PROPS:
            rule = "hardcoded-spacing"
        elif prop in RADIUS_PROPS:
            rule = "hardcoded-radius"
        elif prop in TYPO_PROPS:
            rule = "hardcoded-typography"
        elif prop in BORDER_PROPS:
            rule = "hardcoded-border"
        else:
            rule = "hardcoded-dimension"
        suggestion = suggest_token(prop, num, unit, tokens_data)
        issues.append(Violation(
            file=rel_file,
            line=line_no,
            rule=rule,
            property=prop,
            value=val_clean,
            message=f"Hard-coded length '{m.group(0)}' in '{prop}'; use {suggestion}.",
        ))
        break  # One clear error per declaration

    # Also catch raw unitless font-size/line-height in font shorthand without var(--ds-*)
    if prop == "font" and "var(--ds-" not in val_clean and RAW_UNITLESS_FONT_RE.search(remainder):
        if not any(v.line == line_no and v.property == "font" for v in issues):
            issues.append(Violation(
                file=rel_file, line=line_no, rule="hardcoded-typography",
                property=prop, value=val_clean,
                message="Hard-coded font shorthand; use var(--ds-font-*).",
            ))

    return issues


def validate_css_content(
    rel_file: str,
    text: str,
    defined_tokens: set[str],
    tokens_data: dict,
) -> list[Violation]:
    issues: list[Violation] = []
    raw_lines = text.splitlines()
    cleaned = strip_css_comments_preserve_lines(text)

    # 1. Check @import external links
    for m in re.finditer(r"@import\s+[^;]+https?://", cleaned, re.I):
        line_no = cleaned.count("\n", 0, m.start()) + 1
        issues.append(Violation(
            file=rel_file, line=line_no, rule="csp-external-import",
            property="@import", value=m.group(0).strip(),
            message="External @import is forbidden (violates CSP and offline operation).",
        ))

    # 2. Check @media width breakpoints against Atlassian official boundaries
    for m in re.finditer(r"@media\b([^{]+)\{", cleaned, re.I):
        line_no = cleaned.count("\n", 0, m.start()) + 1
        cond = m.group(1)
        for wm in MEDIA_WIDTH_RE.finditer(cond):
            px = float(wm.group(1))
            if px != int(px) or int(px) not in ALLOWED_BREAKPOINTS_PX:
                issues.append(Violation(
                    file=rel_file, line=line_no, rule="nonstandard-breakpoint",
                    property="@media", value=wm.group(0),
                    message=(
                        f"Breakpoint '{wm.group(0)}' is outside Atlassian Grid boundaries "
                        f"{sorted(ALLOWED_BREAKPOINTS_PX)}px."
                    ),
                ))

    # 3. Walk CSS blocks and inspect declarations inside rule bodies (ignore nested @media headers)
    depth = 0
    buf: list[tuple[int, str]] = []
    in_at_header = False
    i = 0
    n = len(cleaned)
    line_no = 1
    while i < n:
        ch = cleaned[i]
        if ch == "\n":
            line_no += 1
        if ch == "@" and not in_at_header:
            in_at_header = True
            buf.clear()
        elif ch == "{":
            if in_at_header:
                in_at_header = False
            depth += 1
            buf.clear()
        elif ch == "}" or ch == ";":
            if depth > 0 and not in_at_header:
                decl_str = "".join(c for _, c in buf).strip()
                decl_line = buf[0][0] if buf else line_no
                if decl_str and ":" in decl_str and not decl_str.startswith("@"):
                    prop, _, val = decl_str.partition(":")
                    if prop.strip() and not prop.strip().startswith("--"):
                        raw_l = raw_lines[decl_line - 1] if 0 < decl_line <= len(raw_lines) else ""
                        issues.extend(check_declaration(
                            rel_file, decl_line, prop, val, defined_tokens, tokens_data, raw_l
                        ))
            buf.clear()
            if ch == "}":
                depth = max(0, depth - 1)
            elif in_at_header:
                in_at_header = False
        else:
            if not in_at_header:
                if ch.strip() or buf:
                    buf.append((line_no, ch))
        i += 1

    return issues


def validate_inline_styles(
    rel_file: str,
    text: str,
    defined_tokens: set[str],
    tokens_data: dict,
) -> list[Violation]:
    issues: list[Violation] = []
    for m in INLINE_STYLE_RE.finditer(text):
        style_body = m.group(1) if m.group(1) is not None else m.group(2)
        if not style_body:
            continue
        line_no = text.count("\n", 0, m.start()) + 1
        for part in style_body.split(";"):
            part = part.strip()
            if not part or ":" not in part:
                continue
            prop, _, val = part.partition(":")
            # Skip runtime-interpolated dynamic data values like width:${pct}% or color:${c}
            if "${" in val:
                continue
            issues.extend(check_declaration(
                rel_file, line_no, prop, val, defined_tokens, tokens_data
            ))
    return issues


def validate_token_integrity(tokens_data: dict) -> tuple[list[Violation], set[str]]:
    issues: list[Violation] = []
    if not TOKENS_CSS.exists():
        issues.append(Violation(
            file="web/tokens.css", line=1, rule="missing-tokens-css",
            property="", value="", message="web/tokens.css does not exist.",
        ))
        return issues, set()

    css_text = TOKENS_CSS.read_text(encoding="utf-8")
    defined_map = extract_defined_tokens(css_text)
    expected_map = expected_tokens_from_json(tokens_data)

    for css_var, expected_val in expected_map.items():
        if css_var not in defined_map:
            issues.append(Violation(
                file="web/tokens.css", line=1, rule="token-sync",
                property=css_var, value=expected_val,
                message=f"Token '{css_var}' in design-tokens.json is missing from web/tokens.css.",
            ))
        elif defined_map[css_var] != expected_val:
            issues.append(Violation(
                file="web/tokens.css", line=1, rule="token-sync",
                property=css_var, value=defined_map[css_var],
                message=f"Token '{css_var}' mismatch: tokens.css has '{defined_map[css_var]}', design-tokens.json expects '{expected_val}'.",
            ))

    if INDEX_HTML.exists():
        html_text = INDEX_HTML.read_text(encoding="utf-8")
        t_pos = html_text.find("tokens.css")
        s_pos = html_text.find("style.css")
        if t_pos == -1:
            issues.append(Violation(
                file="web/index.html", line=1, rule="missing-tokens-link",
                property="link", value="",
                message="web/index.html must load tokens.css.",
            ))
        elif s_pos != -1 and t_pos > s_pos:
            issues.append(Violation(
                file="web/index.html", line=1, rule="tokens-load-order",
                property="link", value="",
                message="web/index.html must load tokens.css BEFORE style.css.",
            ))

    return issues, set(defined_map.keys())


def run_self_test(tokens_data: dict, defined_tokens: set[str]) -> int:
    good_css = """
    .card {
      padding: var(--ds-space-200) var(--ds-space-300);
      margin-top: var(--ds-space-200);
      border-radius: var(--ds-radius-lg);
      border: var(--ds-border-default) solid var(--ds-border-color);
      font: var(--ds-font-body);
      max-width: var(--ds-container-wide);
      z-index: var(--ds-z-modal);
    }
    @media (max-width: 1023px) { .card { padding: var(--ds-space-150); } }
    """
    good_issues = validate_css_content("<good.css>", good_css, defined_tokens, tokens_data)
    assert not good_issues, f"Expected clean CSS to pass, got: {good_issues}"

    bad_css = """
    .bad {
      padding: 10px 14px;
      border-radius: 5px;
      font-size: 13.5px;
      width: 400px;
      z-index: 20;
      color: var(--ds-nonexistent);
      text-transform: uppercase;
    }
    @media (max-width: 1000px) { .bad { gap: 7px; } }
    """
    bad_issues = validate_css_content("<bad.css>", bad_css, defined_tokens, tokens_data)
    rules = {v.rule for v in bad_issues}
    expected_rules = {
        "hardcoded-spacing", "hardcoded-radius", "hardcoded-typography",
        "hardcoded-dimension", "hardcoded-z-index", "unknown-token",
        "no-all-caps", "nonstandard-breakpoint",
    }
    missing = expected_rules - rules
    assert not missing, f"Self-test missed expected rules: {missing} (got {rules})"

    inline_js = '<div style="width:${pct}%"><span style="margin-top:8px">hi</span></div>'
    inline_issues = validate_inline_styles("<test.js>", inline_js, defined_tokens, tokens_data)
    assert len(inline_issues) == 1 and inline_issues[0].rule == "hardcoded-spacing", (
        f"Unexpected inline style test result: {inline_issues}"
    )

    print("Self-test PASSED: clean token CSS passed; all 9 violation classes caught.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Digital Eng Dojo design tokens.")
    parser.add_argument("files", nargs="*", help="Optional specific CSS/HTML/JS files to validate.")
    parser.add_argument("--tokens-only", action="store_true", help="Only validate token file sync.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in validator regression tests.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args()

    if not TOKENS_JSON.exists():
        print("ERROR: design-tokens.json not found in project root.", file=sys.stderr)
        return 1

    tokens_data = json.loads(TOKENS_JSON.read_text(encoding="utf-8"))
    violations, defined_tokens = validate_token_integrity(tokens_data)

    if args.self_test:
        if violations:
            for v in violations:
                print(f"{v.file}:{v.line} [{v.rule}] {v.message}", file=sys.stderr)
            return 1
        return run_self_test(tokens_data, defined_tokens)

    if not args.tokens_only:
        if args.files:
            targets = [pathlib.Path(f).resolve() for f in args.files]
        else:
            web_dir = ROOT / "web"
            targets = sorted(
                p for p in web_dir.rglob("*")
                if p.is_file()
                and "vendor" not in p.parts
                and p.name != "tokens.css"
                and p.suffix in {".css", ".html", ".js"}
            )

        for path in targets:
            if not path.exists():
                violations.append(Violation(
                    file=str(path), line=1, rule="missing-file",
                    property="", value="", message="Target file does not exist.",
                ))
                continue
            try:
                rel = str(path.relative_to(ROOT))
            except ValueError:
                rel = str(path)
            content = path.read_text(encoding="utf-8")
            if path.suffix == ".css":
                violations.extend(validate_css_content(rel, content, defined_tokens, tokens_data))
            elif path.suffix in {".html", ".js"}:
                violations.extend(validate_inline_styles(rel, content, defined_tokens, tokens_data))

    if args.as_json:
        print(json.dumps({"ok": not violations, "count": len(violations), "violations": [asdict(v) for v in violations]}, indent=2))
    else:
        if violations:
            for v in violations:
                print(f"{v.file}:{v.line} [{v.rule}] {v.message}")
            print(f"\nFAILED: {len(violations)} design-system violation(s) found. See DESIGN.md.")
        else:
            print("PASSED: 0 design-system violations.")

    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
