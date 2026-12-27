# Digital Eng Dojo Design System

Permanent, enforceable design system for **Digital Eng Dojo**. Every numeric primitive, breakpoint, and rule below is extracted from the selected official sources.

---

## Selected System(s) + Justification

- **Primary:** **Atlassian Design System** — <https://atlassian.design/>
- **Secondary:** **IBM Carbon Design System** — <https://carbondesignsystem.com/>
- **Discarded:** Apple HIG, Google Material Design 3, Microsoft Fluent 2, Ant Design.

**Justification:**
1. **Users & domain:** Built for technical/developer web apps combining dense UI controls (`14px/20px`), long-form technical reading (`16px/24px`), emphasized KPI readouts (`font.metric.*`), and semantic corner radii (including `16px` video containers), complemented by Carbon's `$code-02` (`14px/20px`) for full-pane CodeMirror editing.
2. **Platform & stack:** Web-native, `rem`-first, and designed for system-font fallbacks (required by strict `default-src 'self'` CSP), with explicit light/dark elevation surface-plus-shadow rules expressed as zero-build CSS custom properties ([web/tokens.css](web/tokens.css)).
3. **Density & responsiveness:** Atlassian's three grid modes (`fixed-wide` `1296px`, `fixed-narrow` `864px`, `fluid`) and six viewport breakpoints (`320 / 480 / 768 / 1024 / 1440 / 1768px`) cover hub, syllabus, and split-pane views, while Carbon's non-conflicting workbench panel geometry, aspect ratios, and whitespace balance prevent crowding in multi-pane coding/charting screens.

### Primary-Over-Secondary Conflict Resolution
Whenever both systems define a primitive, **Atlassian (Primary) wins**:

| Primitive | Adopted (Primary: Atlassian) | Superseded (Secondary: Carbon) |
| :--- | :--- | :--- |
| Spacing scale | `0, 2, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80px` (+ `-2..-32px`) | `2..160px` (drops `96px`, `160px`) |
| Grid & breakpoints | 2/6/12 cols; `320/480/768/1024/1440/1768px`; gutters `12/16px`; margins `16/32px` | 4/8/16 cols; `320/672/1056/1312/1584px` |
| Border radius & width | `0, 2, 4, 6, 8, 12, 16, 9999px`; `1px` default / `2px` selected & focused | Sharp `0px` default |
| UI & heading type | `font.heading.*`, `font.body.*`, `font.metric.*`, `font.code` (`12/20px`, inline `0.875em`) | Productive/Expressive `-01`/`-02` headings & body |

**Non-conflicting Carbon additions adopted:**
- `--ds-text-code-lg` / `--ds-font-code-lg` (`14px/20px`, Carbon `$code-02`) for full-pane code editors (CodeMirror, source viewers).
- Fixed mini-unit sizing scale (`8–80px`), hybrid split-panel scaling rules, key-line alignment, aspect ratios (`1:1, 2:1, 2:3, 3:2, 4:3, 16:9`), and dense-section / calm-page whitespace balance.

---

## Spacing Scale

**Base unit:** `8px` (`0.5rem`, `space.100`).
**Source:** <https://atlassian.design/foundations/spacing/> and <https://atlassian.design/components/tokens/all-tokens>

| CSS Token | Source Token | `rem` | `px` | Usage Band |
| :--- | :--- | :--- | :--- | :--- |
| `--ds-space-0` | `space.0` | `0rem` | `0px` | Reset / flush edges |
| `--ds-space-025` | `space.025` | `0.125rem` | `2px` | Small (`0–8px`): tight micro-gaps, badge insets |
| `--ds-space-050` | `space.050` | `0.25rem` | `4px` | Small: icon-to-text, table cells, chips, inline code |
| `--ds-space-075` | `space.075` | `0.375rem` | `6px` | Small: compact control vertical padding |
| `--ds-space-100` | `space.100` | `0.5rem` | `8px` | Small (base `1×`): button groups, compact card internals, label-to-input |
| `--ds-space-150` | `space.150` | `0.75rem` | `12px` | Medium (`12–24px`): button/input horizontal padding, mobile/tablet gutter, body paragraph gap |
| `--ds-space-200` | `space.200` | `1rem` | `16px` | Medium: card/panel padding, desktop gutter, mobile/tablet outer margin, long-form paragraph gap |
| `--ds-space-250` | `space.250` | `1.25rem` | `20px` | Medium: spacious card/modal/reading pane padding |
| `--ds-space-300` | `space.300` | `1.5rem` | `24px` | Medium: section breaks inside panes, card grid gaps |
| `--ds-space-400` | `space.400` | `2rem` | `32px` | Large (`32–80px`): desktop outer margin, major section breaks |
| `--ds-space-500` | `space.500` | `2.5rem` | `40px` | Large: pane bottom scroll clearance, hero spacing |
| `--ds-space-600` | `space.600` | `3rem` | `48px` | Large: major structural section spacing |
| `--ds-space-800` | `space.800` | `4rem` | `64px` | Large: hub/home bottom clearance |
| `--ds-space-1000` | `space.1000` | `5rem` | `80px` | Large: maximum layout clearance |

- **Negative tokens** (`Atlassian space.negative.025..400`): `--ds-space-neg-025` (`-2px`) through `--ds-space-neg-400` (`-32px`) for bleed or marker alignment only.
- **Fixed component sizing** (`Carbon 2x Grid` + `Atlassian space.500`): `--ds-size-100` (`8px`), `--ds-size-200` (`16px`), `--ds-size-300` (`24px`), `--ds-size-400` (`32px`, standard controls), `--ds-size-500` (`40px`, large controls/toolbars), `--ds-size-600` (`48px`, top header), `--ds-size-800` (`64px`), `--ds-size-1000` (`80px`).
- **Responsive spacing:** Token values stay fixed; jump steps explicitly at breakpoints *(Carbon Spacing FAQ)*.

---

## Grid & Breakpoints

**Sources:** <https://atlassian.design/foundations/grid/> (Primary), <https://carbondesignsystem.com/elements/2x-grid/overview/> (Secondary)

### Breakpoints (Full Viewport Width)

| Breakpoint | Device | Viewport | Media Query Boundary | Columns | Gutter | Outer Margin |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `xxs` | Mobile | `320–479px` | `max-width: 479px` | `2` | `12px` (`--ds-space-150`) | `16px` (`--ds-space-200`) |
| `xs` | Tablet | `480–767px` | `min-width: 480px` / `max-width: 767px` | `6` | `12px` (`--ds-space-150`) | `16px` (`--ds-space-200`) |
| `s` | Tablet | `768–1023px` | `min-width: 768px` / `max-width: 1023px` | `6` | `12px` (`--ds-space-150`) | `16px` (`--ds-space-200`) |
| `m` | Desktop | `1024–1439px` | `min-width: 1024px` | `12` | `16px` (`--ds-space-200`) | `32px` (`--ds-space-400`) |
| `l` | Desktop | `1440–1767px` | `min-width: 1440px` | `12` | `16px` (`--ds-space-200`) | `32px` (`--ds-space-400`) |
| `xl` | Desktop | `1768px+` | `min-width: 1768px` | `12` | `16px` (`--ds-space-200`) | `32px` (`--ds-space-400`) |

### Grid Modes & Workbench Panels
- **Fixed-wide (`--ds-container-wide`: `81rem` / `1296px`):** Route Hub, Game Home, Course Roadmap.
- **Fixed-narrow (`--ds-container-narrow`: `54rem` / `864px`):** Curriculum Syllabus, modal max-width (`min(var(--ds-container-narrow), 100%)`).
- **Fluid (`100%`):** Split-pane workbenches (Mission Lab, Interactive Lesson, Video Course Workspace).
- **Grid scope:** Align top-level content containers to columns; use `--ds-space-*` for micro-elements inside containers. Never overflow into gutters/margins. Overlays sit outside the grid.
- **Split-pane behavior** *(Carbon 2x Grid)*: Headers/toolbars are fluid-width + fixed-height (`--ds-size-600` / `--ds-size-500`). Vertical split panes fill remaining viewport height on `≥1024px` (min width `--ds-pane-min` `320px`) and stack vertically (`height: auto`) at `max-width: 1023px`. Always verify mobile (`xxs`).
- **Aspect ratios** *(Carbon 2x Grid)*: Constrain media/stages/charts to `1:1`, `2:1`, `2:3`, `3:2`, `4:3`, or `16:9` (`--ds-ratio-*`). Video frames use `--ds-ratio-16-9`.

---

## Alignment & Visual Hierarchy Rules

**Sources:** <https://atlassian.design/foundations/typography/>, <https://atlassian.design/foundations/typography/applying-typography/>, <https://atlassian.design/foundations/elevation/>, <https://atlassian.design/foundations/accessibility/>, <https://carbondesignsystem.com/elements/typography/type-sets/>

### Typography Scale (`1rem = 16px`)

| Role | Composite Token | Size / Line Height | Weight | Usage |
| :--- | :--- | :--- | :--- | :--- |
| Heading XXL | `--ds-font-heading-2xl` | `2rem / 2.25rem` (`32/36px`) | `700` | Hub hero `<h1>` |
| Heading XL | `--ds-font-heading-xl` | `1.75rem / 2rem` (`28/32px`) | `700` | Route/mission `<h1>` |
| Heading L | `--ds-font-heading-lg` | `1.5rem / 1.75rem` (`24/28px`) | `700` | Primary workspace titles |
| Heading M | `--ds-font-heading-md` | `1.25rem / 1.5rem` (`20/24px`) | `700` | Act headers, route cards, modals |
| Heading S | `--ds-font-heading-sm` | `1rem / 1.25rem` (`16/20px`) | `700` | Top bar title, chart/panel headers |
| Heading XS | `--ds-font-heading-xs` | `0.875rem / 1.25rem` (`14/20px`) | `700` | Compact subsection headers |
| Heading XXS | `--ds-font-heading-2xs` | `0.75rem / 1rem` (`12/16px`) | `700` | Tight metadata headers (sparingly) |
| Body Large | `--ds-font-body-lg` | `1rem / 1.5rem` (`16/24px`) | `400` | Long-form prose (briefs, debriefs, lessons) |
| Body (Default) | `--ds-font-body` | `0.875rem / 1.25rem` (`14/20px`) | `400` | UI controls, descriptions, tables, transcripts, Q&A |
| Body Small | `--ds-font-body-sm` | `0.75rem / 1rem` (`12/16px`) | `400` | Hard `12px` floor: captions, chart axes/legends, badges |
| Metric L / M / S | `--ds-font-metric-lg/md/sm` | `28/32`, `24/28`, `16/20px` | `700` | Standalone KPIs/scores (always with `tabular-nums`) |
| Code (Compact) | `--ds-font-code-sm` | `0.75rem / 1.25rem` (`12/20px`) | `400` | Console logs, test IDs, timestamp pills |
| Code (Editor) | `--ds-font-code-lg` | `0.875rem / 1.25rem` (`14/20px`) | `400` | CodeMirror & full-pane source blocks *(Carbon `$code-02`)* |
| Code (Inline) | `--ds-text-code-inline` | `0.875em` (line-height `1`) | `400` | Inline code inside prose |

### Core Rules
1. **Heading hierarchy:** One `<h1>` per view; never skip `<h1>`–`<h6>` levels; headings stay `≥` body size and `≤ 2×` body size with clear steps between levels. Never use heading tokens inside buttons/tabs/chips (use body + weight instead) or fluid display styles inside containers.
2. **Weights & measure:** `400` for body, `500` for controls/text beside icons, `600` sparingly, `700` for headings/metrics. Constrain long-form prose to `60ch–80ch` (`--ds-measure-min`..`--ds-measure-max`).
3. **Key lines & alignment:** Left-align LTR text along shared vertical key lines; always place type against container padding, never on padding *(Carbon 2x Grid)*. Apply `font-variant-numeric: tabular-nums` to all metrics, counters, timers, and table numbers.
4. **Radius & borders** *(Atlassian All Tokens)*: `0px` (edge-docked/tabs), `2px` (tiny badges/tracks), `4px` (tags/timestamps/inline code/tooltips), `6px` (buttons/inputs/selects), `8px` (cards/charts/stages/dropdowns), `12px` (modals/large cards), `16px` (video player), `9999px` (pills/dots). Borders: `1px` default (`--ds-border-default`), `2px` selected & `:focus-visible` (`--ds-border-selected` / `--ds-border-focused`).
5. **Elevation & z-index** *(Atlassian Elevation)*: Four tiers — `sunken` (backdrop only; never inside raised/overlay), `default` (flat + `1px` border), `raised` (must pair `--ds-surface-raised` + `--ds-shadow-raised`), and `overlay` (must pair `--ds-surface-overlay` + `--ds-shadow-overlay`). In dark mode, higher elevations must be progressively lighter. Use `--ds-z-*` only (`100` base, `200` nav, `300` dialog, `400` popup, `500` blanket, `510` modal, `600` flag/toast, `700` spotlight, `800` tooltip).
6. **Accessibility:** Contrast `≥ 4.5:1` for normal text and `≥ 3:1` for large text/graphics in both light and dark modes; never signal state by color alone; use semantic HTML (`header`, `nav`, `main`, `section`); respect `prefers-reduced-motion`.

---

## Whitespace Principles

**Sources:** <https://atlassian.design/foundations/spacing/>, <https://carbondesignsystem.com/elements/spacing/overview/>

1. **Group by proximity:** Tightly related items use Small (`4–8px`); distinct groups use Medium (`16–24px`); major sections use Large (`32–48px`).
2. **Group by similarity:** Peer items (cards, mission rows, table rows, options) share identical padding and gaps.
3. **Space before dividers:** Separate groups with whitespace before adding borders or shadows; reserve raised elevation for at most one focal area per screen.
4. **Rank with space:** Give higher-importance titles and primary actions more surrounding whitespace than subordinate controls.
5. **Dense sections, calm page:** Technical panes (editors, tables, consoles) may stay dense (`4–12px`), but page margins (`16–32px`), section breaks (`24–48px`), and bottom clearance (`40–80px`) must let the eye rest.
6. **Optical adjustment stays on-scale:** Adjust unbalanced shapes by stepping to an adjacent `--ds-space-*` token — never off-scale values.

---

## Forbidden Practices

Enforced by [tools/check_design_tokens.py](tools/check_design_tokens.py):

1. **No raw length literals outside tokens:** Never hard-code `px`, `rem`, `em`, `pt`, or `ch` for spacing, radius, font-size, line-height, border/outline width, z-index, or fixed component dimensions in `web/*.css` (except `web/tokens.css` and `web/vendor/**`). Use `var(--ds-*)` (or `0`, `auto`, `%`, `fr`, `vh`/`vw`, `inherit`).
2. **No inline `style="..."` layout/spacing/type literals** in HTML/JS templates. Inline styles are permitted only for dynamic runtime data values (e.g., progress `width:${pct}%`, series colors).
3. **No non-Atlassian breakpoints:** `@media` width queries must use only `320, 479, 480, 767, 768, 1023, 1024, 1439, 1440, 1767, 1768` px.
4. **No sub-minimum or broken typography:** Never render text `< 12px`, long-form prose `< 16px`, headings smaller than body or `> 2×` body, multiple `<h1>` tags, or skipped heading levels.
5. **No all-caps prose or silent truncation:** Never apply `text-transform: uppercase` to non-acronyms; never truncate important text without an expand affordance.
6. **No unpaired elevations, nested sunken surfaces, external font CDNs, color-only status, or suppressed focus rings.**

---

## Token Map

Defined in [web/tokens.css](web/tokens.css) and mirrored in [design-tokens.json](design-tokens.json).

- **Spacing:** `--ds-space-0`, `-025`, `-050`, `-075`, `-100`, `-150`, `-200`, `-250`, `-300`, `-400`, `-500`, `-600`, `-800`, `-1000`; negative `--ds-space-neg-025`..`-400`.
- **Sizing:** `--ds-size-100`, `-200`, `-300`, `-400`, `-500`, `-600`, `-800`, `-1000`.
- **Grid & containers:** `--ds-bp-xxs`..`-xl`; responsive `--ds-grid-columns`, `--ds-grid-gutter`, `--ds-grid-margin`; `--ds-container-wide`, `--ds-container-narrow`, `--ds-pane-min`, `--ds-measure-min`, `--ds-measure-max`; `--ds-ratio-1-1`, `-2-1`, `-2-3`, `-3-2`, `-4-3`, `-16-9`.
- **Radius & borders:** `--ds-radius-none`, `-xs`, `-sm`, `-md`, `-lg`, `-xl`, `-2xl`, `-full`; `--ds-border-default`, `-selected`, `-focused`.
- **Typography:** `--ds-font-sans`, `--ds-font-mono`; `--ds-fw-regular`, `-medium`, `-semibold`, `-bold`; `--ds-text-*` / `--ds-lh-*` / `--ds-font-*` for `heading-2xl`..`heading-2xs`, `body-lg`, `body`, `body-sm`, `metric-lg/md/sm`, `code-sm`, `code-lg`, plus `--ds-text-code-inline`.
- **Elevation, z-index & surfaces:** `--ds-surface-sunken`, `--ds-surface`, `--ds-surface-raised`, `--ds-surface-overlay`, `--ds-surface-subtle`, `--ds-blanket`; `--ds-shadow-raised`, `--ds-shadow-overlay`, `--ds-shadow-overflow`; `--ds-z-base`, `-nav`, `-dialog`, `-popup`, `-blanket`, `-modal`, `-flag`, `-spotlight`, `-tooltip`; semantic `--ds-text`, `--ds-text-subtle`, `--ds-border-color`, `--ds-border-subtle`, `--ds-accent`, `--ds-accent-ink`, `--ds-selected-bg`, `--ds-status-good`, `--ds-status-bad`, `--ds-status-warn`, `--ds-status-todo`.
