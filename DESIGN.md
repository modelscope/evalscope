---
name: EvalScope Console
colors:
  # Violet foreground and filled controls use separate contrast targets.
  accent: "#b7aaff"
  accent-dark: "#d0c7ff"
  accent-fill: "#6c57d9"
  accent-fill-hover: "#725de2"
  field: "#131e2c"
  accent-dim: "rgba(170, 151, 255, 0.14)"
  purple: "#a78bfa"

  # Surface ladder (sunken → elevated) — DARK
  bg: "#101722"
  bg-deep: "#111b29"
  bg-card: "#182231"
  bg-card2: "#212f41"
  surface-glass: "rgba(24, 34, 49, 0.97)"

  # Text (3-step ladder) — DARK
  text: "#edf2fa"
  text-muted: "#b1bfd1"
  text-dim: "#97a7bb"
  on-filled: "#ffffff"

  # Hairline borders — dark slate
  border: "#2d3b4f"
  border-md: "#40516a"
  border-strong: "#72839a"

  # Semantic states
  success: "#10b981"
  warning: "#f59e0b"
  danger: "#ef4444"
  info: "#60a5fa"

  # Deep saturated pass/fail (boolean badges)
  pass: "rgb(45,104,62)"
  fail: "rgb(151,31,44)"

  # Light theme — cool gray canvas and white cards
  bg-light: "#f5f7fa"
  bg-deep-light: "#e8edf3"
  bg-card-light: "#ffffff"
  bg-card2-light: "#f0f4f9"
  surface-glass-light: "rgba(255, 255, 255, 0.97)"

  accent-dark-light: "#4f3abc"
  accent-fill-light: "#5c48ce"
  accent-fill-hover-light: "#4f3abc"
  field-light: "#ffffff"
  accent-light: "#5c48ce"
  accent-dim-light: "rgba(92, 72, 206, 0.09)"

  # Text
  text-light: "#18253b"
  text-muted-light: "#57677b"
  text-dim-light: "#657489"

  # Hairline borders
  border-light: "#dfe5ed"
  border-md-light: "#ccd6e2"
  border-strong-light: "#8796aa"

  # Compare slot accents (per-model tagging in compare view)
  compare-0: "#818cf8"
  compare-1: "#34d399"
  compare-2: "#fbbf24"

  # Chat-bubble role accents
  bubble-user: "#818cf8"
  bubble-bot: "#34d399"
  bubble-tool: "#fbbf24"
  bubble-reasoning: "#34d399"
  bubble-system: "rgba(148,163,184,1)"
typography:
  display-xl:
    fontFamily: System Sans
    fontSize: 24px
    fontWeight: 700
    letterSpacing: -0.02em
    lineHeight: 1.2
  title-md:
    fontFamily: System Sans
    fontSize: 16px
    fontWeight: 700
    letterSpacing: normal
    lineHeight: 1.25
  body-sm:
    fontFamily: System Sans
    fontSize: 14px
    fontWeight: 400
    letterSpacing: normal
    lineHeight: 1.5
  body-sm-strong:
    fontFamily: System Sans
    fontSize: 14px
    fontWeight: 500
    letterSpacing: normal
    lineHeight: 1.5
  body-xs:
    fontFamily: System Sans
    fontSize: 12px
    fontWeight: 400
    letterSpacing: normal
    lineHeight: 1.5
  label-xs:
    fontFamily: System Sans
    fontSize: 12px
    fontWeight: 600
    letterSpacing: 0.05em
    textTransform: uppercase
    lineHeight: 1.4
  table-xs:
    fontFamily: System Sans
    fontSize: 12px
    fontWeight: 600
    letterSpacing: normal
    textTransform: none
    lineHeight: 1.4
  caption-mono:
    fontFamily: System Mono
    fontSize: 12px
    fontWeight: 400
    letterSpacing: normal
    lineHeight: 1.4
  code:
    fontFamily: System Mono
    fontSize: 13px
    fontWeight: 400
    letterSpacing: normal
    lineHeight: 1.5
  button-sm:
    fontFamily: System Sans
    fontSize: 13px
    fontWeight: 500
    letterSpacing: normal
    lineHeight: 1.4
  button-md:
    fontFamily: System Sans
    fontSize: 14px
    fontWeight: 500
    letterSpacing: normal
    lineHeight: 1.4
  button-lg:
    fontFamily: System Sans
    fontSize: 16px
    fontWeight: 500
    letterSpacing: normal
    lineHeight: 1.4
fontFamily:
  sans: 'system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
  mono: 'ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", "DejaVu Sans Mono", "Courier New", monospace'
rounded:
  none: 0px
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "20px"
  full: 9999px
spacing:
  xs: 4px
  sm: 8px
  md: 12px
  lg: 16px
  xl: 20px
  2xl: 24px
  3xl: 32px
  4xl: 48px
  5xl: 64px
shadows:
  # Dark theme — slate canvas.
  sm: "0 1px 3px rgba(0, 0, 0, 0.15)"
  md: "0 4px 14px rgba(0, 0, 0, 0.22)"
  lg: "0 12px 32px rgba(0, 0, 0, 0.36)"
  glow: "none"
  glow-soft: "none"
  # Light theme — slate shadows for floating controls.
  sm-light: "0 1px 3px rgba(28, 49, 70, 0.08)"
  md-light: "0 4px 14px rgba(28, 49, 70, 0.10)"
  lg-light: "0 12px 32px rgba(28, 49, 70, 0.15)"
  glow-light: "none"
  glow-soft-light: "none"
gradients:
  brand: "linear-gradient(135deg, #816DF8 0%, #a78bfa 100%)"
  accent: "linear-gradient(135deg, #0F9C7E 0%, #06b6d4 100%)"
  surface: "linear-gradient(135deg, rgba(129,109,248,0.08) 0%, rgba(167,139,250,0.05) 100%)"

transition:
  fast: "150ms cubic-bezier(0.4, 0, 0.2, 1)"
  base: "250ms cubic-bezier(0.4, 0, 0.2, 1)"
  slow: "400ms cubic-bezier(0.4, 0, 0.2, 1)"
breakpoints:
  sm: 640px
  md: 768px
  lg: 1024px
  xl: 1280px
container:
  max-width: 1600px
  page-padding-x: 16px
  page-padding-y: 16px
score-formula:
  foreground: "hsl(score * 120, var(--score-fg-s), var(--score-fg-l))  # dark: 70%/45%, light: 85%/32%"
  background: "RGB-interpolated translucent companion, alpha * var(--score-bg-a-mul)  # dark: ×1, light: ×1.6"
  description: "0 → red, 0.5 → yellow, 1 → green — used for all dynamic score chips, badges, and SVG rings. Saturation, lightness, and bg alpha multiplier are theme-scoped CSS vars so yellow mid-tones stay legible on light surfaces without re-coding the brand HSL. Light theme bumps saturation +15pt to compensate for the lightness compression at hue ≈ 60 (olive)."
---

# Design System: EvalScope Console

## Principles {#principles}

> **Addressable section — `principles`.** The design philosophy, brand posture, and dual-theme parity rules that govern every downstream decision. See also the normative *Do's and Don'ts* under [Decision Records](#decisions).

EvalScope helps engineers choose benchmarks, configure tasks and compare model results. Put the result and the next action in view together. Keep detailed configuration available on demand.

- Use a cool gray canvas with white panels in light mode and neutral slate surfaces in dark mode.
- Keep layout and meaning consistent across themes. Reserve saturated violet for primary actions and checked controls. Show the current route with an underline.
- Use one prominent summary per page. Keep headers, numeric columns and action groups aligned.
- Use the existing score gradient, chat roles and comparison colors to express data. Pair color with labels or values.

## Design Tokens {#tokens}

> **Addressable section — `tokens`.** The executable token reference: color, typography, layout, elevation, and shape scales. Runtime CSS custom properties in `evalscope/web/src/index.css` are the source of truth. `npm run design:tokens` synchronizes the matching frontmatter values, while the drift check fails CI when the generated documentation is stale.

### Colors

The CSS in `evalscope/web/src/index.css` defines the palette. Values in the front matter are synchronized with `npm run design:tokens`. Keep theme-specific differences in CSS.

#### Brand & Accent

- Use `--accent` for links, navigation, focus and selected labels. Use `--accent-dim` for subtle selection backgrounds.
- Use `--accent-fill` with `--text-on-filled` for solid buttons and checks. Use `--accent-fill-hover` on hover. Dark mode uses a lighter foreground violet and a deeper fill to keep both labels readable.

#### Surface

Use `--bg` for the canvas, `--bg-card` for panels and `--bg-card2` for table headers and hover states. Inset tab groups use `--bg-deep`. Inputs use `--field`. The sticky header uses `--surface-glass` with a bottom hairline.

#### Text

Use `--text` for content and `--text-muted` for labels and secondary values. Reserve `--text-dim` for nonessential hints and icons.

#### Hairlines

Use solid slate borders in both themes. Apply `--border` to cards and dividers, `--border-md` to inputs and secondary actions, and `--border-strong` to interactive boundaries.

#### Semantic

- **Success** (`{colors.success}` — `#10b981` / `#059669`) / **Success Bg** (`rgba(16,185,129,0.08)`) / **Success Border** (`rgba(16,185,129,0.20)`): Confirmed / passed states; success toasts; chat-bot bubble border.
- **Warning** (`{colors.warning}` — `#f59e0b` / `#d97706`) / **Warning Bg** (`rgba(245,158,11,0.08)`) / **Warning Border** (`rgba(245,158,11,0.20)`): Pending / caution; tool-call chat bubbles.
- **Danger** (`{colors.danger}` — `#ef4444` / `#dc2626`) / **Danger Bg** (`rgba(239,68,68,0.08)`) / **Danger Border** (`rgba(239,68,68,0.20)`): Errors, fail badges, validation, destructive actions.
- **Info** (`{colors.info}` — `#60a5fa` / `#3b82f6`): Latency chart series, informational toasts.
- **Pass** (`{colors.pass}` — `rgb(45,104,62)` / `rgb(16,108,55)`) / **Fail** (`{colors.fail}` — `rgb(151,31,44)` / `rgb(180,30,42)`): Deep saturated greens / crimsons for boolean pass/fail badges where the tone needs more weight than the soft semantic family.

#### Score Gradient (Signature)

The product's emotional core. A 0-1 score maps to **`hsl(score × 120, 70%, 45%)`**: 0 → red, 0.5 → yellow, 1 → green. Used as both foreground and translucent background on score chips, dataset chips, and group-header best-score callouts. This is computed inline (`scoreColor` / `scoreBg` helpers), never stored as a static palette. **Treat the formula as a brand asset** — do not reskin to a 5-step bucket, do not introduce a 4th hue.

Foreground uses HSL for predictable hue progression; background uses an RGB-interpolated stop pair (rich mid-tones, more saturated yellows) for visual continuity with the existing chip/badge appearance. Do not rewrite the bg to HSL alpha — the mid-tone shift will break existing visual reads.

The light theme adjusts saturation and lightness so mid-range scores remain readable against a pale canvas.

- **`--score-fg-s`** — saturation for the HSL foreground. Dark: `70%`. Light: `85%` (the +15pt bump compensates for the lightness compression at hue ≈ 60; without it, mid scores render as washed-out olive on light surfaces).
- **`--score-fg-l`** — lightness for the HSL foreground. Dark: `45%`. Light: `32%` (darker olive/forest/maroon read cleanly on light surfaces).
- **`--score-bg-a-mul`** — alpha multiplier for the RGB-interpolated bg. Dark: `1`. Light: `1.6` (boosts washed-out yellows so the pill bg is actually visible).

`scoreColor` / `scoreBg` emit CSS expressions (`hsl(h var(--score-fg-s) var(--score-fg-l))`, `rgb(r g b / calc(α * var(--score-bg-a-mul)))`) — the browser picks the right value per active theme. **Do not** hardcode these in JS or fork separate light/dark helpers.

**Score Ring** (`{components.score-ring}` — SVG circular progress used in `<ReportSummaryStats>` and the "Overall Score" callout in `<DetailsTab>`): the active arc is `stroke={scoreColor(score)}`. Stroke width must be **≥6 px** for the 48 × 48 mini ring and **8 px** for the 72 × 80 summary ring — anything thinner reduces the colored area to the point where the mid-hue olive stops carrying. Background arc uses `var(--border)` for a neutral track.

#### Compare Slots

Three per-model accent colors used to tag side-by-side model comparisons. Each slot has a `dot`, `border`, `bg`, and `bg-header` tint at ~10-30 % alpha:

- **Slot 0** (`{compare.0.dot}` — `#818cf8` / `#6c57e8`): Indigo.
- **Slot 1** (`{compare.1.dot}` — `#34d399` / `#0a8a6e`): Mint.
- **Slot 2** (`{compare.2.dot}` — `#fbbf24` / `#d97706`): Amber.

If a comparison view exceeds 3 models, *do not invent a 4th brand color* — collapse into a numbered legend instead.

#### Chat Bubble Roles

Five semantic roles, each with a complete 7-token set (`bg`, `bg-hl`, `border`, `border-hl`, `icon-bg`, `icon-border`, `color`):

- **User** — Indigo family (`#818cf8` color).
- **Bot** — Emerald family (`#34d399` color).
- **Tool** — Amber family (`#fbbf24` color).
- **Reasoning** — Dim emerald (lower-saturation companion to Bot).
- **System** — Slate gray (`rgba(148,163,184,*)`).

Bubble containers are `{rounded.md}` with the role's tint background and border; hover/highlight states use the `*-hl` variants.

#### KPI Icon Tile

The dashboard and benchmark estimator use a continuous dark summary surface in both themes. The first value uses mint for emphasis. Other values are white, and the icons share the label colour.

**Do not introduce a per-KPI hue.** The four counters are the same kind of quantity, so distinct hues would assert a distinction that does not exist, and would put the loudest colour in the app on its least specific numbers. A hue is reserved for values that carry a meaning, such as `{chart.*}` for perf-metric series or the score scale.

#### Chart Palette (Perf Metrics)

Four hue tokens used to mark perf-metric series (latency / TTFT / TPOT / token-usage) across the KPI strip, the chart series legends, and the percentile-table accent headers in `<PerfMetricsPanel>`. **The two themes use different RGB values for the same hue:**

- **Latency** (`{chart.latency}` — `#60a5fa` dark / `#2563eb` light)
- **TTFT** (`{chart.ttft}` — `#34d399` dark / `#047857` light)
- **TPOT** (`{chart.tpot}` — `#a78bfa` dark / `#5b48e0` light)
- **Token** (`{chart.token}` — `#94a3b8` dark / `#5a6378` light)

Use the chart colors for both series and keys. The comparison radar follows the first three model slots in selection order. Keep its legend below the plot and scroll wide matrices within their own panels. KPI strips within the performance panel use the card surface.

#### Brand Gradients (Decorative)

- **Brand** (`{gradients.brand}` — `linear-gradient(135deg, #816DF8 → #a78bfa)`): For `gradient-text` and large brand moments.
- **Accent** (`{gradients.accent}` — `linear-gradient(135deg, #0F9C7E → #06b6d4)`): For the optional emerald-to-cyan accent text.
- **Surface** (`{gradients.surface}` — `linear-gradient(135deg, rgba(129,109,248,0.08) → rgba(167,139,250,0.05))`): The subtle violet wash layered behind KPI cards via `::before`.

### Typography

#### Font Family

Two cross-platform **system font stacks** carry the entire system — each OS resolves to its own native UI face. No `@font-face` is loaded; this is deliberate. Each stack starts with the modern CSS `system-ui` / `ui-monospace` generic family and falls back to named faces for older browsers and per-OS targets:

1. **System sans** (`{typography.font-sans}` — `system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif`): Every display, body, button, link, and label. Working weights: 400 / 500 / 600 / 700. Resolves to **SF Pro** on macOS / iOS, **Segoe UI** on Windows, **Roboto** on Android / ChromeOS, and the desktop default (Cantarell / Noto / DejaVu) on Linux.
2. **System mono** (`{typography.font-mono}` — `ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", "DejaVu Sans Mono", "Courier New", monospace`): Timestamps, scores, model IDs, and any tabular-numeric data. Weight 400 only. Resolves to **SF Mono** on macOS, **Consolas** on Windows, **Liberation Mono / DejaVu Sans Mono** on Linux. The full chain matters — without the OS-specific named fallbacks, non-mac users land on `Courier New`, breaking the tabular-numeric look.

Antialiasing is forced (`-webkit-font-smoothing: antialiased`). No web font is loaded — the brand reads as "native developer tool, not marketing site" precisely because of this. The trade-off is per-OS rendering variance; if pixel-identical screenshots across platforms are required, see *Note on Font Substitutes* below.

#### Hierarchy

| Token | Size | Weight | Tracking | Use |
|---|---|---|---|---|
| `{typography.display-xl}` | 24px | 700 | tight | Hero number where a single figure is the whole message. |
| `{typography.title-md}` | 16px | 700 | normal | Card-title model name, group-header titles, brand wordmark. |
| `{typography.body-sm}` | 14px | 400 / 500 | normal | Default body text, button-md label, table-cell text, paragraph copy. |
| `{typography.label-xs}` | 12px | 600 | wider | **UPPERCASE** secondary label, form label, badge text — the brand's signature eyebrow. |
| `{typography.body-xs}` | 12px | 400 / 500 | normal | Empty-state hint, pill / badge body, mobile-nav link. |
| `{typography.table-xs}` | 12px | 600 | normal | Sentence-case column labels |
| `{typography.caption-mono}` | 12px | 400 (mono) | normal | Timestamps, score values, dataset names in chips. |
| `{typography.code}` | 13–14px | 400 (mono) | normal | Log viewer, JSON viewer, terminal-style output. |
| `{typography.button-sm}` | 12px | 500 | normal | `{components.button}` `size="sm"`. |
| `{typography.button-md}` | 14px | 500 | normal | `{components.button}` `size="md"` (default). |
| `{typography.button-lg}` | 16px | 500 | normal | `{components.button}` `size="lg"` — for hero callouts only. |

#### Principles

- **UPPERCASE + `tracking-wider` is the eyebrow voice — never the headline voice.** It marks "this introduces a region." Card titles, model names, and KPI labels stay sentence-case (or lower-case for the brand wordmark's lowercase "v").
- **`tracking-tight` is reserved for the display tier** — KPI numbers and the brand wordmark only. It tells the reader "this is set big on purpose."
- **`tabular-nums` + `font-mono` everywhere numbers must align** — KPI values, score chips, timestamps, percentage cells. Treat numbers as data, not prose.
- **Weight 700 is the display ceiling.** No `font-extrabold` / `font-black`. The brand reads as a calmer system because of this.
- **Line-heights inherit Tailwind defaults** (1.5 for body, 1.25 for headings). Don't override globally; rely on padding for vertical rhythm in tight stacks (cards, chips).
- **No web font.** The system stack is the system. Loading Inter or Geist on top would break the "native console" feel.

#### Note on Font Substitutes

EvalScope uses the OS-native stack, so there are no proprietary faces to substitute. If a future skin needs to enforce a *single* face across all OSes for screenshot consistency:

- **Sans substitute** — *Inter* (400 / 500 / 600 / 700) is the closest stylistic match to the SF-on-macOS rendering; preserves the geometric / neutral character.
- **Mono substitute** — *JetBrains Mono* (400) at 12–14 px matches the technical voice well; *IBM Plex Mono* is a close second.

### Layout

#### Spacing System

- **Base unit**: 4 px (Tailwind's default scale).
- **Tokens** (Tailwind-aligned):
  - `{spacing.xs}` 4 px · `{spacing.sm}` 8 px · `{spacing.md}` 12 px · `{spacing.lg}` 16 px · `{spacing.xl}` 20 px · `{spacing.2xl}` 24 px · `{spacing.3xl}` 32 px · `{spacing.4xl}` 48 px · `{spacing.5xl}` 64 px.
- **Page padding** is 16 px vertically. The shared `console-width` aligns the header and page content.
- **Card interior padding**: 16 px vertically and 16–20 px horizontally, 12 px header strips (`{spacing.md} {spacing.xl}`).
- **Inline gap**: `{spacing.md}` (12 px) for component rows inside a card, `{spacing.xl}` (20 px) for inter-section gaps between major page blocks.
- **Pill / chip gap**: `{spacing.sm}` (6-8 px) — tight, scan-friendly. Pills are meant to wrap.

#### Grid & Container

- **Max width**: `1600px` (`max-w-[1600px]`). Centered (`mx-auto`). Wide enough for 4-up KPI strip + side-by-side comparison; narrow enough that line-length never sprawls.
- **Column patterns**:
  - **KPI strip**: 4-up at `lg+`, 2-up below (`grid-cols-2 lg:grid-cols-4`).
  - **Compare view**: 2-3 columns at desktop, vertical stack on mobile.
  - **Eval timeline**: single column of full-width rows, no grid.
  - **Form pairs**: `grid-cols-1 md:grid-cols-2` for label-value pairs.
- **Gutters** start at 16 px, scale to 3vw from `md`, and reach 48 px from `2xl`.

#### Whitespace Philosophy

Whitespace separates the *bands* — not the components inside a band. Section spacing is generous (`flex flex-col gap-5` → 20 px between major blocks); card interiors are tight (`gap-2` / `gap-3` between rows inside a card). The page reads as engineered — *large gaps + tight interior, never the other way around*. The dark page lets cards float visually without needing margin to assert themselves; the hairline border does the bordering work.

The brand's voice is **information-rich but uncluttered** — a typical dashboard packs a 4-tile KPI strip, a 30-row sortable eval list, search + sort + view-toggle controls, and the page still feels scannable because:
1. Tokens enforce a 3-step text hierarchy on every row.
2. UPPERCASE eyebrows visually section the layout without horizontal rules.
3. Score chips compress a percentage + benchmark name + color signal into 6 characters of mono.

#### Responsive Strategy

##### Breakpoints (Tailwind defaults)

| Name | Width | Key Changes |
|---|---|---|
| Mobile | < 640px | Nav collapses to hamburger drawer; KPI grid drops to 2-up; all controls stack. |
| Small | 640–767px | GitHub icon and locale toggle appear in nav; KPI still 2-up. |
| Tablet | 768–1023px | Nav switches to **icon-only mode** with tooltips; main content full-width. |
| Desktop | 1024–1279px | Full pill-style nav with icon + label; KPI strip goes 4-up. |
| Wide | ≥ 1280px | Container holds at `max-w-[1600px]`; bands stretch but content centers. |

##### Touch Targets

**Normative rule (executable, enforced — see [Component Contracts](#component-contracts)).** Every primary `Pointer_Target` — navigation, mobile menu, compare-selection, and disclosure controls — MUST expose a hit area of **≥ 44 × 44 CSS px on coarse pointers**. This is a hard floor asserted by the E2E/axe suite at the 390 px viewport, **not** a documented known-failure or accepted compromise.

The *visual* chrome may be smaller than the *hit area*, and only the hit area is governed by the rule. The top-nav icon-only buttons (tablet) render a 32 × 32 visual box, but on coarse pointers their tappable region is expanded to ≥ 44 × 44 via symmetric padding / an `::before` hit-area overlay — the icon stays 32 × 32, the target does not shrink below the floor. Primary buttons reach ~36 px tall in `md` and ~44 px in `lg`; where an `md` button is a primary `Pointer_Target` on touch, it is promoted to the 44 px hit area by the same rule.

##### Collapsing Strategy

- **Nav**: Desktop = pill-row with icon + label; tablet = icon-only pills; mobile = logo + hamburger toggling a stacked drop-down (`max-height` animated, 300 ms).
- **KPI strip**: 4-up → 2-up below `lg`. A single rounded outline encloses all four values.
- **Eval timeline**: Single column at all sizes — already a vertical list.
- **Forms**: Two-column label/value at `md+`, single column below.
- **Table**: Horizontal scroll wrapper preserves all columns rather than dropping them. The card-shell border keeps the scroll area framed.

##### Image / Icon Behavior

- **Iconography**: `lucide-react`, almost always 14–18 px, color inherits `currentColor`. The only non-Lucide mark is the brand SVG in the top-nav (a hand-drawn triangle with an amber check, rendered with `currentColor` so it follows theme).
- **No marketing imagery**: This is a console — no hero photo, no customer-logo strip, no illustrated empty-states. Empty states use a single Lucide icon in a 64 × 64 `{rounded.lg}` deep-well tile.
- **Charts**: Plotly-based, theme-aware — chart series colors are `{colors.chart-*}` tokens (latency / TTFT / TPOT / token).

### Elevation & Depth

Use a flat canvas (L0) and hairline panels (L1) for most content. Use a small shadow (L2) for selected segments and interactive card hover, a medium shadow (L3) for menus and sticky actions, and the largest shadow (L4) for dialogs. Keep cards stationary on hover. The legacy glow tokens resolve to `none`.

### Shapes

#### Border Radius Scale

| Token | Value | Use |
|---|---|---|
| `{rounded.none}` | 0px | Full-bleed sections, table cell interiors. |
| `{rounded.xs}` | 4px | `{tokens.radius-xs}` — tightest inline pill (rarely used directly). |
| `{rounded.sm}` | 8px | `{tokens.radius-sm}` — buttons (sm/md), inputs, tabs, view-toggle buttons. Most in-product chrome lives here. |
| `{rounded.md}` | 12px | `{tokens.radius}` — **default card radius**. Cards, KPI tiles, group-header containers, large buttons. |
| `{rounded.lg}` | 16px | `{tokens.radius-lg}` — empty-state icon tile. |
| `{rounded.xl}` | 20px | `{tokens.radius-xl}` — reserved (used by occasional rounded-2xl Tailwind class on welcome / empty states). |
| `{rounded.full}` | 9999px | Badges, chips, score pills, mobile-nav icon buttons. |

**No pill (100-px) shape.** Unlike Vercel's marketing pill, EvalScope is an in-product surface; all CTAs use `{rounded.sm}` 8 px. Pills (`{rounded.full}`) are exclusively for *data* — badges, chips, score indicators.

#### "Photography" — Iconography Geometry

- **Brand mark**: Hand-drawn SVG triangle with an amber check; rendered inline at 28 × 25 px with `currentColor` so it follows theme.
- **Lucide icons**: 14 px in dense lists, 16 px in nav, 18 px in form controls, 28 px in empty-state hero tiles. Stroke width 1.5–2.
- **KPI icons** sit beside the caption at 17px. An arrow marks a link to the matching reports.
- **Chart**: Plotly canvas, no rounded corners; sits inside a `{rounded.md}` card frame.

## Components {#components}

> **Addressable section — `components`.** The component contracts built from the tokens above: buttons, cards, inputs, tabs, navigation, tables, badges, and the signature composite surfaces. Each entry references tokens by name so a re-skin propagates automatically.

### Buttons

The brand operates with three button variants — *all in-product scale*, no marketing pill:

**`{components.button.primary}`** — the canonical violet CTA.
- Use `--accent-fill`, white text and an 8 px radius on small and medium buttons. Hover changes the fill and pressing scales to 0.98.

**`{components.button.ghost}`** — the transparent secondary.
- Transparent background → `{colors.bg-card}` on hover → `{colors.bg-card2}` on active. Text `{colors.text}`. Used inside top-nav, toolbars, and inline icon-buttons.

**`{components.button.outline}`** — the hairline tertiary.
- Card surface with a 1 px `--border-md` border. Hover turns the label and border violet.

**Sizes**:
- `sm` uses 13 px text, 6/12 padding and an 8 px radius.
- `md` — 14-px text (`{typography.button-md}`), 8/16 padding, `{rounded.sm}`, ~36 px tall *(default)*.
- `lg` — 16-px text (`{typography.button-lg}`), 10/24 padding, `{rounded.md}`, ~44 px tall.

Disabled = `opacity: 0.5` + `cursor: not-allowed`. Transitions use `{tokens.transition}` (0.18 s ease) consistently — never custom per button.

### Cards & Containers

**`{components.card}`** — the canonical card.
- Card background with a 1 px border, 12 px radius and 16–20 px padding. Use sentence case and `{typography.title-md}` for the main card title.

**`{components.card-hover}`** — utility applied to clickable cards.
- Strengthen the border on hover and use the small shadow.

**`{components.kpi-strip}`** — the counter strip that opens a page.
- The dashboard uses a single summary strip with hairline dividers. Place a 13px label above the tabular value. Use the first two counters to open the evaluation and performance lists.
- The in-panel variants use card surfaces and 12px captions below the values. Use 18px values for `dense` and 16px for `inline`. Long labels and numbers wrap within their cells.

**`{components.card-glass}`** — the glassmorphic surface used by the top-nav.
- `{colors.surface-glass}` background + 12-px backdrop-blur. Always combined with a 1-px hairline border. Reserve for sticky-positioned surfaces — diffuse blur is performance-sensitive.

**`{components.row-card}`** — borderless button styled as a list row (the eval-run rows on the dashboard).
- Background `{colors.bg-card}`, padding 16-20 px, `{rounded.md}`, 1-px `{colors.border}` border. Hover only changes border tint to `{colors.border-md}` — *no transform* — kept calm for dense lists.

### Inputs & Forms

**`{components.input}`** — the canonical text input.
- Use `--field`, a 1 px `--border-md` border and 14 px text. Use `--accent` for the focus border and a visible focus ring.
- Error state: border + ring swap to the danger family; 12 px `{colors.danger}` helper line below.

**`{components.label}`** — input label.
- Use a 12 px medium-weight label in `--text-muted` above the input.

**`{components.select}`** / **`{components.search-input}`** — same chrome as `{components.input}`. The select uses the native `<select>` styled with the same class.

### Tabs

**`{components.tabs}`** — pill-container.
- The selected segment has a card surface, subtle shadow and violet text. Other segments show muted text directly on the inset track.

### Navigation

**`{components.top-nav}`** — sticky top navigation.
- The sticky header has a 58 px content area and a bottom border.
  - **Desktop (lg+)** uses an icon and label with a 2 px active underline.
  - **Tablet (md–lg)** uses named icons and the same underline.
  - **Mobile (< md)** — logo + hamburger toggling a stacked drop-down with animated `max-height` (300 ms ease-in-out).

**`{components.nav-link}`** uses muted text by default, full text color on hover and accent text on the current route.

**`{components.icon-button}`** — circular ghost icon container in the nav.
- 32 × 32, `{rounded.sm}`, transparent background → `{colors.bg-card2}` on hover, icon inherits `{colors.text-muted}` → `{colors.text}`.

### Tables

**`{components.table}`** — sortable data table.
- Wrapped in `{components.card}` chrome (`{rounded.md}` border + bg) with `overflow-x-auto`.
- Column headers use 12 px semibold text. Sortable headers include keyboard-operable buttons and indicate direction with an icon and `aria-sort`.
- **Row dividers**: 1-px `{colors.border}`. Clickable rows hover-fill `{colors.bg-card2}`.
- **Empty state**: Centered, dimmed "No data" cell — no illustration.

### Badges, Chips & Pills

**`{components.badge}`** — fully rounded inline pill.
- `{rounded.full}`, 8/2 padding, `{typography.body-xs}`. Four variants pair an 8-10 % alpha background with a saturated foreground: `default → accent`, `success → green`, `warning → yellow`, `danger → red`.

**`{components.filter-chip}`** — dismissable filter chip.
- Same pill shape as `{components.badge}`, with an optional 3.5 × 3.5 circular dismiss button (`X` icon).

**`{components.score-chip}`** — the signature dynamic-score pill.
- `{rounded.full}`, 8/2 padding, `{typography.caption-mono}`, **outline treatment**: transparent bg + 1-px `scoreColor` border + `scoreColor` text. Format: `"benchmark-name 87.3"` — the chip *is* the data point. Used in the eval timeline, dashboard tiles, and the leaderboard rows.
- Outline (not filled) on purpose: a filled pill at hue ≈ 60 paints high-luminance yellow (`rgb(255, 255, 0)`) which dominates whatever surface it sits on, regardless of theme. Outline keeps hue legible while letting the chip recede into the row.

### Signature Components

**`{components.kpi-strip}`** — see *Cards & Containers* above.

**`{components.eval-run-card}`** — a full-width borderless button-styled card row.
- Two rows of content: bold model name + colored score pill on the right; second row has a mono timestamp + a wrap of `{components.score-chip}` entries (one per benchmark). Hover only changes border tint (no lift).

**`{components.chat-bubble}`** — five-role chat surface.
- `{rounded.md}` container with role-specific bg / border / icon-bg / icon-border / color from the `{colors.bubble-*}` token family (user / bot / tool / reasoning / system). Hover strengthens border via `*-hl` variants.

**Two variants**:
- `bar` (default in chat lists) — `rounded-sm` container, 3-px left vertical accent in the role's color, role's tint as bg. Used by the streaming chat log where many bubbles stack and visual weight must stay low.
- `card` — `rounded-md` container with role's full bg + 1-px border. Used in standalone bubbles outside a scrolling list (eval result preview, single-message dialogs).

**`{components.empty-state}`** — first-contact / no-data state.
- Vertical-center stack: 64 × 64 `{rounded.lg}` deep-well tile holding a 28-px Lucide icon (`{colors.accent}` for welcome states, `{colors.text-dim}` for empty/no-results), followed by a 2-line message — title in `{typography.body-sm}` `{colors.text}` (welcome) or `{colors.text-muted}` (empty), hint in `{typography.body-xs}` `{colors.text-dim}`.

**`{components.path-bar}`** — the dashboard's "scan this directory" input row.
- Place the editable directory field and outline scan action beside the page title. On mobile, move them together to a full-width row below the title.

**`{components.score-badge}`** — the bold percentage pill at the top of an eval row.
- `{rounded.full}`, 10/2 padding, `{typography.body-sm}` bold + `tabular-nums`, HSL-computed fg/bg. Distinct from `{components.score-chip}` by size and weight.

### Component Contracts (Responsive & State) {#component-contracts}

> **Addressable sub-section — `component-contracts`.** Every responsive component below carries two contracts, and both are **normative and executable** — not descriptive prose:
>
> - a **Responsive contract** — the layout, wrapping, and visibility behavior at each of the five breakpoints (**Mobile < 640 px · Small 640–767 px · Tablet 768–1023 px · Desktop 1024–1279 px · Wide ≥ 1280 px**, per [Responsive Strategy](#tokens)'s breakpoint table), and
> - a **State contract** — the presentation requirement for every visible state (**default · hover · focus · active · disabled · error**). A state a component cannot enter is listed as *n/a* with the reason, so the enumeration stays complete.

#### Normative contract rules (executable, not aspirational)

These thresholds are **enforceable rules, not logged known-failures**. The E2E/axe suite (task 19.2) asserts them at the 390 px viewport and in both themes; a violation fails CI. Each component contract below inherits them.

- **R-TOUCH — Touch-target floor 44 × 44 CSS px.** On coarse pointers, every primary `Pointer_Target` in navigation, the mobile menu, compare-selection, and disclosure controls MUST expose a hit area **≥ 44 × 44 CSS px**, independent of the visual icon/box size (padding or an `::before` overlay carries the extra area).
- **R-CONTRAST — AA contrast floor.** Essential text MUST meet **AA_Contrast in both themes**: **≥ 4.5 : 1** for normal text and **≥ 3 : 1** for large text (≥ 24 px, or ≥ 18.66 px bold). `dim`/`muted` tokens applied to essential content are promoted to clear this floor; non-text focus indicators MUST reach **≥ 3 : 1** against the adjacent background.
- **R-WRAP — No lossy truncation of essential metadata.** Responsive text containers use `break-words` + `min-w-0` and MUST NOT apply `truncate`/ellipsis/overflow-hidden to essential metadata; at 390 px every field label and value stays visible and wraps at word (then character) boundaries with no page-level horizontal scroll.
- **R-FOCUS — Visible focus in both themes.** Every interactive component's **focus** state renders a visible focus indicator (`{colors.accent}` ring + `{colors.accent-dim}` fill) meeting R-CONTRAST's ≥ 3 : 1 non-text floor on both themes. Individual state contracts reference this rule rather than restating it.

#### `{components.top-nav}` / `{components.nav-link}` / `{components.icon-button}` — navigation

- **Responsive contract:**
  - **Mobile < 640:** logo + hamburger only; nav items collapse into a stacked drop-down (animated `max-height`, 300 ms); GitHub link + locale toggle live inside the drawer. Drawer toggle and every drawer item satisfy R-TOUCH.
  - **Small 640–767:** hamburger drawer retained; GitHub icon and locale toggle surface directly in the bar.
  - **Tablet 768–1023:** icon-only pill buttons (32 × 32 visual) with `title` tooltips; text labels hidden; hit area ≥ 44 × 44 per R-TOUCH.
  - **Desktop 1024–1279** uses full links with an icon and label.
  - **Wide ≥ 1280:** identical to Desktop; container caps at `max-w-[1600px]`, bar content centers.
- **State contract:**
  - **default:** `{colors.text-muted}` label on transparent fill.
  - **hover:** label lifts to `{colors.text}`, fill → `{colors.bg-card2}`.
  - **focus:** per R-FOCUS.
  - **Current route** uses violet text with an underline on desktop and tablet, and a tinted fill on mobile.
  - **disabled:** *n/a* — nav destinations are always actionable.
  - **error:** *n/a* — navigation carries no validation state.

#### `{components.button}` — buttons (primary / ghost / outline)

- **Responsive contract:** intrinsic width, wraps within its container per R-WRAP; size is chosen by usage, not breakpoint (`sm` ~28 px, `md` ~36 px, `lg` ~44 px). A primary `Pointer_Target` button on coarse pointers is promoted to the 44 px hit area (R-TOUCH) regardless of visual size. Toolbar button rows wrap to a new line below `md` rather than horizontally scrolling.
- **State contract:**
  - **default:** variant fill/border per *Buttons* above; label meets R-CONTRAST (`{colors.on-filled}` on primary, `{colors.text}` on ghost/outline).
  - **Hover** changes the primary fill, highlights the ghost surface and emphasizes the outline border.
  - **focus:** per R-FOCUS.
  - **active (press):** scales to 0.98; ghost → `{colors.bg-card2}`.
  - **disabled:** `opacity: 0.5` + `cursor: not-allowed`; no hover/glow; still announced to AT.
  - **error:** *n/a* — buttons carry no intrinsic error state (submit errors surface on fields).

#### `{components.card}` / `{components.card-hover}` / `{components.row-card}` — cards & rows

- **Responsive contract:** full-width within its band at every breakpoint; interior text follows R-WRAP (no truncation). Use 16 px body padding and increase horizontal padding to 20 px from the small breakpoint.
- **State contract:**
  - **Default** uses the card surface and a 1 px border.
  - **Hover** on clickable cards emphasizes the border with a small shadow.
  - **focus (clickable only):** per R-FOCUS.
  - **active (clickable only):** border holds at `{colors.border-strong}`; no additional transform.
  - **disabled:** *n/a* — non-interactive cards have no disabled state; a disabled clickable card falls back to the button disabled contract.
  - **error:** *n/a* — error is expressed by the content inside (e.g. `{components.empty-state}` load-error), not the card shell.

#### KPI strip / `{components.kpi-strip}` — page-opening counters

- **Responsive contract:**
  - **Mobile < 640 & Small 640–767:** 2-up grid (`grid-cols-2`).
  - **Tablet 768–1023:** 2-up grid retained; cells full-width of their column.
  - **Desktop 1024–1279 & Wide ≥ 1280:** 4-up grid with 24px horizontal padding and tabular values. Allow extra width for the latest timestamp.
- **State contract:**
  - **default:** Dark summary surface with hairline dividers and optional inline icons.
  - **hover:** Interactive captions brighten and the arrow shifts slightly.
  - **focus:** per R-FOCUS when the cell is interactive; *n/a* for display-only cells.
  - **active:** *n/a* unless linked, then follows the clickable-card active contract.
  - **disabled:** *n/a*.
  - **error:** *n/a* — a metric with no value renders the missing-value placeholder inside the cell (see [Metric Display Contract](#metrics)), not a cell error state.

#### `{components.tabs}` — pill-container tabs

- **Responsive contract:** segmented pill row at `md+`; below `md` the row wraps (or scrolls its own container, never the page) per R-WRAP so every tab label stays legible. Tab labels never truncate.
- **State contract:**
  - **Inactive** segments have muted text on an inset track.
  - **Hover** emphasizes the label.
  - **focus:** the single active tab holds `tabindex=0`; arrow keys move focus with wrap-around; per R-FOCUS.
  - **Selected** tabs have violet text on the card surface. Exactly one tab has `aria-selected=true` and a visible panel.
  - **disabled:** disabled tab renders at `opacity: 0.5`, `aria-disabled=true`, skipped by roving navigation.
  - **error (orphan item):** a tab with no matching `tabpanel` reference is **not rendered** and an error is surfaced.

#### `{components.table}` — sortable data table

- **Responsive contract:**
  - **Mobile < 640 & Small 640–767:** the Evaluation-History surface presents the **card layout** (field-per-line, R-WRAP, no truncation); a raw table, where shown, is wrapped in `overflow-x-auto` so all columns are preserved (horizontal scroll inside the card shell, never at the page level).
  - **Tablet 768–1023:** table with `overflow-x-auto`; all columns retained rather than dropped.
  - **Desktop 1024–1279 & Wide ≥ 1280:** full table with the fixed, ordered columns `model · dataset · time · samples · score · status`. Header text uses `{typography.table-xs}` at 12 px and is never shrunk below the floor.
- **State contract:**
  - **Default** headers use sentence case and muted text. A 1 px hairline separates rows.
  - **hover:** sortable header lifts to `{colors.text}`; clickable row fills `{colors.bg-card2}`.
  - **focus:** sortable header / row focusable, per R-FOCUS.
  - **active (sorted column):** header turns `{colors.accent}` with a `ChevronUp/Down` direction indicator.
  - **disabled:** *n/a* — columns are always sortable/among the fixed set.
  - **error / empty:** centered dimmed "No data" cell (or the `{components.empty-state}` surface when the whole view is empty).

#### `{components.input}` / `{components.select}` / `Field_Primitive` — inputs & forms

- **Responsive contract:** label/value pairs are two-column at `md+` (`grid-cols-1 md:grid-cols-2`) and single-column below `md`; label and helper text follow R-WRAP. Inputs are full-width of their column at every breakpoint.
- **State contract:**
  - **Default** fields use `--field`, `--border-md` and a programmatically associated label.
  - **hover:** border → `{colors.border-md}`.
  - **focus:** border → `{colors.accent}` + 1-px `{colors.accent-dim}` ring (soft halo); per R-FOCUS.
  - **active:** same as focus while editing.
  - **disabled:** `opacity: 0.5`, `cursor: not-allowed`, `aria-disabled`; still exposes its accessible name.
  - **error:** border + ring swap to the danger family, `aria-invalid=true`, `aria-describedby` points at a 12 px `{colors.danger}` helper line; the message is announced via a polite live region within 1 s and receives focus first among invalid fields on submit.

#### `{components.empty-state}` — actionable empty states

- **Responsive contract:** vertically-centered stack, full-width of its band at every breakpoint; the 64 × 64 icon tile and the two message lines wrap per R-WRAP and never truncate. Recovery-action buttons stack below `md` and sit inline at `md+`.
- **State contract:**
  - **default:** icon tile (`{colors.accent}` welcome / `{colors.text-dim}` empty) + title + hint; renders within 300 ms of a completed zero-record load, with reason-specific text for `no-data` / `load-error` / `no-match`.
  - **hover / focus / active:** carried by the 1–3 embedded recovery-action buttons per the `{components.button}` contract (each a `Pointer_Target` ≥ 44 × 44 on touch, R-TOUCH); every action has a non-empty `navigateTo`.
  - **disabled:** *n/a* — recovery actions are always actionable.
  - **error:** the `load-error` reason **is** this component's error presentation (distinct copy + retry action); it does not render a blank region.

#### `{components.eval-run-card}` — eval timeline run row

- **Responsive contract:** single full-width column at every breakpoint (the timeline is already a vertical list). At 390 px all metadata fields (model, dataset, time, samples, score, status, per-benchmark score chips) stay visible and wrap per R-WRAP — no ellipsis, no horizontal scroll. The score-chip row wraps onto multiple lines rather than clipping.
- **State contract:**
  - **default:** `{colors.bg-card}`, 1-px `{colors.border}`; bold model name + score badge; mono timestamp + wrapped `{components.score-chip}` set.
  - **hover:** border tint → `{colors.border-md}` only (no lift, calm for dense lists).
  - **focus:** per R-FOCUS (the row is a button).
  - **active (press):** border holds at `{colors.border-md}`; navigates to detail.
  - **disabled:** *n/a*.
  - **error:** *n/a* — a run with missing values shows placeholders/`N/A` per the metric contract, not a card error state.

#### `{components.score-chip}` / `{components.badge}` / `{components.filter-chip}` — chips & pills

- **Responsive contract:** chips are meant to **wrap** — a chip row flows onto multiple lines with an 8-px gap at every breakpoint and never truncates or horizontally scrolls (R-WRAP). Chip content (`"benchmark-name 87.3"`) is `tabular-nums` mono and stays whole.
- **State contract:**
  - **default:** `{components.score-chip}` outline (transparent bg + 1-px `scoreColor` border + `scoreColor` text); `{components.badge}` uses an 8–10 % alpha bg + saturated fg. Both meet R-CONTRAST for the essential value.
  - **hover:** `{components.filter-chip}` reveals its dismiss control; score/badge pills are static.
  - **focus:** `{components.filter-chip}` dismiss control and any interactive chip follow R-FOCUS and R-TOUCH (≥ 44 × 44 hit area on touch).
  - **active:** dismiss removes the chip; static chips have no active state.
  - **disabled:** *n/a*.
  - **error:** *n/a*.

#### `ex-compare-column` / `{components.card}` (compare) — compare-view model column

- **Responsive contract:**
  - **Mobile < 640 & Small 640–767:** columns stack vertically (one model per full-width block); display label and metric rows wrap per R-WRAP.
  - **Tablet 768–1023:** 2 columns side-by-side.
  - **Desktop 1024–1279 & Wide ≥ 1280:** 2–3 columns side-by-side; beyond 3 models the view collapses into a numbered legend rather than inventing a 4th slot color.
- **State contract:**
  - **default:** header carries the model+dataset display label and one of the `{compare.0..2}` slot accents (`dot` / `border` / `bg-header`).
  - **hover:** column header/row tint strengthens via the slot's `bg-hl` where interactive.
  - **focus:** compare-selection controls follow R-FOCUS and R-TOUCH.
  - **active (selected for compare):** slot accent applied; selection persists across sort/filter and is reflected in the sticky selection tray count.
  - **disabled (incompatible):** score-comparison selection is unbounded; prediction comparison accepts up to `MAX_COMPARE_SLOTS = 3` runs. An incompatible run shows its incompatibility reason and retains existing selection.
  - **error:** incompatibility reason text is the error presentation; it does not drop the selection.

### Benchmark views

- Share the search, category and tag selection across Browse and Cost estimate. Show tag search on demand. Keep descriptions and scale visible in cards and offer the full metadata in details.
- Give the total price the highest emphasis, followed by token counts and samples. The dark summary uses labeled input, output and judge costs in both themes. Keep a compact total visible when scrolling past the summary.
- Keep common settings on one row when space allows. The table supports inline output edits and per-benchmark details. At 1280 × 720, aim for six complete rows with default settings. On narrow screens, stack samples and token totals under the benchmark and price.
- Show which items are selected even after filtering. The task action opens the editable draft without submitting it.

### Examples (illustrative)

> These `ex-*` surfaces mirror the brand-native primitives for downstream consumers (kits, mockups, Stitch generation). Each references existing components so a re-skin re-skins all surfaces consistently.

**`ex-metric-tile`** — Dashboard KPI cell with a caption and tabular value on the summary surface.
- Properties: `backgroundColor`, `iconTint`, `rounded`, `padding`, `valueTypography`, `labelTypography`.

**`ex-eval-run-row`** — A row in the eval timeline. Re-uses `{components.eval-run-card}` chrome.
- Properties: `backgroundColor`, `borderColor`, `rounded`, `padding`, `scoreColor`, `chipColor`.

**`ex-score-chip`** — Dynamic HSL score pill. Re-uses `{components.score-chip}`.
- Properties: `score (0-1)`, `label`, computed `bg` and `fg` via `scoreColor`.

**`ex-model-group-header`** — Collapsible header for the grouped-by-model dashboard view. Re-uses `{components.row-card}` chrome with a chevron, model name, run-count, and best-score callout.
- Properties: `backgroundColor`, `borderColor`, `rounded`, `expanded`.

**`ex-leaderboard-row`** — A row in a benchmark leaderboard. Re-uses `{components.table}` row chrome.
- Properties: `rowBackground`, `borderColor`, `cellTypography`, `scoreChip`.

**`ex-chat-bubble-user`** / **`ex-chat-bubble-bot`** / **`ex-chat-bubble-tool`** — Three of the five chat-bubble roles. Re-use `{components.chat-bubble}` with the role's token family.
- Properties: `backgroundColor`, `borderColor`, `iconBackground`, `color`, `rounded`, `padding`.

**`ex-empty-state-card`** — No-data state. Re-uses `{components.empty-state}` inside a `{components.card}` shell.
- Properties: `backgroundColor`, `iconColor`, `messageTypography`.

**`ex-skeleton-row`** — Loading state for a table or list row.
- Properties: `backgroundColor`, `pulseAnimation` (`skeletonPulse`, 1.5 s).

**`ex-form-field`** — Label + input + optional error helper. Re-uses `{components.label}` + `{components.input}`.
- Properties: `labelTypography`, `inputBackground`, `borderColor`, `focusRingColor`, `errorState`.

**`ex-compare-column`** — A model column in the compare view, using one of the three `{compare.0..2}` slot colors.
- Properties: `dotColor`, `borderColor`, `headerBackground`.

## Metric Display Contract {#metrics}

> **Addressable section — `metrics`.** How raw metric values become on-screen text. Display form is decided by a metric's `MetricDisplaySpec` metadata — never by inspecting the numeric magnitude — so the same value renders consistently across list, detail, compare, and export surfaces. The contract below is implemented by `src/domain/metric/MetricDisplaySpec.ts` and `src/domain/metric/metricFormat.ts`.

### Display Rules

- **Spec-driven, not value-driven.** `resolveSpec(key, registry)` returns the metric's spec (or `DEFAULT_METRIC_SPEC` with `isFallback = true`). The spec's `kind` — not the value — selects the presentation. A raw value greater than `1` never triggers percentage formatting.
- **Bounded ratio → percentage.** A `bounded-ratio` metric (domain `0–1`) renders as a percentage to `percentPrecision` decimals using round-half-up, and preserves a 4-decimal raw value alongside it. `bounded` metrics (domain `0–100`) display on their native scale.
- **Unbounded / native → raw with unit.** Unbounded or native-unit metrics keep their unit and render at `rawPrecision`; they are never converted to a percentage.
- **Missing vs. legitimate zero.** A missing value renders `MISSING_PLACEHOLDER` and sets `isMissing = true`; a real `0` renders as a formatted zero. The two are always distinguishable.
- **Undefined spec fallback.** When no spec is registered for a key, the value renders as a 4-decimal raw number with `isSpecUndefined = true`, and the implementation-level metric name is hidden behind a localized `labelKey`.
- **Rounding.** All decimal rounding uses `roundHalfUp(value, precision)` so `.5` cases round up deterministically across every surface.

### Threshold Semantics

- **Prediction threshold is a view-only filter.** A per-view threshold only annotates or filters rows (`Below filter` / `Above filter`); it never participates in pass/fail and never affects other views.
- **Native outcome is independent.** A benchmark's native `outcome` (pass/fail) is derived and displayed independently of any prediction threshold.

## Decision Records {#decisions}

> **Addressable section — `decisions`.** The load-bearing decisions behind this system, captured so future changes understand what is intentional versus incidental. Each decision is normative; the *Do's and Don'ts* that follow are the enforceable expression of these decisions.

### D1 — Dual-theme parity, not translation

Both themes share dimensions, hierarchy and scoring semantics. Verify text, focus and action colors on each canvas.

### D2 — Solid-hex hairlines on the light theme

Solid slate dividers keep boundaries predictable on both plain and tinted backgrounds.

### D3 — Dynamic HSL score gradient is a brand asset

Scores map to `hsl(score × 120, 70%, 45%)` (red → yellow → green), computed inline and never stored as a static palette. Per-theme legibility is tuned only through CSS vars (`--score-fg-s`, `--score-fg-l`, `--score-bg-a-mul`); the formula itself is not re-skinned into buckets and gains no fourth hue.

### D4 — System font stack, no web font

The brand loads no `@font-face`; cross-platform `system-ui` / `ui-monospace` stacks resolve to each OS's native face. This is deliberate — it reads as "native developer tool," and the trade-off is per-OS rendering variance.

### D5 — Token single source of truth and drift governance

Token values live once in `evalscope/web/src/index.css`. Run `npm run design:tokens` after changing shared runtime tokens; `scripts/drift/tokenDrift.ts` verifies that this document's frontmatter was generated from the current CSS values.

### D6 — Additive, reversible migration

Refactors preserve raw values, keep chart data-table fallbacks, and retain old components until visual-regression parity is proven. Web API response contracts are not duplicated during migration: backend Pydantic models are the single source of truth, and the frontend consumes generated TypeScript types.

### Do's and Don'ts

#### Do

- Use the violet fill for primary actions and the foreground violet for navigation, focus and active labels.
- Use `{rounded.sm}` 8 px for buttons / inputs / tabs, `{rounded.md}` 12 px for cards, `{rounded.full}` only for badges / chips / score pills. Each shape signals its category.
- Use sentence case for form and table labels. Reserve uppercase tracking for short section eyebrows.
- Use `{typography.caption-mono}` + `tabular-nums` for any numeric column — scores, timestamps, percentages. Treat numbers as data, not prose.
- Compute score colors with `hsl(score × 120, 70%, 45%)` and use the same formula for foreground and a translucent background. The dynamic chip is the product's emotional signal.
- Define dark and light values together. Use the shared panel and field tokens consistently.
- Animate page transitions with `fadeInUp` (12 px translate + opacity, 400 ms ease-out) and stagger children at 60 ms. The motion is subtle — don't lengthen it.
- Persist the `data-theme` to `localStorage` and apply it pre-paint in `index.html` to avoid FOUC. Tokens are theme-agnostic by name; values flip.

#### Don't

- Don't introduce a 6th brand hue or a 4th compare-slot color. The palette is closed at violet + emerald + amber + red + slate (plus the dynamic HSL score). New accents flatten the voice.
- Don't render headlines or column names in all caps.
- Don't promote the sans to `font-extrabold` / `font-black`. The display weight ceiling is **700**.
- Don't put essential text in the dim color or use a drop shadow as the sole boundary of a control.
- Don't apply `{gradients.brand}` to body text or table cells. Gradient-text is for hero / wordmark moments only.
- Standalone actions and conversion CTAs use `{components.button}` variants; do not re-derive their press, focus, or disabled behavior with a one-off `bg-[var(--accent)]`. Component-internal controls with a distinct semantic contract (tabs, segmented selectors, list rows, score chips) may compose token classes directly, but their states belong in that component's contract and tests.
- Prefer token-backed Tailwind classes or `formStyles` for static surfaces. Inline styles are reserved for values that are genuinely computed at runtime (for example score colors, chart series colors, progress widths, and measured geometry); they must still resolve through documented tokens/formulas where applicable.
- Don't pair `{rounded.full}` pill shapes with `{rounded.md}` cards as siblings inside the same control group — pills are for *data*, sm/md radii are for *interactive containers*. Mixing them on the same row breaks the shape grammar.
- Don't ignore `prefers-color-scheme` on first visit. If the user has never toggled, fall back to the OS preference before defaulting to dark.
- Don't widen `{spacing.xl}` (20 px) section gaps past `{spacing.2xl}` (24 px). The product is information-dense by design; extra whitespace makes the dashboard feel half-empty rather than airy.
