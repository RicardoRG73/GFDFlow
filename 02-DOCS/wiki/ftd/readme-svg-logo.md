---
author: Ricardo
branch: logo
status: in-progress
---
# readme-svg-logo

## Intent
Design and integrate a minimalist, professional SVG logo for **GFDFlow** (with light and dark theme variants) into `README.md`, visually representing the library's core concepts: meshless GFDM local support-node stars, multilayer material interfaces, and transport streamlines.

## Scope
- **In:**
  - `02-DOCS/assets/gfdflow-logo.svg` (light-background primary logo)
  - `02-DOCS/assets/gfdflow-logo-dark.svg` (dark-background variant for GitHub dark mode)
  - `README.md` hero integration using `<picture>` with `prefers-color-scheme` and `Project Structure` tree update
- **Out:**
  - Changes to Python source code under `src/` or `tests/`
  - Raster PNG/PDF exports or external font/URL dependencies

## Checklist
- [x] Create `02-DOCS/assets/gfdflow-logo.svg` — valid self-contained XML with `viewBox="0 0 348 104"`, centered `GFDFlow` wordmark (no subtitle), and no external URLs or scripts
- [x] Create `02-DOCS/assets/gfdflow-logo-dark.svg` — valid self-contained XML matching geometry with dark-mode contrast palette
- [x] Integrate `<picture>` hero header (`width="348"`) and update `Project Structure` in `README.md` — referenced SVG paths resolve on disk
- [x] Verify workspace cleanliness on branch `logo` via `git status -sb`

## Evidence
- `xml.etree.ElementTree.parse` validated both SVGs as well-formed XML (`viewBox="0 0 348 104"`), with `has_subtitle=False`, `non_xmlns_urls=[]`, and `has_script=False`:
  - `02-DOCS/assets/gfdflow-logo.svg`: `2749` bytes.
  - `02-DOCS/assets/gfdflow-logo-dark.svg`: `2756` bytes.
- `README.md` `<picture>` references (`02-DOCS/assets/gfdflow-logo-dark.svg` and `02-DOCS/assets/gfdflow-logo.svg`) verified on disk (`True` for all 3 `srcset`/`src` attributes) with `width="348"`.
- `git status -sb` on branch `logo` reports only `M README.md`, `?? 02-DOCS/assets/`, and `?? 02-DOCS/wiki/ftd/readme-svg-logo.md`.

## Next
Review the rendered logo in `README.md` and commit the changes on branch `logo` when ready.
