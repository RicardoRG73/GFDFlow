---
author: Ricardo
branch: logo
status: in-progress
---
# gnu-gplv3-license

## Intent
Switch GFDFlow's software license from MIT to **GNU General Public License v3.0 (GPL-3.0)** across `LICENSE`, `pyproject.toml`, and `README.md`, while preserving the UMSNH and authors copyright attribution in `README.md`.

## Scope
- **In:**
  - `LICENSE`: verbatim official FSF GNU GPLv3 text from `https://www.gnu.org/licenses/gpl-3.0.txt`
  - `pyproject.toml`: OSI Trove classifier updated to `License :: OSI Approved :: GNU General Public License v3 (GPLv3)`
  - `README.md`: GPLv3 badge and `## License` section with original authors and UMSNH copyright attribution
- **Out:**
  - Source file license headers under `src/` or `tests/`
  - Automatic git commits or remote pushes

## Checklist
- [x] Replace `LICENSE` with verbatim GNU GPLv3 text — header confirms `GNU GENERAL PUBLIC LICENSE` / `Version 3, 29 June 2007` and includes `END OF TERMS AND CONDITIONS`
- [x] Update `pyproject.toml` classifier — valid TOML parsed by `tomllib` with GPLv3 classifier
- [x] Update `README.md` badge and `## License` section — preserves UMSNH/authors copyright notice and contains zero `MIT` references
- [x] Verify zero `MIT` references remain across `LICENSE`, `pyproject.toml`, and `README.md`, and confirm `git status -sb` on branch `logo`

## Evidence
- `LICENSE`: downloaded verbatim from `https://www.gnu.org/licenses/gpl-3.0.txt` (`35149` bytes, `674` lines); `header_ok=True` (`GNU GENERAL PUBLIC LICENSE`, `Version 3, 29 June 2007`), `footer_ok=True` (`END OF TERMS AND CONDITIONS`).
- `pyproject.toml`: parsed cleanly via Python `tomllib`; `classifiers` includes `'License :: OSI Approved :: GNU General Public License v3 (GPLv3)'`.
- Regex `\bMIT\b` (case-insensitive) across `LICENSE`, `pyproject.toml`, and `README.md`: `0` matches in all three files.
- `git status -sb -u` on branch `logo`: `M LICENSE`, `M README.md`, `M pyproject.toml`, `?? 02-DOCS/wiki/ftd/gnu-gplv3-license.md`.

## Next
Review the license changes and commit them on branch `logo` when ready.
