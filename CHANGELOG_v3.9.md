# Changelog — moim-pose v3.9

- **Zero-inpaint chromakey master workflow**: codified standalone pure `#FF00FF` chromakey pose generation rules in `V39_PRODUCTION_RULES.md`.
- **Typing hand motion gate (`audit_character_60.py`)**: compares `sit_0` vs `sit_1` specifically in the hands band (`y = 38%..68%`) and fails if `< 200px` differ.
- **Blink body/neck stretch gate (`audit_character_60.py`)**: fails if a `_blink` frame modifies `> 2500px` or shifts/squishes body geometry.
- **Walk12 / Carry12 vertical bounce gate (`audit_character_60.py`)**: warns if vertical height span across the 12-frame loop exceeds `5px`.
- **Input hardening & CLI portability**: validates all atlas sprite rectangles as positive integers strictly within sheet bounds before cropping, handles missing sheets cleanly without `KeyError`, and uses explicit `--web-dir` / `--heights-json` CLI arguments.
