# moim-pose v3.9 Production Rules

## 1. Zero Inpaint & Zero Pixel-Patching
- Never repair faces, eyes, mouths, hair, or collars via inpainting or manual cutout/paste compositing.
- Always generate or regenerate poses cleanly from scratch from the pure `#FF00FF` magenta chromakey master reference at standalone high resolution.

## 2. Expression Balance (Calm Closed-Mouth Default)
- Default idle and work poses (`stand`, `sit_0/1`, `sitmug`, `read`, `write`, `phone`, `mug`, `listen`, `folder`, `folder_read`, `carry_front`, `face`, and blink twins) use a calm, composed closed-mouth expression without open-teeth grins.
- Expressive or lounge poses (`talk`, `gesture`, `stretch`, `lean`, `relax`, `pingpong`) may use a natural warm smile.

## 3. Seated Direction Consistency
- Seated 3/4 poses (`sit_0`, `sit_1`, `sitmug`, `lean`, `read`, `write`, `relax`) should share one consistent leaning direction (backrest on the right, or centered front-facing) across the entire character sheet.

## 4. Typing Animation & Blink Alignment
- Preserve genuinely drawn `sit_0`/`sit_1` hand motion whenever both frames contain the keyboard (`fg_ratio >= 0.92`) and differ in the hands band (`>= 120px`).
- Blink frames must match the open-eye frame's exact canvas and body geometry (`<= 2500px` changed, eye band only, zero neck/body stretch).

## 5. Walk / Carry Vertical Stability & Character Walk Speed
- Keep `walk12` and `carry12` vertical height span within `<= 2px` (feet anchored) to avoid vertical bobbing.
- Assign subtle per-character walking speed multipliers (e.g., `0.93x`–`1.06x`) for natural motion variety.
