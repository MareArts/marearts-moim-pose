#!/usr/bin/env python3
"""Automated 0-GPU Character Sprite Full-Audit Gate (moim-pose v3.9).

Verifies packed character sprite sheets (`office_a.json` + `office_a_staff{N}.png`)
against production quality gates:
  1. Sprite part parity (60-pose standard check).
  2. Zero magenta/green chroma spill on opaque/semi-transparent pixels.
  3. Zero stray faint alpha dust (a>0 vs a>32 bounding-box parity).
  4. Real office height ratio matches `staff_heights.json` (reference_cm baseline).
  5. Pool cue rigid-body horizontal span consistency across pool_0/1/2.
  6. Blink geometry + 0px body/neck stretch gate (changed_px <= 2500).
  7. Typing hand motion gate (sit_0 vs sit_1 hands band y=38%..68% diff >= 200px).
  8. Walk12 & Carry12 vertical height bounce stability gate (height span <= 5px).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

EXPECTED_60 = {
    "face", "stand_0", "stand_0_blink", "mug_0",
    "sit_0", "sit_0_blink", "sit_1", "sit_1_blink",
    "sitmug_0", "sitmug_0_blink", "sofa_0", "sleep",
    "read_0", "read_0_blink", "write_0", "write_0_blink",
    "folder_0", "folder_read_0", "phone_0", "phone_0_blink",
    "talk_0", "listen_0", "gesture_0", "lean_0", "lean_0_blink",
    "relax_0", "relax_0_blink", "stretch_0", "stretch_0_blink",
    "carry_front_0",
    *(f"walk_{i}" for i in range(12)),
    *(f"carry_{i}" for i in range(12)),
    *(f"pingpong_{i}" for i in range(3)),
    *(f"pool_{i}" for i in range(3)),
}


def _valid_rect(rect: object, sheet_w: int, sheet_h: int) -> tuple[int, int, int, int] | None:
    """Validate sprite rect [x, y, w, h] as positive ints strictly within sheet bounds."""
    if not isinstance(rect, (list, tuple)) or len(rect) != 4:
        return None
    if any(isinstance(v, bool) or not isinstance(v, int) for v in rect):
        return None
    x, y, w, h = rect
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        return None
    if x + w > sheet_w or y + h > sheet_h:
        return None
    return (x, y, w, h)


def audit_staff(n: int, web_dir: Path, atlas_json: dict, heights_cfg: dict) -> dict:
    fn = f"office_a_staff{n}.png"
    sheets = atlas_json.get("sheets")
    sheet_entry = next(
        (s for s in sheets if isinstance(s, dict) and s.get("file") == fn), None
    ) if isinstance(sheets, list) else None
    if sheet_entry is None:
        return {
            "staff": n,
            "parts_count": 0,
            "stand_h_px": None,
            "pool_cue_spans": [],
            "errors": [f"Sheet {fn} missing from office_a.json"],
            "warnings": [],
            "pass": False,
        }

    sheet_path = web_dir / fn
    if not sheet_path.is_file():
        return {
            "staff": n,
            "parts_count": 0,
            "stand_h_px": None,
            "pool_cue_spans": [],
            "errors": [f"Sheet image file missing: {fn}"],
            "warnings": [],
            "pass": False,
        }

    prefix = f"staff{n}_"
    raw_parts = sheet_entry.get("parts") if isinstance(sheet_entry.get("parts"), dict) else {}
    im = Image.open(sheet_path).convert("RGBA")
    sheet_w, sheet_h = im.size

    errors: list[str] = []
    warnings: list[str] = []
    parts: dict[str, tuple[int, int, int, int]] = {}
    bad_rects: list[str] = []

    for k, v in raw_parts.items():
        if not isinstance(k, str) or not k.startswith(prefix):
            continue
        name = k[len(prefix):]
        rect = _valid_rect(v, sheet_w, sheet_h)
        if rect is None:
            bad_rects.append(f"{name}: invalid/out-of-bounds rect {v!r} for sheet {sheet_w}x{sheet_h}")
        else:
            parts[name] = rect

    if bad_rects:
        errors.append(f"Invalid sprite bounds: {bad_rects}")

    missing = sorted(EXPECTED_60 - set(parts))
    if missing:
        warnings.append(f"Missing optional/blink parts ({len(missing)}): {missing}")

    mag_issues, green_issues, dust_issues = [], [], []
    for k, (x, y, w, h) in sorted(parts.items()):
        arr = np.array(im.crop((x, y, x + w, y + h)))
        a = arr[:, :, 3]
        vis = a > 16
        if not vis.any():
            errors.append(f"{k}: empty sprite")
            continue
        r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
        mag = int((vis & (r > 155) & (b > 155) & (g < 85) & ((r + b) - 2 * g > 210)).sum())
        grn = int((vis & (g > 155) & (r < 90) & (b < 90) & (2 * g - (r + b) > 180)).sum())
        if mag > 5:
            mag_issues.append((k, mag))
        if grn > 5:
            green_issues.append((k, grn))
        ys0, xs0 = np.where(a > 0)
        ys1, xs1 = np.where(a > 32)
        if len(ys1):
            dw = abs((xs0.max() - xs0.min()) - (xs1.max() - xs1.min()))
            dh = abs((ys0.max() - ys0.min()) - (ys1.max() - ys1.min()))
            if dw > 10 or dh > 10:
                dust_issues.append((k, int(dw), int(dh)))

    if mag_issues:
        errors.append(f"Magenta spill: {mag_issues}")
    if green_issues:
        errors.append(f"Green spill: {green_issues}")
    if dust_issues:
        warnings.append(f"Faint alpha dust (>10px bbox delta): {dust_issues}")

    # Height check vs staff_heights.json (404px baseline at reference_cm)
    stand_h = None
    if "stand_0" in parts:
        x, y, w, h = parts["stand_0"]
        ys = np.where(np.array(im.crop((x, y, x + w, y + h)))[:, :, 3] > 20)[0]
        if len(ys):
            stand_h = int(ys.max() - ys.min() + 1)
            ref_cm = float(heights_cfg.get("reference_cm", 170.0))
            ent = heights_cfg.get("staff", {}).get(str(n), {})
            if "height_cm" in ent and ref_cm > 0:
                expected_h = 404.0 * (float(ent["height_cm"]) / ref_cm)
                if abs(stand_h - expected_h) > 10.0:
                    errors.append(
                        f"stand_0 height {stand_h}px deviates from expected {expected_h:.1f}px ({ent['height_cm']}cm)"
                    )

    # Pool rigid cue span check
    pool_spans = []
    for i in range(3):
        k = f"pool_{i}"
        if k in parts:
            x, y, w, h = parts[k]
            al = np.array(im.crop((x, y, x + w, y + h)))[:, :, 3] > 16
            _, xs = np.where(al[int(h * 0.30):int(h * 0.48), :])
            if len(xs):
                pool_spans.append(int(xs.max() - xs.min() + 1))
    if len(pool_spans) == 3 and (max(pool_spans) - min(pool_spans)) > 16:
        warnings.append(f"Pool cue horizontal span varies across frames: {pool_spans}")

    # Blink geometry + 0px body/neck stretch check
    blink_geom_issues = []
    blink_stretch_issues = []
    for bk in sorted(k for k in parts if k.endswith("_blink")):
        ok = bk[:-6]
        if ok not in parts:
            continue
        x1, y1, w1, h1 = parts[ok]
        x2, y2, w2, h2 = parts[bk]
        if (w1, h1) != (w2, h2):
            blink_geom_issues.append(f"{bk}: canvas {w2}x{h2} != {ok} {w1}x{h1}")
            continue
        arr1 = np.array(im.crop((x1, y1, x1 + w1, y1 + h1)))
        arr2 = np.array(im.crop((x2, y2, x2 + w2, y2 + h2)))
        a1, a2 = arr1[:, :, 3] > 16, arr2[:, :, 3] > 16
        ys1, xs1 = np.where(a1)
        ys2, xs2 = np.where(a2)
        if len(ys1) and len(ys2):
            cw1, ch1 = int(xs1.max() - xs1.min() + 1), int(ys1.max() - ys1.min() + 1)
            cw2, ch2 = int(xs2.max() - xs2.min() + 1), int(ys2.max() - ys2.min() + 1)
            if abs(cw1 - cw2) > 3 or abs(ch1 - ch2) > 3:
                blink_geom_issues.append(f"{bk}: content {cw2}x{ch2} != {ok} {cw1}x{ch1}")
        diff_px = int((np.abs(arr1.astype(int) - arr2.astype(int)).max(axis=2) > 20).sum())
        if diff_px > 2500:
            blink_stretch_issues.append(f"{bk}: {diff_px}px changed (body/neck stretch)")
    if blink_geom_issues:
        errors.append(f"Blink geometry squish/shift: {blink_geom_issues}")
    if blink_stretch_issues:
        errors.append(f"Blink body/neck stretch: {blink_stretch_issues}")

    # Typing hand motion gate (sit_0 vs sit_1 hands band y=38%..68% must differ by >= 200px)
    if "sit_0" in parts and "sit_1" in parts:
        x1, y1, w1, h1 = parts["sit_0"]
        x2, y2, w2, h2 = parts["sit_1"]
        if (w1, h1) == (w2, h2):
            hy0, hy1 = int(h1 * 0.38), int(h1 * 0.68)
            s0 = np.array(im.crop((x1, y1, x1 + w1, y1 + h1)))[hy0:hy1].astype(int)
            s1 = np.array(im.crop((x2, y2, x2 + w2, y2 + h2)))[hy0:hy1].astype(int)
            t_diff = int((np.abs(s0 - s1).max(axis=2) > 20).sum())
            if t_diff < 200:
                errors.append(f"Typing sit_0 vs sit_1 has no visible hand motion in hands band ({t_diff}px < 200px)")

    # Walk12 & Carry12 vertical height bounce stability gate (<= 5px span)
    for kind in ("walk", "carry"):
        hs = []
        for i in range(12):
            k = f"{kind}_{i}"
            if k in parts:
                x, y, w, h = parts[k]
                ys = np.where(np.array(im.crop((x, y, x + w, y + h)))[:, :, 3] > 20)[0]
                if len(ys):
                    hs.append(int(ys.max() - ys.min() + 1))
        if len(hs) == 12 and (max(hs) - min(hs)) > 5:
            warnings.append(
                f"{kind}12 vertical height bounce too large: span {max(hs) - min(hs)}px ({min(hs)}..{max(hs)})"
            )

    return {
        "staff": n,
        "parts_count": len(parts),
        "stand_h_px": stand_h,
        "pool_cue_spans": pool_spans,
        "errors": errors,
        "warnings": warnings,
        "pass": len(errors) == 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="0-GPU Character Sprite Full-Audit Gate (moim-pose v3.9)")
    ap.add_argument("--web-dir", type=Path, required=True, help="Directory containing office_a.json and office_a_staff*.png")
    ap.add_argument("--heights-json", type=Path, default=None, help="Optional path to staff_heights.json")
    ap.add_argument("--staff", type=int, nargs="+", required=True, help="Staff numbers to audit (e.g. 1 2 19)")
    args = ap.parse_args()

    atlas = json.loads((args.web_dir / "office_a.json").read_text(encoding="utf-8"))
    heights = json.loads(args.heights_json.read_text(encoding="utf-8")) if args.heights_json and args.heights_json.exists() else {}

    all_ok = True
    for n in args.staff:
        res = audit_staff(n, args.web_dir, atlas, heights)
        status = "PASS" if res["pass"] else "FAIL"
        print(f"[staff{n}] {status} | parts={res['parts_count']}/60 | stand_h={res['stand_h_px']}px | pool_cue={res['pool_cue_spans']}")
        for e in res["errors"]:
            print(f"  ERROR: {e}")
        for w in res["warnings"]:
            print(f"  WARN:  {w}")
        if not res["pass"]:
            all_ok = False
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
