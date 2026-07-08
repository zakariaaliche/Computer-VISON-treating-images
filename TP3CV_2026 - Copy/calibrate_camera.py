#!/usr/bin/env python
"""
Camera calibration using checkerboard images in this folder and measures.txt (ex1).
Measures are loaded per photo; 3D corner coordinates stay in the board frame (OpenCV
convention). Pose deltas in the file are stored alongside each view for your report.
"""

import glob
import os
import re
from datetime import datetime

import cv2
import numpy as np

# Inner corners: (columns, rows) = (horizontal inner corners, vertical inner corners).
# Order = try first until one image locks; calibrate.py used 7×9. Edit if your grid differs.
PATTERN_CANDIDATES = [(7, 9), (9, 6)]

# Downscale longest side for detection only (full image used for SubPix + calibration).
FIND_MAX_SIDE = 1600

# Live OpenCV window per image (press a key to advance). False = only save files.
SHOW_LIVE_PREVIEWS = False

# Save annotated images (corners + text) under camera_params/previews/
SAVE_PREVIEW_IMAGES = True

# Skip known non-photo files picked up by glob (lowercase basename).
SKIP_BASENAMES = frozenset(
    {"subpixels.png", "undistorted_result.png", "undistorted.png"}
)

# Real square size (meters). Change to match your printed board (e.g. 0.025 for 25 mm).
SQUARE_SIZE_M = 1.0

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MEASURES_FILE = os.path.join(SCRIPT_DIR, "measures.txt")
OUT_DIR = os.path.join(SCRIPT_DIR, "camera_params")
PREVIEW_DIR = os.path.join(OUT_DIR, "previews")
REPORT_PATH = os.path.join(SCRIPT_DIR, "calibration_report.txt")

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def _tokens_with_cm(s):
    """Split tail of line into tokens; attach 'cm' to preceding number if present."""
    s = s.strip()
    parts = re.findall(r"-?\d+\.?\d*\s*cm?|-?\d+\.?\d*|cm", s, flags=re.IGNORECASE)
    merged = []
    i = 0
    while i < len(parts):
        p = parts[i].strip()
        low = p.lower()
        if low == "cm" and merged:
            merged[-1] = merged[-1] + " cm"
            i += 1
            continue
        if i + 1 < len(parts) and parts[i + 1].strip().lower() == "cm":
            merged.append(parts[i].strip() + " cm")
            i += 2
            continue
        merged.append(p)
        i += 1
    return merged


def _to_meters(token):
    """dy is in meters in measures.txt; dx/dz use cm when 'cm' appears."""
    t = token.strip().lower()
    if t.endswith("cm"):
        return float(t.replace("cm", "").strip()) / 100.0
    return float(t)


def load_measures(path):
    """Return list of dicts in file order (photo 1 .. N). dx,dz in cm in file; dy in m."""
    rows = []
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(\d+)\s+(.*)$", line)
        if not m:
            continue
        photo = int(m.group(1))
        toks = _tokens_with_cm(m.group(2))
        if len(toks) < 4:
            continue
        # Convention from measures.txt: Delta_x and Delta_z are cm (with or without suffix);
        # Delta_y is height in meters.
        def x_or_z_m(tok):
            if "cm" in tok.lower():
                return float(tok.lower().replace("cm", "").strip()) / 100.0
            return float(tok) / 100.0

        dx = x_or_z_m(toks[0])
        dy = _to_meters(toks[1])
        dz = x_or_z_m(toks[2])
        angle = float(toks[3])
        rows.append(
            {
                "photo": photo,
                "delta_x_m": dx,
                "delta_y_m": dy,
                "delta_z_m": dz,
                "angle_deg": angle,
            }
        )
    return rows


def make_objp(cols, rows):
    """3D points in board frame: Z=0 grid, X along columns, Y along rows (OpenCV order)."""
    n = cols * rows
    objp = np.zeros((1, n, 3), np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[0, :, :2] = grid * np.float32(SQUARE_SIZE_M)
    return objp


def list_calibration_images(root):
    """Case-insensitive dedupe: *.jpg and *.JPG on Windows list the same file twice."""
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        paths.extend(glob.glob(os.path.join(root, ext)))
        paths.extend(glob.glob(os.path.join(root, ext.upper())))
    seen = set()
    unique = []
    for p in sorted(paths):
        key = os.path.normcase(os.path.normpath(os.path.abspath(p)))
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def _resize_for_find(gray):
    h, w = gray.shape[:2]
    m = max(h, w)
    if m <= FIND_MAX_SIDE:
        return gray, 1.0
    scale = FIND_MAX_SIDE / float(m)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    small = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    return small, scale


def find_chessboard(gray_full, cols, rows):
    """
    FAST_CHECK + adaptive thresh on a downscaled image; corners returned in full-res coords.
    """
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        + cv2.CALIB_CB_NORMALIZE_IMAGE
        + cv2.CALIB_CB_FAST_CHECK
    )
    small, scale = _resize_for_find(gray_full)
    ret, corners = cv2.findChessboardCorners(small, (cols, rows), flags)
    if not ret or corners is None:
        return False, None
    if scale != 1.0:
        corners = corners.copy() * (1.0 / scale)
    return True, corners


def per_view_rms_px(objp, imgpts, rvec, tvec, mtx, dist):
    proj, _ = cv2.projectPoints(objp, rvec, tvec, mtx, dist)
    proj = proj.reshape(-1, 2)
    obs = imgpts.reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((obs - proj) ** 2, axis=1))))


def tvec_norm_m(tvec):
    return float(np.linalg.norm(tvec.reshape(-1)))


def build_preview_lines(label, idx, total, m, rms_px, rvec, tvec, cols, rows):
    lines = [
        f"View {idx + 1}/{total}  |  {label}",
        f"Pattern: {cols}x{rows} inner corners",
    ]
    if m:
        lines.append(
            f"Measure photo {m['photo']}: dx={m['delta_x_m']:.3f} dy={m['delta_y_m']:.3f} "
            f"dz={m['delta_z_m']:.3f} m  angle={m['angle_deg']:.0f} deg"
        )
    else:
        lines.append("No row in measures.txt for this index")
    lines.append(f"Reprojection RMS this view: {rms_px:.4f} px")
    lines.append(f"|rvec|={np.linalg.norm(rvec):.4f} rad  |t|={tvec_norm_m(tvec):.4f} (board units)")
    return lines


def draw_overlay(vis_bgr, lines, line_height=26, margin=12):
    y = margin + 22
    for line in lines:
        cv2.putText(
            vis_bgr,
            line,
            (margin, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis_bgr,
            line,
            (margin, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (220, 255, 220),
            1,
            cv2.LINE_AA,
        )
        y += line_height
    return vis_bgr


def write_report_text(
    path,
    when,
    pattern_cols,
    pattern_rows,
    square_m,
    img_size,
    ret_cal,
    mtx,
    dist,
    per_view,
    mean_rms,
):
    lines = []
    lines.append("Camera calibration report")
    lines.append("=" * 60)
    lines.append(f"Generated: {when}")
    lines.append(f"Image size (calibration): {img_size[0]} x {img_size[1]} px")
    lines.append(
        f"Checkerboard inner corners: {pattern_cols} (cols) x {pattern_rows} (rows)"
    )
    lines.append(f"Square size (object units): {square_m} m")
    lines.append("")
    lines.append("Global RMS reprojection (OpenCV calibrateCamera): " f"{ret_cal:.6f} px")
    lines.append(f"Mean per-view RMS reprojection: {mean_rms:.6f} px")
    if per_view:
        errs = [v["rms_px"] for v in per_view]
        lines.append(f"Std dev per-view RMS: {float(np.std(errs)):.6f} px")
    lines.append("")
    lines.append("Camera matrix K (intrinsics)")
    lines.append(np.array2string(mtx, precision=6, suppress_small=True))
    lines.append("")
    lines.append("Distortion coefficients (k1, k2, p1, p2, k3, ...)")
    lines.append(np.array2string(dist, precision=6, suppress_small=True))
    lines.append("")
    lines.append("Per-view details")
    lines.append("-" * 60)
    for v in per_view:
        lines.append(f"  [{v['index']}] {v['file']}")
        if v.get("measure"):
            mm = v["measure"]
            lines.append(
                f"      measures.txt photo {mm['photo']}: "
                f"dx={mm['delta_x_m']:.4f} dy={mm['delta_y_m']:.4f} dz={mm['delta_z_m']:.4f} m "
                f"angle={mm['angle_deg']:.1f} deg"
            )
        lines.append(f"      RMS reprojection: {v['rms_px']:.6f} px")
        lines.append(
            f"      rvec (rad): {np.array2string(v['rvec'].ravel(), precision=5, suppress_small=True)}"
        )
        lines.append(
            f"      tvec: {np.array2string(v['tvec'].ravel(), precision=5, suppress_small=True)}"
        )
        lines.append("")
    lines.append("End of report")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    measures = load_measures(MEASURES_FILE)
    images = list_calibration_images(SCRIPT_DIR)
    locked_cols, locked_rows = None, None
    objp_template = None

    objpoints = []
    imgpoints = []
    meta_per_view = []
    view_paths = []
    calib_hw = None

    print(f"Found {len(images)} image(s) (deduped), {len(measures)} measure row(s).")
    if len(images) != len(measures):
        print(
            "Tip: keep only your ~22 calibration photos here, or add calibration_images.txt "
            "(one filename per line, # comments ok) to fix order and pairing with measures.txt."
        )

    calib_list_path = os.path.join(SCRIPT_DIR, "calibration_images.txt")
    if os.path.isfile(calib_list_path):
        with open(calib_list_path, encoding="utf-8") as f:
            names = [
                ln.strip()
                for ln in f
                if ln.strip() and not ln.lstrip().startswith("#")
            ]
        by_base = {os.path.normcase(os.path.basename(p)): p for p in images}
        ordered = []
        for name in names:
            key = os.path.normcase(os.path.basename(name))
            if key in by_base:
                ordered.append(by_base[key])
            else:
                print(f"calibration_images.txt: not found in folder: {name}")
        images = ordered
        print(f"Using {len(images)} path(s) from calibration_images.txt")

    for i, fname in enumerate(images):
        base = os.path.basename(fname)
        if base.lower() in SKIP_BASENAMES:
            continue
        m = measures[i] if i < len(measures) else None
        img = cv2.imread(fname)
        if img is None:
            print(f"Skip (unreadable): {fname}")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        patterns_to_try = (
            [(locked_cols, locked_rows)]
            if locked_cols is not None
            else PATTERN_CANDIDATES
        )
        ret = False
        corners = None
        used_cols, used_rows = locked_cols, locked_rows
        for cols, rows in patterns_to_try:
            ret, corners = find_chessboard(gray, cols, rows)
            if ret:
                used_cols, used_rows = cols, rows
                break

        if not ret:
            print(f"No board: {os.path.basename(fname)}")
            continue

        if locked_cols is None:
            locked_cols, locked_rows = used_cols, used_rows
            objp_template = make_objp(locked_cols, locked_rows)
            print(
                f"Locked checkerboard size: {locked_cols}×{locked_rows} inner corners"
            )

        corners2 = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1), criteria
        )
        objpoints.append(objp_template)
        imgpoints.append(corners2)
        calib_hw = gray.shape[:2]
        view_paths.append(fname)

        label = os.path.basename(fname)
        if m:
            print(
                f"OK {label} | photo {m['photo']}: "
                f"dx={m['delta_x_m']:.3f}m dy={m['delta_y_m']:.3f}m dz={m['delta_z_m']:.3f}m "
                f"angle={m['angle_deg']:.0f}°"
            )
            meta_per_view.append({"file": label, **m})
        else:
            print(f"OK {label} | (no measure row)")
            meta_per_view.append({"file": label})

    cv2.destroyAllWindows()

    if len(objpoints) < 3:
        print("Need at least 3 successful detections for calibration.")
        return

    h, w = calib_hw
    img_size = (w, h)
    ret_cal, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, img_size, None, None
    )

    print("ret:\n", ret_cal)
    print("Camera matrix:\n", mtx)
    print("dist:\n", dist)

    per_view = []
    mean_rms = 0.0
    n_v = len(objpoints)
    for j in range(n_v):
        rms = per_view_rms_px(
            objpoints[j], imgpoints[j], rvecs[j], tvecs[j], mtx, dist
        )
        mean_rms += rms
        meta = meta_per_view[j]
        per_view.append(
            {
                "index": j + 1,
                "file": meta.get("file", ""),
                "measure": meta if "photo" in meta else None,
                "rms_px": rms,
                "rvec": rvecs[j],
                "tvec": tvecs[j],
            }
        )
    mean_rms /= n_v
    print(f"Mean per-view RMS reprojection (px): {mean_rms:.4f}")

    when = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    write_report_text(
        REPORT_PATH,
        when,
        locked_cols,
        locked_rows,
        SQUARE_SIZE_M,
        img_size,
        float(ret_cal),
        mtx,
        dist,
        per_view,
        mean_rms,
    )
    print(f"Wrote report: {REPORT_PATH}")

    if SAVE_PREVIEW_IMAGES or SHOW_LIVE_PREVIEWS:
        os.makedirs(PREVIEW_DIR, exist_ok=True)
        for j in range(n_v):
            path = view_paths[j]
            img = cv2.imread(path)
            if img is None:
                continue
            meta = meta_per_view[j]
            m = meta if "photo" in meta else None
            rms = per_view[j]["rms_px"]
            lines = build_preview_lines(
                os.path.basename(path),
                j,
                n_v,
                m,
                rms,
                rvecs[j],
                tvecs[j],
                locked_cols,
                locked_rows,
            )
            vis = img.copy()
            cv2.drawChessboardCorners(
                vis, (locked_cols, locked_rows), imgpoints[j], True
            )
            draw_overlay(vis, lines)
            out_name = f"{j + 1:02d}_{os.path.basename(path)}"
            out_path = os.path.join(PREVIEW_DIR, out_name)
            if SAVE_PREVIEW_IMAGES:
                cv2.imwrite(out_path, vis)
            if SHOW_LIVE_PREVIEWS:
                cv2.imshow("Calibration preview (any key)", vis)
                cv2.waitKey(0)
        if SHOW_LIVE_PREVIEWS:
            cv2.destroyAllWindows()
        if SAVE_PREVIEW_IMAGES:
            print(f"Saved annotated previews under {PREVIEW_DIR}")

    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "ret"), ret_cal)
    np.save(os.path.join(OUT_DIR, "mtx"), mtx)
    np.save(os.path.join(OUT_DIR, "dist"), dist)
    np.save(os.path.join(OUT_DIR, "rvecs"), rvecs)
    np.save(os.path.join(OUT_DIR, "tvecs"), tvecs)
    np.save(
        os.path.join(OUT_DIR, "measures_per_view"),
        np.array(meta_per_view, dtype=object),
    )
    print(f"Saved calibration + per-view measure metadata under {OUT_DIR}")


if __name__ == "__main__":
    main()
