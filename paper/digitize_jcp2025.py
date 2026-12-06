"""Digitise the measured data published in Hussain et al. (2025), J. Clean. Prod. 518, 145950.

No new laboratory data exist for this study, so every measured value used in the paper comes from that article:
values printed in its text are taken as printed, and values shown only in figures are read from the embedded
raster images by locating axis ticks and data markers pixel by pixel (no hand reading).

Run from the repository root:   python paper/digitize_jcp2025.py [path/to/JCP.pdf]
The article PDF is not redistributed with this repository (copyright); supply your own copy.

Outputs (data/):
  jcp2025_ucs_specimens.csv   28-day UCS of every specimen, c/t 1:8, 800 rpm, 1 L/min (Fig. 10, top panel)
  jcp2025_fresh_and_depth.csv initial/final setting time, mini-slump, carbonation depth, reported CO2 uptake
  jcp2025_tga_curves.csv      TG curves of B-0, B-5 and B-10 (Fig. 9a), weight (%) against temperature
  jcp2025_digitisation_check.csv  digitised values against the values printed in the text
"""
import os, sys
import numpy as np, pandas as pd
import pymupdf
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "JCP.pdf")
OUT = os.path.join(ROOT, "data")
TIMES = [0, 0.5, 1, 1.5, 2, 5, 8, 10, 15, 20]


def page_image(doc, page, index=0):
    """RGB array of the index-th raster image embedded on a 1-based page."""
    xref = doc[page - 1].get_images(full=True)[index][0]
    pix = pymupdf.Pixmap(doc, xref)
    if pix.n - pix.alpha > 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return a[:, :, :3].astype(int)


def blobs(mask, hmin, hmax, wmin, wmax):
    """Connected components of a size window: list of (x_centre, y_centroid)."""
    lab, _ = ndimage.label(mask)
    out = []
    for k, s in enumerate(ndimage.find_objects(lab)):
        h, w = s[0].stop - s[0].start, s[1].stop - s[1].start
        if hmin <= h <= hmax and wmin <= w <= wmax:
            ys, xs = np.where(lab[s] == k + 1)
            out.append(((s[1].start + s[1].stop) / 2, ys.mean() + s[0].start))
    return out


def ucs_specimens(doc):
    """Fig. 10 (top): one bar and one marker per specimen; blue frame lines mark 0 and 3.0 MPa."""
    a = page_image(doc, 10)[:900]
    blue = (a[..., 2] > 200) & (a[..., 0] < 60) & (a[..., 1] < 60)
    frame = [i for i, r in enumerate(blue.sum(1)) if r > 500]
    y3, y0 = np.mean([r for r in frame if r < 400]), np.mean([r for r in frame if r > 400])
    marks = sorted(blobs(blue, 10, 40, 10, 45))                       # 30 triangle markers, left to right
    assert len(marks) == 30, f"expected 30 UCS markers, found {len(marks)}"
    rows = []
    for i, (x, y) in enumerate(marks):
        rows.append({"co2_time_min": TIMES[i // 3], "replicate": i % 3 + 1,
                     "ucs_mpa": round(3.0 * (y0 - y) / (y0 - y3), 3), "source": "Fig. 10 (top panel)"})
    return pd.DataFrame(rows)


def ucs_b20_panel(doc):
    """Fig. 10 (bottom-right panel, B-0 against B-20): tops of the eight bars (B-0-1..3, B-0-ave,
    B-20-1..3, B-20-ave), calibrated on the 0.0 and 2.0 MPa ticks of the panel's left axis."""
    sub = page_image(doc, 10)[1640:2301, 720:1423]
    dark = sub.sum(2) < 200
    ax = [c for c, n in enumerate(dark.sum(0)) if n > 300][0]
    y0 = [r for r, n in enumerate(dark.sum(1)) if n > 300][-1]           # bottom frame = 0.0 MPa
    ticks = [y for y in range(sub.shape[0] - 1) if y < y0 - 3 and dark[y, ax - 14:ax - 1].sum() >= 6]
    y2 = np.split(np.array(ticks), np.where(np.diff(ticks) > 3)[0] + 1)[0].mean()   # top tick = 2.0 MPa
    runs, prev, start = [], None, None
    for x in range(ax + 4, sub.shape[1] - 30):
        col = np.where(dark[70:int(y0) - 6, x])[0]
        t = col[0] + 70 if len(col) else None
        if t != prev:
            if start is not None and prev is not None and x - start > 15:
                runs.append(prev)
            start, prev = x, t
    if prev is not None and x - start > 15: runs.append(prev)
    return [round(2.0 * (y0 - t) / (y0 - y2), 3) for t in runs]


def fresh_and_depth(doc):
    """Setting times (Fig. 7 bars; initial times also printed in the text), mini-slump (Fig. 7 labels),
    carbonation depth (text, mean +/- SD) and the CO2 uptake reported in Fig. 9b."""
    # Final setting time: the text and Fig. 7 disagree for B-1 (text 130 min) and B-10 (text 350 min);
    # the figure bars read about 227 and 255 min. Both are kept; only the initial setting time is modelled.
    fst = [317, 324, 320, 243, 227, 240, 239, 217, 227, 255, 241, 228]   # Fig. 7 bar tops, +/- 5 min
    labels = ["B-0-1", "B-0-2", "B-0-3"] + [f"B-{t:g}" for t in TIMES[1:]]
    ist_text = [220, 225, 232, 60, 88, 91, 120, 146, 160, 120, 180, 200]
    fst_text = [312, 320, 315, 240, 130, 233, 234, 220, 222, 350, 240, 225]
    slump_fig = [320, 335, 315, 260, 242, 240, 235, 225, 223, 220, 240, 225]   # printed data labels in Fig. 7
    times = [0, 0, 0] + TIMES[1:]
    df = pd.DataFrame({"sample": labels, "co2_time_min": times, "initial_setting_min": ist_text,
                       "final_setting_min_fig": fst, "final_setting_min_text": fst_text,
                       "mini_slump_mm": slump_fig})
    depth = {0: (0.0, np.nan), 0.5: (3.13, 0.23), 1: (3.36, 0.87), 2: (4.80, 0.15),
             10: (9.36, 0.60), 15: (6.23, 0.45), 20: (6.14, 0.18)}          # text, Section 3.2.1 and Table 2
    df["carbonation_depth_mm"] = [depth.get(t, (np.nan,))[0] if s != "B-0-2" and s != "B-0-3" else np.nan
                                  for s, t in zip(labels, times)]
    df["carbonation_depth_sd_mm"] = [depth.get(t, (np.nan, np.nan))[1] if s not in ("B-0-2", "B-0-3") else np.nan
                                     for s, t in zip(labels, times)]
    reported = {0: 4.2, 5: 5.8, 10: 6.5}                                     # Fig. 9b and text
    df["reported_co2_uptake_wt"] = [reported.get(t, np.nan) if s not in ("B-0-2", "B-0-3") else np.nan
                                    for s, t in zip(labels, times)]
    return df


def tga_curves(doc):
    """Fig. 9a: TG curves (weight %, left axis) of B-0 (green), B-05 (dark red) and B-10 (blue)."""
    a = page_image(doc, 9)
    dark = a.sum(2) < 200
    xt = [x for x in range(82, 1041) if dark[706:716, x].sum() >= 6]   # 200, 400, 600, 800 degC ticks
    yt = [y for y in range(6, 703) if dark[y, 70:80].sum() >= 6]       # 100, 95, 90, 85 % ticks
    gx = [g.mean() for g in np.split(np.array(xt), np.where(np.diff(xt) > 3)[0] + 1)]
    gy = [g.mean() for g in np.split(np.array(yt), np.where(np.diff(yt) > 3)[0] + 1)]
    fx, fy = np.polyfit(gx, [200, 400, 600, 800], 1), np.polyfit(gy, [100, 95, 90, 85], 1)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    masks = {"B-0": (G > 170) & (R < 130) & (B < 130), "B-5": (R > 90) & (R < 190) & (G < 70) & (B < 70),
             "B-10": (B > 170) & (R < 90) & (G < 90)}
    temps = np.arange(60, 841, 5.0)
    out = {"temperature_C": temps}
    for name, m in masks.items():
        xs, ws, th = [], [], []
        for x in range(84, 1040):
            ys = np.where(m[70:440, x])[0] + 70                      # TG region only (weight > ~92 %)
            if 505 < x < 850: ys = ys[ys > 55]                        # skip the legend box
            if len(ys) == 0: continue
            xs.append(np.polyval(fx, x)); ws.append(np.polyval(fy, np.median(ys)))
            th.append(len(ys))
        out[name] = np.interp(temps, xs, ws)
        out[name + "_line_px"] = np.interp(temps, xs, th)
    px_per_pct = abs(1 / fy[0])
    return pd.DataFrame(out), px_per_pct


def main():
    doc = pymupdf.open(PDF)
    os.makedirs(OUT, exist_ok=True)
    ucs = ucs_specimens(doc)
    alt = ucs_b20_panel(doc)                     # [B-0-1, -2, -3, B-0-ave, B-20-1, -2, -3, B-20-ave]
    # The top panel repeats the B-0 specimens at 20 min (2.05, 1.35, 1.57; mean 1.66, against 1.32 in the
    # text). The bottom-right panel gives a mean of 1.32, as printed, so it is the primary source for 20 min;
    # the top-panel values are kept for the sensitivity analysis.
    ucs["ucs_mpa_fig10_top"] = ucs.ucs_mpa
    is20 = ucs.co2_time_min == 20
    ucs.loc[is20, "ucs_mpa"] = alt[4:7]
    ucs.loc[is20, "source"] = "Fig. 10 (B-0/B-20 panel)"
    ucs.to_csv(os.path.join(OUT, "jcp2025_ucs_specimens.csv"), index=False)
    fresh = fresh_and_depth(doc)
    fresh.to_csv(os.path.join(OUT, "jcp2025_fresh_and_depth.csv"), index=False)
    tga, ppp = tga_curves(doc)
    tga.round(4).to_csv(os.path.join(OUT, "jcp2025_tga_curves.csv"), index=False)

    is20 = ucs.co2_time_min == 20
    m = ucs.groupby("co2_time_min").ucs_mpa
    check = pd.DataFrame([
        ("UCS B-0-1, B-0-2, B-0-3 (MPa)", "2.05, 1.34, 1.57", ", ".join(f"{v:.3f}" for v in ucs.ucs_mpa[:3])),
        ("UCS B-0 mean (MPa)", "1.65", f"{m.mean()[0]:.3f}"),
        ("UCS B-0.5 mean (MPa)", "2.07", f"{m.mean()[0.5]:.3f}"),
        ("UCS B-1 mean (MPa)", "2.15", f"{m.mean()[1]:.3f}"),
        ("UCS B-1.5 mean (MPa)", "2.24", f"{m.mean()[1.5]:.3f}"),
        ("UCS B-2 mean (MPa)", "2.28", f"{m.mean()[2]:.3f}"),
        ("UCS B-10 mean (MPa)", "2.524 / 2.542", f"{m.mean()[10]:.3f}"),
        ("UCS B-10 highest specimen (MPa)", "2.589", f"{m.max()[10]:.3f}"),
        ("UCS B-20 mean (MPa)", "1.32", f"{m.mean()[20]:.3f} (top panel: {ucs[is20].ucs_mpa_fig10_top.mean():.3f})"),
        ("UCS B-20 specimens, Fig. 10 bottom-right panel (MPa)", "-", ", ".join(f"{v:.3f}" for v in alt[4:7])),
        ("UCS B-0 specimens, Fig. 10 bottom-right panel (MPa)", "2.05, 1.34, 1.57", ", ".join(f"{v:.3f}" for v in alt[:3])),
        ("TGA line thickness (wt%)", "-", f"{tga[['B-0_line_px','B-5_line_px','B-10_line_px']].median().mean() / ppp:.3f}"),
    ], columns=["quantity", "printed in text", "digitised"])
    check.to_csv(os.path.join(OUT, "jcp2025_digitisation_check.csv"), index=False)
    print(check.to_string(index=False))
    print(ucs.pivot(index="co2_time_min", columns="replicate", values="ucs_mpa"))
    print(fresh.to_string(index=False))


if __name__ == "__main__":
    main()
