"""
Gulf Menhaden Presence from PACE: interactive prototype (Gradio)

Run from the project root:
    python ui/app.py
Then open the local URL printed in the terminal.

Tab 1 (SEAMAP tow) works from data/clean_data alone.
Tab 2 (Any location) also needs the cropped PACE composites in
data/raw_data/pace/pace_aop_shelf/ (see README for how to download them).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")                     # render figures off-screen for the web app
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import gradio as gr

# --- Project paths (works no matter where the app is launched from) -----
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model import load_model                                   # noqa: E402
from src.patches import (composite_index, find_composite, extract_patch,
                         to_multispectral, preprocess)              # noqa: E402

CLEAN = ROOT / "data" / "clean_data"
PACE_DIR = ROOT / "data" / "raw_data" / "pace" / "pace_aop_shelf"
MODEL_DIR = ROOT / "results" / "models"
OOF_FILE = ROOT / "results" / "oof_predictions.csv"

LON_W, LON_E, LAT_S, LAT_N = -94.0, -88.0, 27.5, 30.5

# --- Load models, reference spectra, and tow data once at startup ------
MODELS = {t: load_model(MODEL_DIR / f"menhaden_cnn_{t}.pt") for t in ["hyper", "multi"]}
REF = np.load(MODEL_DIR / "reference_spectra.npz")

meta = pd.read_csv(CLEAN / "model_dataset.csv")
meta = meta[meta["keep_main"]].sort_values("START_DATE").reset_index(drop=True)
patches = np.load(CLEAN / "patches.npz")
X_HYPER, X_MULTI, WL = patches["X_hyper"], patches["X_multi"], patches["wavelengths"]

OOF = pd.read_csv(OOF_FILE).set_index("patch_idx") if OOF_FILE.exists() else None
COMPS = composite_index(PACE_DIR) if PACE_DIR.exists() else pd.DataFrame()
COVERAGE_FILE = ROOT / "data" / "raw_data" / "pace" / "pace_coverage_shelf.csv"


def build_composite_labels():
    """Dropdown labels for every available composite, in date order:
    '2025-06-02 to 2025-06-09 (64% valid)'. Coverage comes from the
    download's coverage table, when present."""
    if COMPS.empty:
        return {}
    cov = {}
    if COVERAGE_FILE.exists():
        c = pd.read_csv(COVERAGE_FILE)
        cov = dict(zip(c["file"], c["valid_frac"]))
    labels = {}
    for r in COMPS.sort_values("start").itertuples():
        frac = cov.get(r.path.name.replace("_shelf.nc", ".nc"))
        extra = f" ({frac:.0%} valid)" if frac is not None else ""
        labels[f"{r.start.date()} to {r.end.date()}{extra}"] = r.path
    return labels


COMP_LABELS = build_composite_labels()


def label_for_date(date):
    """Dropdown label of the composite containing `date` (for examples), or None."""
    path = find_composite(COMPS, date) if not COMPS.empty else None
    return next((k for k, v in COMP_LABELS.items() if v == path), None)

# Dropdown labels: date, station, location (observed outcome is revealed after predicting)
TOW_LABELS = {
    f"{r.START_DATE[:10]} | station {int(r.STATIONID)} | "
    f"{r.DECSLAT:.2f}°N, {abs(r.DECSLON):.2f}°W": int(r.patch_idx)
    for r in meta.itertuples()
}

CV_NOTE = (
    f"**About these numbers.** In grouped cross-validation the CNNs reached a mean ROC-AUC of "
    f"{MODELS['hyper'][1]['cv_roc_auc'][0]:.2f} (hyperspectral) and "
    f"{MODELS['multi'][1]['cv_roc_auc'][0]:.2f} (multispectral), where 0.50 is random. "
    "The probabilities are relative scores from a class-weighted model, not calibrated chances. "
    "This is a research prototype and should not be used for fishery management or fishing decisions."
)


# --- Helpers -------------------------------------------------------------
def run_model(itype, raw):
    """Presence probability from one model for one raw patch (bands, 9, 9)."""
    model, ckpt = MODELS[itype]
    x, valid = preprocess(raw, ckpt["band_mean"], ckpt["band_std"])
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy(x))).item()
    return p, valid


def verdict(p):
    return "above 0.5: resembles presence tows" if p >= 0.5 else "below 0.5: resembles absence tows"


def patch_figure(rrs, wl):
    """True-color view of the patch + its mean spectrum vs. reference spectra."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})

    def band(c):
        return rrs[int(np.argmin(np.abs(wl - c)))]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        rgb = np.dstack([band(665), band(555), band(470)])
        scale = np.nanpercentile(rgb, 99) if np.isfinite(rgb).any() else 1.0
        rgb = np.clip(np.nan_to_num(rgb / scale, nan=0.0), 0, 1)       # NaN pixels show black
        spec = np.nanmean(rrs, axis=(1, 2))

    a1.imshow(rgb)
    a1.plot(4, 4, marker="+", color="red", ms=14, mew=2)
    a1.set_title("Patch true color (9×9 px ≈ 36 km)\nblack = no data, + = location", fontsize=10)
    a1.axis("off")

    a2.plot(REF["wavelengths"], REF["absent_mean"], color="gray", lw=2, label="Mean of absence tows")
    a2.plot(REF["wavelengths"], REF["present_mean"], color="red", lw=2, label="Mean of presence tows")
    a2.plot(wl, spec, color="black", lw=2, ls="--", label="This patch")
    a2.set_xlabel("Wavelength (nm)")
    a2.set_ylabel("Rrs (sr$^{-1}$)")
    a2.set_title("Patch spectrum vs. reference spectra", fontsize=10)
    a2.grid(alpha=0.3)
    a2.legend(fontsize=8)
    fig.tight_layout()
    return fig


def location_figure(full555, lat, lon, comp_name):
    """The whole composite at 555 nm with the requested location and patch outlined."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    full555.plot(ax=ax, cmap="viridis", robust=True, cbar_kwargs={"label": "Rrs 555 nm (sr$^{-1}$)"})
    half = 4.5 * (1 / 24)                                    # 4.5 pixels of 1/24° (4 km grid)
    ax.add_patch(Rectangle((lon - half, lat - half), 2 * half, 2 * half,
                           fill=False, edgecolor="red", lw=2))
    ax.plot(lon, lat, "r+", ms=12, mew=2)
    ax.set_title(f"PACE composite {comp_name}\n(white = land, cloud, or flagged)", fontsize=10)
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


# --- Tab 1: predict a SEAMAP tow ------------------------------------------
def predict_tow(label):
    if not label:
        return "Choose a tow from the list.", None
    pidx = TOW_LABELS[label]
    row = meta.set_index("patch_idx").loc[pidx]
    p_h, valid = run_model("hyper", X_HYPER[pidx])
    p_m, _ = run_model("multi", X_MULTI[pidx])

    observed = "**PRESENT** (menhaden caught)" if row["presence"] == 1 else "**absent** (no menhaden caught)"
    text = (
        f"### Predicted probability of menhaden presence\n"
        f"- Hyperspectral CNN (172 bands): **{p_h:.2f}** ({verdict(p_h)})\n"
        f"- Multispectral CNN (5 bands): **{p_m:.2f}** ({verdict(p_m)})\n\n"
        f"**Observed in the SEAMAP survey:** {observed}  \n"
        f"CPUE: {row['cpue_n_per_hr']:.1f} fish per trawl-hour | "
        f"valid pixels in patch: {valid:.0%} | composite: `{row['pace_file']}`\n\n"
    )
    if OOF is not None:
        text += (
            f"**Out-of-fold predictions** (from cross-validation models that never saw this tow's "
            f"composite; the honest estimate): hyperspectral {OOF.loc[pidx, 'CNN hyper']:.2f}, "
            f"multispectral {OOF.loc[pidx, 'CNN multi']:.2f}.\n\n"
        )
    text += ("*Note: this tow was part of the final model's training data, so the predictions above "
             "will tend to look better than performance on new data.*\n\n" + CV_NOTE)
    return text, patch_figure(X_HYPER[pidx], WL)


# --- Tab 2: predict any location for a chosen composite --------------------
def predict_location(comp_label, lat, lon):
    if not COMP_LABELS:
        return ("PACE composites not found in `data/raw_data/pace/pace_aop_shelf/`. "
                "Download them with `setup.ipynb` (see README)."), None, None
    if comp_label not in COMP_LABELS:
        return "Choose a PACE composite from the list.", None, None
    if lat is None or lon is None or not (LAT_S <= lat <= LAT_N and LON_W <= lon <= LON_E):
        return (f"Location must be inside the study area: {LAT_S}–{LAT_N}°N, "
                f"{abs(LON_E)}–{abs(LON_W)}°W (enter longitude as negative)."), None, None

    path = COMP_LABELS[comp_label]

    patch = extract_patch(path, lat, lon)
    rrs = patch["rrs"]
    rrs_multi = to_multispectral(rrs, patch["wavelengths"])
    p_h, valid = run_model("hyper", rrs)
    p_m, _ = run_model("multi", rrs_multi)

    if valid == 0:
        text = ("### No valid ocean pixels at this location\n"
                "The patch is entirely land, cloud, or quality-flagged in this composite. "
                "Try another date or move offshore.")
        return text, patch_figure(rrs, patch["wavelengths"]), location_figure(
            patch["full555"], lat, lon, path.name.split(".")[1])

    text = (
        f"### Predicted probability of menhaden presence\n"
        f"- Hyperspectral CNN (172 bands): **{p_h:.2f}** ({verdict(p_h)})\n"
        f"- Multispectral CNN (5 bands): **{p_m:.2f}** ({verdict(p_m)})\n\n"
        f"Composite: `{path.name}` | nearest grid cell: {patch['lat']:.3f}°N, "
        f"{abs(patch['lon']):.3f}°W | valid pixels in patch: {valid:.0%}\n\n"
    )
    if valid < 0.25:
        text += ("**Low data coverage:** fewer than 25% of patch pixels are valid. The model was "
                 "trained only on patches above this level, so treat this prediction with extra caution.\n\n")
    text += CV_NOTE
    return (text, patch_figure(rrs, patch["wavelengths"]),
            location_figure(patch["full555"], lat, lon, path.name.split(".")[1]))


# --- Interface layout -------------------------------------------------------
with gr.Blocks(title="Menhaden PACE Prototype") as demo:
    gr.Markdown(
        "# Gulf Menhaden Presence from PACE Ocean Color\n"
        "Predicts the probability that a SEAMAP groundfish trawl would catch Gulf menhaden, "
        "from a 9×9 patch (~36 km) of NASA PACE OCI reflectance around the location. "
        "Study area: Louisiana–Mississippi shelf (27.5–30.5°N, 88–94°W), March 2024 to present."
    )

    with gr.Tab("SEAMAP tow"):
        gr.Markdown("Pick a survey tow. The app predicts presence, then reveals what the survey actually caught.")
        tow = gr.Dropdown(choices=list(TOW_LABELS), label="Survey tow (date | station | location)")
        btn1 = gr.Button("Predict", variant="primary")
        out1_text = gr.Markdown()
        out1_plot = gr.Plot(label="Patch and spectrum")
        btn1.click(predict_tow, inputs=tow, outputs=[out1_text, out1_plot])

    with gr.Tab("Any location"):
        gr.Markdown("Choose an 8-day PACE composite and a location on the shelf. The list shows every "
                    "available composite with the share of the study area that has valid data, "
                    "so you can pick a clear week.")
        default_comp = label_for_date("2025-06-05") or (next(iter(COMP_LABELS)) if COMP_LABELS else None)
        with gr.Row():
            comp_in = gr.Dropdown(choices=list(COMP_LABELS), value=default_comp,
                                  label="PACE 8-day composite (date range, % valid)", scale=2)
            lat_in = gr.Number(label="Latitude (°N)", value=29.0, minimum=LAT_S, maximum=LAT_N)
            lon_in = gr.Number(label="Longitude (°E; negative = west)", value=-89.5,
                               minimum=LON_W, maximum=LON_E)
        btn2 = gr.Button("Predict", variant="primary")
        out2_text = gr.Markdown()
        out2_patch = gr.Plot(label="Patch and spectrum")
        out2_map = gr.Plot(label="Location in the composite")
        btn2.click(predict_location, inputs=[comp_in, lat_in, lon_in],
                   outputs=[out2_text, out2_patch, out2_map])

        # Examples built from composites that actually exist on disk
        examples = [[label_for_date(d), la, lo] for d, la, lo in
                    [("2025-06-05", 29.0, -89.5), ("2024-10-25", 29.5, -93.2), ("2025-06-05", 28.2, -91.5)]]
        examples = [e for e in examples if e[0] is not None]
        if examples:
            gr.Examples(examples=examples, inputs=[comp_in, lat_in, lon_in])

if __name__ == "__main__":
    demo.launch()