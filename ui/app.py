"""
Gulf Menhaden Presence from PACE: interactive prototype (Gradio)

Run from the project root:
    python ui/app.py
Then open the local URL printed in the terminal.

Tab 2 (Validation) works from data/clean_data alone.
Tab 1 (Map prediction) also needs the cropped PACE composites in
data/raw_data/pace/pace_aop_shelf/ (see README for how to download them).
"""
import sys
import random
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")                     # render figures off-screen for the web app
import matplotlib.pyplot as plt
# Clean sans-serif for plots; uses the first font installed on this machine
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.titleweight": "semibold",
})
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
COVERAGE_FILE = ROOT / "data" / "raw_data" / "pace" / "pace_coverage_shelf.csv"

LON_W, LON_E, LAT_S, LAT_N = -94.0, -88.0, 27.5, 30.5
LOW_COVERAGE = 0.25
MAP_W, MAP_H = 900, 450                                        # clickable map size in pixels (2:1 like the 6°×3° box)

# --- Load models, reference spectra, and tow data once at startup ------
MODELS = {t: load_model(MODEL_DIR / f"menhaden_cnn_{t}.pt") for t in ["hyper", "multi"]}
REF = np.load(MODEL_DIR / "reference_spectra.npz")

meta = pd.read_csv(CLEAN / "model_dataset.csv")
meta = meta[meta["keep_main"]].sort_values("START_DATE").reset_index(drop=True)
META_BY_IDX = meta.set_index("patch_idx")
patches = np.load(CLEAN / "patches.npz")
X_HYPER, X_MULTI, WL = patches["X_hyper"], patches["X_multi"], patches["wavelengths"]

OOF = pd.read_csv(OOF_FILE).set_index("patch_idx") if OOF_FILE.exists() else None
COMPS = composite_index(PACE_DIR) if PACE_DIR.exists() else pd.DataFrame()

AUC_H = MODELS["hyper"][1]["cv_roc_auc"][0]
AUC_M = MODELS["multi"][1]["cv_roc_auc"][0]


def build_composite_labels():
    """Dropdown labels for every available composite, in date order:
    'Jun 2–9, 2025 · 64% clear'. Coverage comes from the download's
    coverage table, when present."""
    if COMPS.empty:
        return {}
    cov = {}
    if COVERAGE_FILE.exists():
        c = pd.read_csv(COVERAGE_FILE)
        cov = dict(zip(c["file"], c["valid_frac"]))
    labels = {}
    for r in COMPS.sort_values("start").itertuples():
        frac = cov.get(r.path.name.replace("_shelf.nc", ".nc"))
        extra = f" · {frac:.0%} clear" if frac is not None else ""
        labels[f"{r.start:%b %d, %Y} – {r.end:%b %d, %Y}{extra}"] = r.path
    return labels


COMP_LABELS = build_composite_labels()


def label_for_date(date):
    """Dropdown label of the composite containing `date`, or None."""
    path = find_composite(COMPS, date) if not COMPS.empty else None
    return next((k for k, v in COMP_LABELS.items() if v == path), None)


# Tow dropdown labels: date, station, location (the outcome stays hidden until predicting)
def tow_label(r):
    return (f"{pd.Timestamp(r.START_DATE):%b %d, %Y} · station {int(r.STATIONID)} · "
            f"{r.DECSLAT:.2f}°N, {abs(r.DECSLON):.2f}°W")


TOW_LABELS = {tow_label(r): int(r.patch_idx) for r in meta.itertuples()}
TOW_YEARS = sorted({str(pd.Timestamp(d).year) for d in meta["START_DATE"]})


# --- Model helpers ---------------------------------------------------------
def run_model(itype, raw):
    """Presence score from one model for one raw patch (bands, 9, 9)."""
    model, ckpt = MODELS[itype]
    x, valid = preprocess(raw, ckpt["band_mean"], ckpt["band_std"])
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy(x))).item()
    return p, valid


# --- Result card (the main thing a user reads) ------------------------------
GREEN, GRAY, AMBER = "#2e7d5b", "#6b7280", "#b7791f"


def headline(p_h, p_m):
    """One plain-language sentence summarising both models."""
    if p_h >= 0.5 and p_m >= 0.5:
        return ("Predicted: menhaden likely present",
                "Both models find that the ocean color here resembles survey sites where trawls caught "
                "Gulf menhaden.",
                GREEN)
    if p_h < 0.5 and p_m < 0.5:
        return ("Predicted: menhaden likely absent",
                "Both models find that the ocean color here resembles survey sites where trawls caught "
                "no Gulf menhaden.",
                GRAY)
    return ("Inconclusive: the models disagree",
            "One model predicts presence and the other predicts absence, so the evidence at this "
            "location is mixed.",
            AMBER)


def score_bar(name, detail, p):
    color = GREEN if p >= 0.5 else GRAY
    return f"""
    <div style="margin:10px 0">
      <div style="display:flex;justify-content:space-between;font-size:14px">
        <span><b>{name}</b> <span style="opacity:.7">({detail})</span></span>
        <span style="font-weight:700;color:{color}">{p:.2f}</span>
      </div>
      <div style="position:relative;height:12px;border-radius:6px;background:rgba(127,127,127,.2);margin-top:4px">
        <div style="width:{p*100:.0f}%;height:100%;border-radius:6px;background:{color}"></div>
        <div style="position:absolute;left:50%;top:-3px;width:2px;height:18px;background:rgba(127,127,127,.8)"
             title="0.5 cut-off"></div>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:11px;opacity:.6">
        <span>0 · resembles absence</span><span>0.5 threshold</span><span>1 · resembles presence</span></div>
    </div>"""


def notice(text, color=AMBER):
    return (f'<div style="margin-top:12px;padding:10px 12px;border-left:4px solid {color};'
            f'background:rgba(183,121,31,.08);border-radius:4px;font-size:14px">{text}</div>')


def result_card(p_h, p_m, valid, extra_html=""):
    title, sentence, color = headline(p_h, p_m)
    html = f"""
    <div style="padding:16px 18px;border:1px solid rgba(127,127,127,.3);border-radius:10px">
      <div style="font-size:22px;font-weight:700;color:{color}">{title}</div>
      <div style="margin:4px 0 10px;font-size:15px">{sentence}</div>
      {score_bar("Hyperspectral model", "172 wavelengths", p_h)}
      {score_bar("Multispectral model", "5 wavelengths", p_m)}
      <div style="font-size:13px;opacity:.75;margin-top:8px">
        Usable (cloud-free ocean) pixels in the image patch: <b>{valid:.0%}</b></div>
    """
    if valid < LOW_COVERAGE:
        html += notice("<b>Low data coverage.</b> Fewer than 25% of pixels are usable (the rest are cloud, "
                       "land, or flagged as poor quality). The models were trained only on better-covered "
                       "images, so this prediction is unreliable. Choose a clearer week or a location "
                       "farther offshore.")
    return html + extra_html + "</div>"


def message_card(title, text):
    return (f'<div style="padding:16px 18px;border:1px solid rgba(127,127,127,.3);border-radius:10px">'
            f'<div style="font-size:18px;font-weight:700">{title}</div>'
            f'<div style="margin-top:4px">{text}</div></div>')


# --- Figures -----------------------------------------------------------------
def patch_figure(rrs, wl):
    """True-color view of the patch + its mean spectrum vs. reference spectra."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1, 1.6]})

    def band(c):
        return rrs[int(np.argmin(np.abs(wl - c)))]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        rgb = np.dstack([band(665), band(555), band(470)])
        scale = np.nanpercentile(rgb, 99) if np.isfinite(rgb).any() else 1.0
        rgb = np.clip(np.nan_to_num(rgb / scale, nan=0.0), 0, 1)       # missing pixels show black
        spec = np.nanmean(rrs, axis=(1, 2))

    a1.imshow(rgb)
    a1.plot(4, 4, marker="+", color="red", ms=14, mew=2)
    a1.set_title("PACE true-color image of the patch\n(9 × 9 pixels ≈ 36 × 36 km; black = no data)",
                 fontsize=10)
    a1.axis("off")

    a2.plot(REF["wavelengths"], REF["absent_mean"], color=GRAY, lw=2,
            label="Average, tows without menhaden")
    a2.plot(REF["wavelengths"], REF["present_mean"], color=GREEN, lw=2,
            label="Average, tows with menhaden")
    a2.plot(wl, spec, color="black", lw=2, ls="--", label="This location")
    a2.set_xlabel("Wavelength (nm)   [blue → green → red → near-infrared]")
    a2.set_ylabel("Remote-sensing reflectance, Rrs (sr$^{-1}$)")
    a2.set_title("Reflectance spectrum (ocean color) compared with survey averages", fontsize=10)
    a2.grid(alpha=0.3)
    a2.legend(fontsize=8)
    fig.tight_layout()
    return fig


@lru_cache(maxsize=16)
def composite_555(path):
    """Whole-shelf 555 nm image for a composite (cached; used for the clickable map)."""
    return extract_patch(path, (LAT_S + LAT_N) / 2, (LON_W + LON_E) / 2)["full555"]


def map_image(path, lat=None, lon=None):
    """Clickable map of the study area. The axes fill the whole figure so a click's
    pixel position converts straight to lon/lat (see pixel_to_lonlat)."""
    fig = plt.figure(figsize=(MAP_W / 90, MAP_H / 90), dpi=90)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#d9d4c7")                                # land / cloud / no data
    try:
        composite_555(path).plot(ax=ax, cmap="viridis", robust=True, add_colorbar=False)
    except Exception:
        pass
    if lat is not None and lon is not None:
        half = 4.5 / 24                                        # 4.5 pixels of the 1/24° grid
        ax.add_patch(Rectangle((lon - half, lat - half), 2 * half, 2 * half,
                               fill=False, edgecolor="red", lw=2))
        ax.plot(lon, lat, "r+", ms=14, mew=2)
    for lo in range(int(LON_W) + 1, int(LON_E)):
        ax.text(lo, LAT_S + 0.05, f"{abs(lo)}°W", fontsize=8, ha="center", color="white")
    for la in np.arange(28, LAT_N, 1.0):
        ax.text(LON_W + 0.05, la, f"{la:.0f}°N", fontsize=8, va="center", color="white")
    ax.set_xlim(LON_W, LON_E)
    ax.set_ylim(LAT_S, LAT_N)
    ax.set_axis_off()
    fig.patch.set_facecolor("#d9d4c7")                         # gray shows through missing pixels
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def pixel_to_lonlat(x, y, width, height):
    lon = LON_W + (x / width) * (LON_E - LON_W)
    lat = LAT_N - (y / height) * (LAT_N - LAT_S)
    return round(lat, 3), round(lon, 3)


# --- Validation tab: compare with real survey tows --------------------------------
def filter_tows(year):
    choices = [k for k in TOW_LABELS if year == "All years" or k.split(" · ")[0].endswith(year)]
    return gr.update(choices=choices, value=None)


def random_tow(year):
    choices = [k for k in TOW_LABELS if year == "All years" or k.split(" · ")[0].endswith(year)]
    return random.choice(choices) if choices else None


def predict_tow(label):
    if not label:
        return message_card("No tow selected", "Choose a tow from the list, or select <b>Random tow</b>."), None
    pidx = TOW_LABELS[label]
    row = META_BY_IDX.loc[pidx]
    p_h, valid = run_model("hyper", X_HYPER[pidx])
    p_m, _ = run_model("multi", X_MULTI[pidx])

    caught = row["presence"] == 1
    # Prefer the out-of-fold score (from a model that never saw this tow) to judge right/wrong
    if OOF is not None:
        judge_h, judge_m = OOF.loc[pidx, "CNN hyper"], OOF.loc[pidx, "CNN multi"]
    else:
        judge_h, judge_m = p_h, p_m

    def mark(p):
        return "✓ correct" if (p >= 0.5) == caught else "✗ incorrect"

    outcome = (f"<b style='color:{GREEN}'>Menhaden present</b>: {row['cpue_n_per_hr']:.1f} fish per hour of trawling "
               "(catch per unit effort, CPUE)" if caught else "<b>Menhaden absent</b>: none caught in this tow")
    extra = f"""
      <hr style="margin:14px 0;opacity:.3">
      <div style="font-size:18px;font-weight:700">SEAMAP survey observation</div>
      <div style="margin:4px 0 6px;font-size:15px">{outcome}</div>
      <div style="font-size:14px">Hyperspectral model: {mark(judge_h)} · Multispectral model: {mark(judge_m)}</div>"""
    if OOF is not None:
        extra += ("<div style='font-size:12px;opacity:.7;margin-top:6px'>Correct/incorrect is judged using "
                  "cross-validation: a version of each model trained <i>without</i> this tow (scores "
                  f"{judge_h:.2f} and {judge_m:.2f}), which shows how the method performs on data it has "
                  "not seen. The bars above come from the final model, which was trained on this tow, "
                  "so they will look more accurate than they would on new data.</div>")
    else:
        extra += ("<div style='font-size:12px;opacity:.7;margin-top:6px'>This tow was part of the data used "
                  "to train the model, so results here will look more accurate than they would on new "
                  "data.</div>")
    return result_card(p_h, p_m, valid, extra), patch_figure(X_HYPER[pidx], WL)


# --- Map prediction tab: any location on the shelf ----------------------------------
def predict_location(comp_label, lat, lon):
    if not COMP_LABELS:
        return (message_card("PACE imagery not available",
                             "This tab needs the PACE composites in "
                             "<code>data/raw_data/pace/pace_aop_shelf/</code>. "
                             "Run <code>setup.ipynb</code> to download them (see README)."), None, None)
    if comp_label not in COMP_LABELS:
        return message_card("No week selected", "Choose an 8-day satellite composite from the list."), None, None
    path = COMP_LABELS[comp_label]
    if lat is None or lon is None or not (LAT_S <= lat <= LAT_N and LON_W <= lon <= LON_E):
        return (message_card("Location outside the study area",
                             f"Select a point on the map, or enter a latitude between {LAT_S} and {LAT_N} and a "
                             f"longitude between {LON_W} and {LON_E} (west is negative)."),
                None, map_image(path))

    patch = extract_patch(path, lat, lon)
    rrs = patch["rrs"]
    p_h, valid = run_model("hyper", rrs)
    p_m, _ = run_model("multi", to_multispectral(rrs, patch["wavelengths"]))
    fig = patch_figure(rrs, patch["wavelengths"])
    img = map_image(path, lat, lon)

    if valid == 0:
        return (message_card("No usable ocean pixels at this location",
                             "The entire image patch is land, cloud, or flagged as poor quality in this "
                             "composite. Choose a different week, or select a colored area of the map."),
                fig, img)

    extra = (f"<div style='font-size:12px;opacity:.7;margin-top:6px'>Nearest grid cell "
             f"{patch['lat']:.3f}°N, {abs(patch['lon']):.3f}°W · <code>{path.name}</code></div>")
    return result_card(p_h, p_m, valid, extra), fig, img


def on_map_click(comp_label, evt: gr.SelectData):
    """Convert a click on the map image to lat/lon."""
    x, y = evt.index
    return pixel_to_lonlat(x, y, MAP_W, MAP_H)


def on_week_change(comp_label, lat, lon):
    if comp_label not in COMP_LABELS:
        return None
    ok = lat is not None and lon is not None and LAT_S <= lat <= LAT_N and LON_W <= lon <= LON_E
    return map_image(COMP_LABELS[comp_label], lat if ok else None, lon if ok else None)


# --- Text blocks ----------------------------------------------------------------
INTRO = (
    "# Gulf Menhaden Habitat Prediction from PACE Ocean Color\n"
    "Here will be a description of the porject, the models, and how to interpret the results. "
)

HOW_TO_READ = f"""
#### Reading a prediction
- **The headline** combines both models. If they agree, the prediction is *present* or *absent*;
  if they disagree, it is *inconclusive*.
- **The presence score** (0 to 1) shows how closely the ocean color at a location matches survey
  sites where menhaden were caught. Scores above the **0.5 threshold** are classed as *present*.
  Scores near 0.5 mean weak evidence either way. The score is a *relative ranking*, not a
  probability: a score of 0.8 does not mean an 80% chance of catching menhaden.
- **Two models** see the same location with different levels of color detail. The **hyperspectral**
  model uses 172 narrow wavelengths, the fine detail that PACE newly provides. The **multispectral**
  model uses only 5 broad wavelengths, like earlier ocean-color satellites. Comparing them tests
  whether PACE's extra detail improves prediction. Agreement between them strengthens a result.

#### Reading the figures
- **Image patch:** a true-color view of the 36 × 36 km area around the location, which is what the
  models analyze.
- **Reflectance spectrum:** *remote-sensing reflectance* (Rrs) measures how much sunlight of each
  wavelength leaves the water. It is effectively the water's color, measured precisely. The dashed
  line is this location; the green and gray lines are averages for survey tows with and without
  menhaden. A dashed line closer to green generally means a higher score.

#### Model accuracy
Accuracy was tested with **cross-validation**: each model was repeatedly trained on part of the survey
data and tested on weeks it had never seen. Given one tow with menhaden and one without, the
hyperspectral model scored the menhaden tow higher **{AUC_H:.0%}** of the time, and the multispectral
model **{AUC_M:.0%}** of the time. Random guessing would score 50%. This is moderate skill: useful for
research and comparison, but not precise enough for individual decisions.
"""

TECH = f"""
| | |
|---|---|
| **Models** | Convolutional neural networks (PyTorch), hyperspectral (172 bands) and multispectral (5 bands) inputs |
| **Input** | 9 × 9-pixel patch (~36 km) of PACE OCI remote-sensing reflectance, Level-3 8-day composites, 4 km grid |
| **Response** | Gulf menhaden presence/absence in SEAMAP groundfish trawls, March 2024 onward |
| **Validation** | Grouped cross-validation (tows from the same composite kept together); mean ROC-AUC {AUC_H:.2f} (hyperspectral), {AUC_M:.2f} (multispectral) |
| **Scores** | Output of a class-weighted model; ranks locations but is not a calibrated probability |
| **Data quality** | Training patches required at least {LOW_COVERAGE:.0%} valid pixels |

*Research prototype. Not intended for fishery management or fishing decisions.*
"""

CSS = """
.gradio-container {max-width: 1200px !important; margin: auto;
                  -webkit-font-smoothing: antialiased; font-feature-settings: "tnum"}
.gradio-container h1 {font-weight: 650; letter-spacing: -0.02em}
#map img {cursor: crosshair}
"""

# --- Interface layout -------------------------------------------------------------
THEME = gr.themes.Soft(
    primary_hue="teal",
    font=[gr.themes.GoogleFont("Inter"), "Helvetica Neue", "Arial", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "Menlo", "Consolas", "monospace"],
)
_blocks_kwargs = {"title": "Menhaden PACE Prototype"}
_launch_kwargs = {}
if int(gr.__version__.split(".")[0]) >= 6:                    # Gradio 6 moved theme/css to launch()
    _launch_kwargs.update(theme=THEME, css=CSS)
else:
    _blocks_kwargs.update(theme=THEME, css=CSS)

with gr.Blocks(**_blocks_kwargs) as demo:
    gr.Markdown(INTRO)
    with gr.Accordion("How to interpret the results", open=False):
        gr.Markdown(HOW_TO_READ)

    # Map tab first: exploring the shelf is what most users come for
    with gr.Tab("Map prediction"):
        gr.Markdown("**1.** Select an 8-day satellite composite; weeks with a higher percentage clear "
                    "contain less cloud. **2.** Click a location on the map (colored areas are ocean with "
                    "usable data). The prediction appears on the right.")
        default_comp = label_for_date("2025-06-05") or (next(iter(COMP_LABELS)) if COMP_LABELS else None)
        with gr.Row():
            with gr.Column(scale=3):
                comp_in = gr.Dropdown(choices=list(COMP_LABELS), value=default_comp,
                                      label="PACE 8-day composite (dates · % of study area cloud-free)")
                map_in = gr.Image(value=map_image(COMP_LABELS[default_comp]) if default_comp else None,
                                  label="Reflectance at 555 nm (green light). Click to select a location; gray = land, cloud, or no data",
                                  interactive=False, elem_id="map")
                with gr.Row():
                    lat_in = gr.Number(label="Latitude (°N)", value=29.0, minimum=LAT_S, maximum=LAT_N)
                    lon_in = gr.Number(label="Longitude (west is negative)", value=-89.5,
                                       minimum=LON_W, maximum=LON_E)
                    btn2 = gr.Button("Predict at this location", variant="primary")
            with gr.Column(scale=2):
                out2_card = gr.HTML(message_card("No location selected",
                                                 "Click the map, or enter coordinates and select "
                                                 "<b>Predict at this location</b>."))
        out2_fig = gr.Plot(label="Image patch and reflectance spectrum")

        loc_inputs = [comp_in, lat_in, lon_in]
        loc_outputs = [out2_card, out2_fig, map_in]
        map_in.select(on_map_click, inputs=comp_in, outputs=[lat_in, lon_in]).then(
            predict_location, inputs=loc_inputs, outputs=loc_outputs)
        btn2.click(predict_location, inputs=loc_inputs, outputs=loc_outputs)
        comp_in.change(on_week_change, inputs=loc_inputs, outputs=map_in)

        examples = [[label_for_date(d), la, lo] for d, la, lo in
                    [("2025-06-05", 29.0, -89.5), ("2024-10-25", 29.5, -93.2), ("2025-06-05", 28.2, -91.5)]]
        examples = [e for e in examples if e[0] is not None]
        if examples:
            gr.Examples(examples=examples, inputs=loc_inputs, label="Example locations")

    with gr.Tab("Validation against survey tows"):
        gr.Markdown("Compare the models' predictions with real SEAMAP trawl results. Select a tow; "
                    "the app shows the predictions first, then what the survey actually caught.")
        with gr.Row():
            with gr.Column(scale=3):
                year_in = gr.Dropdown(["All years"] + TOW_YEARS, value="All years", label="Year")
                tow = gr.Dropdown(choices=list(TOW_LABELS), label="Survey tow (date · station · location)")
                with gr.Row():
                    rand_btn = gr.Button("Random tow")
                    btn1 = gr.Button("Predict", variant="primary")
            with gr.Column(scale=2):
                out1_card = gr.HTML(message_card("No tow selected",
                                                 "Choose a tow from the list, or select <b>Random tow</b>."))
        out1_fig = gr.Plot(label="Image patch and reflectance spectrum")

        year_in.change(filter_tows, inputs=year_in, outputs=tow)
        rand_btn.click(random_tow, inputs=year_in, outputs=tow).then(
            predict_tow, inputs=tow, outputs=[out1_card, out1_fig])
        btn1.click(predict_tow, inputs=tow, outputs=[out1_card, out1_fig])

    with gr.Accordion("Methods (technical details)", open=False):
        gr.Markdown(TECH)

if __name__ == "__main__":
    demo.launch(**_launch_kwargs)