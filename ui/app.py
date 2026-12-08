"""
Gulf Menhaden Habitat from PACE Ocean Color: interactive prototype (Gradio)

Run from the project root:
    python ui/app.py
Then open the local URL printed in the terminal.

Tab 2 (Validation against survey tows) works from data/clean_data alone.
Tab 1 (Map prediction) also needs the cropped PACE composites in
data/raw_data/pace/pace_aop_shelf/ (see README for how to download them).

Design goal: readable by a scientifically literate non-specialist. The main screen
summarizes scores as low / moderate / high likelihood; details are collapsible.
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

# Score bands shown to users instead of raw decimals
LOW_CUT, HIGH_CUT = 0.35, 0.65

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
AUC_MEAN = (AUC_H + AUC_M) / 2
N_TOWS = len(meta)


def cloud_words(frac):
    """Plain description of how much of the study area had usable data that week.
    About 75% is the practical maximum, because land never has ocean data."""
    if frac is None:
        return ""
    if frac >= 0.60:
        return "mostly clear"
    if frac >= 0.40:
        return "partly cloudy"
    return "very cloudy"


def build_composite_labels():
    """Dropdown labels for every available week, in date order:
    'Jun 02 – Jun 09, 2025 · mostly clear'."""
    if COMPS.empty:
        return {}
    cov = {}
    if COVERAGE_FILE.exists():
        c = pd.read_csv(COVERAGE_FILE)
        cov = dict(zip(c["file"], c["valid_frac"]))
    labels = {}
    for r in COMPS.sort_values("start").itertuples():
        frac = cov.get(r.path.name.replace("_shelf.nc", ".nc"))
        extra = f" · {cloud_words(frac)} ({frac:.0%} usable)" if frac is not None else ""
        labels[f"{r.start:%b %d} – {r.end:%b %d, %Y}{extra}"] = r.path
    return labels


COMP_LABELS = build_composite_labels()


def label_for_date(date):
    """Dropdown label of the week containing `date`, or None."""
    path = find_composite(COMPS, date) if not COMPS.empty else None
    return next((k for k, v in COMP_LABELS.items() if v == path), None)


# Tow dropdown labels: date and place (the outcome stays hidden until predicting)
def tow_label(r):
    return (f"{pd.Timestamp(r.START_DATE):%b %d, %Y} · {r.DECSLAT:.2f}°N, {abs(r.DECSLON):.2f}°W "
            f"(station {int(r.STATIONID)})")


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


def looks_like(rrs, wl):
    """Plain sentence: is this water's color closer to menhaden or no-menhaden sites?"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        spec = np.nanmean(rrs, axis=(1, 2))
    if not np.isfinite(spec).any():
        return ""
    spec = np.interp(REF["wavelengths"], wl, spec)
    d_pres = np.nanmean(np.abs(spec - REF["present_mean"]))
    d_abs = np.nanmean(np.abs(spec - REF["absent_mean"]))
    if d_pres < d_abs * 0.85:
        return "The reflectance spectrum here is closer to the mean spectrum of presence tows."
    if d_abs < d_pres * 0.85:
        return "The reflectance spectrum here is closer to the mean spectrum of absence tows."
    return "The reflectance spectrum here is intermediate between presence and absence tows."


# --- Result card (the main thing a user reads) ------------------------------
GREEN, GRAY, AMBER = "#2e7d5b", "#6b7280", "#b7791f"


def band(p):
    """Score -> (word, color, one plain sentence)."""
    if p >= HIGH_CUT:
        return ("High likelihood", GREEN,
                "Ocean color here closely resembles sites where SEAMAP trawls caught Gulf menhaden.")
    if p >= LOW_CUT:
        return ("Moderate likelihood", AMBER,
                "Ocean color here shows mixed similarity to sites with and without Gulf menhaden.")
    return ("Low likelihood", GRAY,
            "Ocean color here more closely resembles sites where SEAMAP trawls caught no Gulf menhaden.")


def gauge(p):
    """One bar with Low / Moderate / High zones and a marker at the score."""
    return f"""
    <div style="margin:12px 0 4px">
      <div style="position:relative;height:14px;border-radius:7px;overflow:hidden;display:flex">
        <div style="width:{LOW_CUT*100:.0f}%;background:rgba(107,114,128,.25)"></div>
        <div style="width:{(HIGH_CUT-LOW_CUT)*100:.0f}%;background:rgba(183,121,31,.25)"></div>
        <div style="flex:1;background:rgba(46,125,91,.25)"></div>
        <div style="position:absolute;left:calc({p*100:.0f}% - 3px);top:0;width:6px;height:14px;
                    border-radius:3px;background:#111"></div>
      </div>
      <div style="display:flex;font-size:12px;opacity:.7;margin-top:3px">
        <span style="width:{LOW_CUT*100:.0f}%">Low</span>
        <span style="width:{(HIGH_CUT-LOW_CUT)*100:.0f}%;text-align:center">Moderate</span>
        <span style="flex:1;text-align:right">High</span>
      </div>
    </div>"""


def view_note(valid):
    if valid >= 0.75:
        return f"Data coverage: {valid:.0%} of the patch has usable ocean pixels."
    if valid >= LOW_COVERAGE:
        return (f"Data coverage: {valid:.0%} of the patch has usable pixels; cloud, land or quality flags "
                "mask the rest, so this result is less certain.")
    return (f"<b>Low data coverage ({valid:.0%} usable pixels).</b> The models were trained only on patches "
            f"with at least {LOW_COVERAGE:.0%} coverage, so this result is unreliable. Choose a clearer week "
            "or a location farther offshore.")


def details_block(rows):
    """Collapsible technical details inside the card."""
    items = "".join(f"<li>{r}</li>" for r in rows)
    return (f"<details style='margin-top:10px;font-size:13px'><summary style='cursor:pointer;opacity:.8'>"
            f"Technical details</summary><ul style='margin:6px 0 0 18px;opacity:.85'>{items}</ul></details>")


def result_card(score, valid, sentence2="", middle_html="", detail_rows=()):
    word, color, sentence = band(score)
    html = f"""
    <div style="padding:16px 18px;border:1px solid rgba(127,127,127,.3);border-radius:10px">
      <div style="font-size:24px;font-weight:700;color:{color}">{word}</div>
      <div style="margin:4px 0 2px;font-size:15px">{sentence}</div>
      {gauge(score)}
      <div style="font-size:14px;margin-top:8px">{sentence2}</div>
      <div style="font-size:13px;opacity:.8;margin-top:6px">{view_note(valid)}</div>
      {middle_html}
      {details_block(detail_rows) if detail_rows else ""}
    </div>"""
    return html


def message_card(title, text):
    return (f'<div style="padding:16px 18px;border:1px solid rgba(127,127,127,.3);border-radius:10px">'
            f'<div style="font-size:18px;font-weight:700">{title}</div>'
            f'<div style="margin-top:4px">{text}</div></div>')


# --- Figures -----------------------------------------------------------------
def patch_figure(rrs, wl):
    """PACE true-color patch + its reflectance spectrum vs. survey mean spectra."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1, 1.6]})

    def pick(c):
        return rrs[int(np.argmin(np.abs(wl - c)))]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        rgb = np.dstack([pick(665), pick(555), pick(470)])
        scale = np.nanpercentile(rgb, 99) if np.isfinite(rgb).any() else 1.0
        rgb = np.clip(np.nan_to_num(rgb / scale, nan=0.0), 0, 1)       # missing pixels show black
        spec = np.nanmean(rrs, axis=(1, 2))

    a1.imshow(rgb)
    a1.plot(4, 4, marker="+", color="red", ms=14, mew=2)
    a1.set_title("PACE true-color image of the patch\n(9 × 9 pixels ≈ 36 × 36 km; black = no data)",
                 fontsize=10)
    a1.axis("off")

    a2.plot(REF["wavelengths"], REF["absent_mean"], color=GRAY, lw=2, label="Mean, absence tows")
    a2.plot(REF["wavelengths"], REF["present_mean"], color=GREEN, lw=2, label="Mean, presence tows")
    a2.plot(wl, spec, color="black", lw=2, ls="--", label="This location")
    a2.set_xlabel("Wavelength (nm), blue to red")
    a2.set_ylabel("Remote-sensing reflectance, Rrs (sr$^{-1}$)")
    a2.set_title("Reflectance spectrum compared with survey means", fontsize=10)
    a2.grid(alpha=0.3)
    a2.legend(fontsize=8)
    fig.tight_layout()
    return fig


@lru_cache(maxsize=16)
def composite_555(path):
    """Whole-shelf green-light image for a week (cached; used for the clickable map)."""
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


def tow_composite(row):
    """Path of the 8-day composite a tow was matched to (same file the model used)."""
    if COMPS.empty:
        return None
    stem = Path(str(row["pace_file"])).name.replace("_shelf.nc", "").replace(".nc", "")
    for p in COMPS["path"]:
        if p.name.replace("_shelf.nc", "").replace(".nc", "") == stem:
            return p
    return find_composite(COMPS, row["START_DATE"])


def tow_map(pidx):
    """Same map as the Map prediction tab: the tow's composite with its 9 × 9 patch in red."""
    row = META_BY_IDX.loc[pidx]
    return map_image(tow_composite(row), float(row["DECSLAT"]), float(row["DECSLON"]))


def locate_tow(label):
    """Map follows the tow dropdown (outcome stays hidden until Predict)."""
    return tow_map(TOW_LABELS[label]) if label else None


# --- Tab 2: test against real survey tows --------------------------------------
def filter_tows(year):
    choices = [k for k in TOW_LABELS if year == "All years" or k.split(" · ")[0].endswith(year)]
    return gr.update(choices=choices, value=None)


def random_tow(year):
    choices = [k for k in TOW_LABELS if year == "All years" or k.split(" · ")[0].endswith(year)]
    return random.choice(choices) if choices else None


def predict_tow(label):
    if not label:
        return message_card("No tow selected", "Choose a survey tow from the list, or select <b>Random tow</b>."), None, None
    pidx = TOW_LABELS[label]
    row = META_BY_IDX.loc[pidx]
    p_h, valid = run_model("hyper", X_HYPER[pidx])
    p_m, _ = run_model("multi", X_MULTI[pidx])

    # Main result = the honest guess, from versions of the models that never saw this survey
    if OOF is not None:
        o_h, o_m = OOF.loc[pidx, "CNN hyper"], OOF.loc[pidx, "CNN multi"]
        score = (o_h + o_m) / 2
        honest = True
    else:
        o_h, o_m = p_h, p_m
        score = (p_h + p_m) / 2
        honest = False

    caught = row["presence"] == 1
    right = (score >= 0.5) == caught
    word, _, _ = band(score)
    net = (f"<b style='color:{GREEN}'>present</b> (CPUE {row['cpue_n_per_hr']:.1f} fish per trawl-hour)"
           if caught else "<b>absent</b> (none caught)")
    verdict = (f"<span style='color:{GREEN};font-weight:700'>✓ Correct</span>" if right
               else f"<span style='color:#b42318;font-weight:700'>✗ Incorrect</span>")

    middle = f"""
      <hr style="margin:14px 0;opacity:.3">
      <div style="font-size:17px;font-weight:700">SEAMAP survey observation</div>
      <div style="margin:4px 0;font-size:15px">Predicted <b>{word.lower()}</b> → observed: menhaden {net}</div>
      <div style="font-size:16px">{verdict}</div>"""
    if honest:
        middle += ("<div style='font-size:12px;opacity:.7;margin-top:6px'>Out-of-fold prediction: scored by "
                   "models trained without this tow's 8-day composite, so it reflects performance on unseen "
                   "data.</div>")

    rows = [f"Out-of-fold scores (model never saw this tow): hyperspectral {o_h:.2f}, multispectral {o_m:.2f}",
            f"Final-model scores (trained on all tows, including this one): hyperspectral {p_h:.2f}, "
            f"multispectral {p_m:.2f}",
            f"Usable pixels in the 9 × 9 patch: {valid:.0%}",
            f"PACE composite: <code>{row['pace_file']}</code>",
            "Correct/incorrect uses a 0.5 threshold on the mean out-of-fold score"]
    return (result_card(score, valid, looks_like(X_HYPER[pidx], WL), middle, rows),
            patch_figure(X_HYPER[pidx], WL),
            tow_map(pidx))


# --- Tab 1: map prediction at any location on the shelf ------------------------
def predict_location(comp_label, lat, lon):
    if not COMP_LABELS:
        return (message_card("PACE imagery not available",
                             "This tab needs the PACE images in "
                             "<code>data/raw_data/pace/pace_aop_shelf/</code>. "
                             "Run <code>setup.ipynb</code> to download them (see README)."), None, None)
    if comp_label not in COMP_LABELS:
        return message_card("No composite selected", "Choose an 8-day PACE composite from the list."), None, None
    path = COMP_LABELS[comp_label]
    if lat is None or lon is None or not (LAT_S <= lat <= LAT_N and LON_W <= lon <= LON_E):
        return (message_card("Location outside the study area",
                             "Select a location on the map, or enter a latitude between "
                             f"{LAT_S} and {LAT_N}°N and a longitude between {LON_W} and {LON_E} (west is negative)."),
                None, map_image(path))

    patch = extract_patch(path, lat, lon)
    rrs = patch["rrs"]
    p_h, valid = run_model("hyper", rrs)
    p_m, _ = run_model("multi", to_multispectral(rrs, patch["wavelengths"]))
    fig = patch_figure(rrs, patch["wavelengths"])
    img = map_image(path, lat, lon)

    if valid == 0:
        return (message_card("No usable ocean pixels at this location",
                             "The patch is entirely land, cloud, or quality-flagged in this composite. "
                             "Choose a different week, or select a colored area of the map."),
                fig, img)

    rows = [f"Hyperspectral CNN (172 bands): {p_h:.2f}",
            f"Multispectral CNN (5 VIIRS-like bands): {p_m:.2f}",
            f"Headline uses the mean of the two scores; Low < {LOW_CUT} ≤ Moderate < {HIGH_CUT} ≤ High",
            f"Usable pixels in the 9 × 9 patch: {valid:.0%}",
            f"Nearest grid cell {patch['lat']:.3f}°N, {abs(patch['lon']):.3f}°W",
            f"PACE composite: <code>{path.name}</code>"]
    return result_card((p_h + p_m) / 2, valid, looks_like(rrs, patch["wavelengths"]), "", rows), fig, img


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
    "# Gulf Menhaden Habitat Exploration from PACE Ocean Color\n"
    "### Research Overview\n"
    "Gulf menhaden (*Brevoortia patronus*) are planktivorous, schooling fish concentrated on the "
    "Louisiana–Mississippi shelf, where Mississippi and Atchafalaya river plumes deliver nutrients that "
    "fuel phytoplankton growth. This tool uses hyperspectral ocean-color data from NASA's PACE satellite "
    "and convolutional neural networks to estimate how closely conditions at a location resemble sites "
    "where SEAMAP survey trawls caught menhaden.\n\n"

    "### Research Motivation\n"
    "- Supports future PhD research in fisheries science.\n"
    "- Explores the feasibility of using satellite ocean-color data to predict species occurrence.\n"
    "- Establishes a foundation for comparing hyperspectral and multispectral data.\n"
    "- Serves as the final project for Applied Machine Learning II in the M.S. Applied Data Science program.\n"

    "### Exploratory Research Prototype\n"
    f"Cross-validated ROC-AUC is {AUC_MEAN:.2f} (random baseline = 0.50). "
    "Results are exploratory."
)

HOW_TO_READ = f"""
- **Low, moderate or high likelihood** summarizes the mean score of two models (0 to 1), which rates
  how closely the ocean color at a location matches survey sites where menhaden were caught. Scores
  rank locations relative to one another; they are not calibrated probabilities, so "high" does not
  mean menhaden are certainly present.
- **Why ocean color?** Turbid, sediment- and phytoplankton-rich plume water reflects more green and
  red light than clear offshore water. These optical properties track the productive conditions
  menhaden feed in.
- **The reflectance spectrum** shows how much light the water reflects at each wavelength. The dashed
  line is the selected location; the green and gray lines are mean spectra of survey tows with and
  without menhaden.
- **Data coverage:** cloud, land and quality flags mask pixels. Results from patches with low
  coverage are less reliable.
- **Model skill:** in grouped cross-validation on {N_TOWS} survey tows, the models ranked a presence
  tow above an absence tow about **{AUC_MEAN:.0%}** of the time (ROC-AUC {AUC_MEAN:.2f}; random = 50%).
"""

TECH = f"""
| Item | Details |
|---|---|
| **Models** | Convolutional neural networks (PyTorch), hyperspectral (172 bands) and multispectral (5 bands) inputs; the headline averages the two |
| **Input** | 9 × 9-pixel patch (~36 km) of PACE OCI remote-sensing reflectance (Rrs), Level-3 8-day composites, 4 km grid |
| **Map** | Rrs at 555 nm (green light); brighter = more turbid, sediment- or plankton-rich water |
| **Response** | Gulf menhaden presence/absence in SEAMAP groundfish trawls, March 2024 onward |
| **Validation** | Grouped cross-validation (tows from the same composite kept together); mean ROC-AUC {AUC_H:.2f} (hyperspectral), {AUC_M:.2f} (multispectral) |
| **Scores** | Output of a class-weighted model; ranks locations but is not a calibrated probability. Bands: Low < {LOW_CUT}, Moderate {LOW_CUT}–{HIGH_CUT}, High ≥ {HIGH_CUT} |
| **Data quality** | Training patches required at least {LOW_COVERAGE:.0%} usable pixels |
"""

DISCLAIMER = "*Research prototype. Not intended for fishery management or fishing decisions.*"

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
_blocks_kwargs = {"title": "Menhaden Habitat from PACE"}
_launch_kwargs = {}
if int(gr.__version__.split(".")[0]) >= 6:                    # Gradio 6 moved theme/css to launch()
    _launch_kwargs.update(theme=THEME, css=CSS)
else:
    _blocks_kwargs.update(theme=THEME, css=CSS)

with gr.Blocks(**_blocks_kwargs) as demo:
    gr.Markdown(INTRO)
    with gr.Accordion("How to interpret the results", open=False):
        gr.Markdown(HOW_TO_READ)

    with gr.Tab("Map prediction"):
        gr.Markdown("**1. Select an 8-day PACE composite.** Composites with more usable pixels contain "
                    "less cloud.  \n**2. Select a location on the map.** The prediction appears on the right.")
        default_comp = label_for_date("2025-06-05") or (next(iter(COMP_LABELS)) if COMP_LABELS else None)
        with gr.Row():
            with gr.Column(scale=3):
                comp_in = gr.Dropdown(choices=list(COMP_LABELS), value=default_comp,
                                      label="PACE 8-day composite")
                gr.Markdown("Remote-sensing reflectance at 555 nm (green light): **brighter = more turbid, "
                            "sediment- or phytoplankton-rich water**. Gray = land, cloud or flagged pixels.")
                map_in = gr.Image(value=map_image(COMP_LABELS[default_comp]) if default_comp else None,
                                  show_label=False, interactive=False, elem_id="map")
                with gr.Row():
                    lat_in = gr.Number(label="Latitude (°N)", value=29.0, minimum=LAT_S, maximum=LAT_N)
                    lon_in = gr.Number(label="Longitude (°, west is negative)", value=-89.5,
                                       minimum=LON_W, maximum=LON_E)
                    btn2 = gr.Button("Predict at this location", variant="primary")
            with gr.Column(scale=2):
                out2_card = gr.HTML(message_card("No location selected",
                                                 "Select a location on the map, or enter coordinates and "
                                                 "select <b>Predict at this location</b>."))
        with gr.Accordion("Basis for the prediction", open=True):
            out2_fig = gr.Plot(show_label=False)

        loc_inputs = [comp_in, lat_in, lon_in]
        loc_outputs = [out2_card, out2_fig, map_in]
        map_in.select(on_map_click, inputs=comp_in, outputs=[lat_in, lon_in]).then(
            predict_location, inputs=loc_inputs, outputs=loc_outputs)
        btn2.click(predict_location, inputs=loc_inputs, outputs=loc_outputs)
        comp_in.change(on_week_change, inputs=loc_inputs, outputs=map_in)

        # Examples from different seasons and parts of the shelf (skipped if that week is missing)
        examples = [[label_for_date(d), la, lo] for d, la, lo in
                    [("2025-06-05", 29.0, -89.5),      # off the Mississippi delta, early summer
                     ("2024-10-25", 29.5, -93.2),      # western Louisiana, fall
                     ("2025-10-25", 28.3, -91.0)]]     # mid-shelf offshore, fall
        examples = [e for e in examples if e[0] is not None]
        if examples:
            gr.Examples(examples=examples, inputs=loc_inputs, label="Example locations")

    with gr.Tab("Validation against survey tows"):
        gr.Markdown("Compare model predictions with observed SEAMAP trawl catches. Select a tow; the app "
                    "shows the out-of-fold prediction, then the observed outcome. Across "
                    f"{N_TOWS} tows, cross-validated ROC-AUC was {AUC_MEAN:.2f} (random = 0.50).")
        with gr.Row():
            with gr.Column(scale=3):
                year_in = gr.Dropdown(["All years"] + TOW_YEARS, value="All years", label="Survey year")
                tow = gr.Dropdown(choices=list(TOW_LABELS), label="Survey tow (date · location, station)")
                with gr.Row():
                    rand_btn = gr.Button("Random tow")
                    btn1 = gr.Button("Predict", variant="primary")
                gr.Markdown("Remote-sensing reflectance at 555 nm (green light): **brighter = more turbid, "
                            "sediment- or phytoplankton-rich water**. Gray = land, cloud or flagged pixels.")
                out1_map = gr.Image(value=map_image(COMP_LABELS[default_comp]) if default_comp else None,
                                    show_label=False, interactive=False)
            with gr.Column(scale=2):
                out1_card = gr.HTML(message_card("No tow selected",
                                                 "Choose a survey tow from the list, or select <b>Random tow</b>."))
        with gr.Accordion("Basis for the prediction", open=True):
            out1_fig = gr.Plot(show_label=False)

        year_in.change(filter_tows, inputs=year_in, outputs=tow)
        tow.change(locate_tow, inputs=tow, outputs=out1_map)        # map follows the dropdown
        rand_btn.click(random_tow, inputs=year_in, outputs=tow).then(
            predict_tow, inputs=tow, outputs=[out1_card, out1_fig, out1_map])
        btn1.click(predict_tow, inputs=tow, outputs=[out1_card, out1_fig, out1_map])

    with gr.Accordion("Methods (technical details)", open=False):
        gr.Markdown(TECH)
    gr.Markdown(DISCLAIMER)

if __name__ == "__main__":
    demo.launch(share=True, **_launch_kwargs)