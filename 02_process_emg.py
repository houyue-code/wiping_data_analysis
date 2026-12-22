
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt


# ==================================================
# 1. Parameter Settings
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

TEST_NAME = "test07"

# EMG sampling frequency (Hz)
FS = 1024

# Band-pass filter (Hz)
LOW_HZ = 20
HIGH_HZ = 400

# RMS window (ms)
RMS_MS = 100

# Maximum interpolation gap (ms)
GAP_MS = 3

# Exclude unreliable segment edges (ms)
EDGE_MS = 100

# Zoom range after cropping (s)
ZOOM_START = 10.00
ZOOM_END = 15.00

# Figure settings
SAVE_DPI = 300
SHOW_FIGURES = True


# ==================================================
# 2. File Paths
# ==================================================

RAW_DIR = BASE_DIR / "data" / TEST_NAME / "raw"
OUT_DIR = BASE_DIR / "data" / TEST_NAME / "processed"
FIG_DIR = BASE_DIR / "data" / TEST_NAME / "figures"

OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

emg_files = sorted(
    RAW_DIR.glob("*Calibrated_PC.csv")
)

if len(emg_files) != 1:
    raise ValueError(
        "Expected exactly one Shimmer CSV file."
    )


# ==================================================
# 3. Read Raw Data
# ==================================================

# Shimmer EMG: Tab-separated CSV
emg = pd.read_csv(
    emg_files[0],
    sep="\t",
    skiprows=[0, 2]
)

# Force and VR
force = pd.read_csv(
    RAW_DIR / "force.csv"
)

vr = pd.read_csv(
    RAW_DIR / "vr_right.csv"
)


# Automatically identify Shimmer columns
def emg_column(suffix):

    matches = [
        c for c in emg.columns
        if c.endswith(suffix)
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Cannot identify column: {suffix}"
        )

    return emg[matches[0]].to_numpy(
        dtype=float
    )


emg_ms = emg_column(
    "TimestampSync_Unix_CAL"
)

emg_ch1 = emg_column(
    "EMG_CH1_24BIT_CAL"
)

emg_ch2 = emg_column(
    "EMG_CH2_24BIT_CAL"
)

raw = np.column_stack([
    emg_ch1,
    emg_ch2
])


# ==================================================
# 4. Timestamp Processing
# ==================================================

force_ns = force["timestamp_ns"].to_numpy(
    dtype=np.int64
)

vr_ns = vr["timestamp_ns"].to_numpy(
    dtype=np.int64
)

# Same temporary time origin as 01_plot_raw.py
t0_ns = min(
    int(round(emg_ms[0] * 1e6)),
    int(force_ns[0]),
    int(vr_ns[0])
)

# Convert timestamps to seconds
te = (
    emg_ms - t0_ns / 1e6
) / 1000

tf = (
    force_ns - t0_ns
) / 1e9

tv = (
    vr_ns - t0_ns
) / 1e9

# Validate timestamps
for name, ts in [
    ("EMG", te),
    ("Force", tf),
    ("VR", tv)
]:

    if (
        len(ts) < 2
        or not np.all(np.isfinite(ts))
        or np.any(np.diff(ts) <= 0)
    ):

        raise ValueError(
            f"Invalid timestamps: {name}"
        )

if not np.all(np.isfinite(raw)):

    raise ValueError(
        "Invalid EMG values."
    )


# ==================================================
# 5. Common Time Range
# ==================================================

common_start = max(
    te[0],
    tf[0],
    tv[0]
)

common_end = min(
    te[-1],
    tf[-1],
    tv[-1]
)

if common_end <= common_start:

    raise ValueError(
        "No common time range."
    )

duration = (
    common_end - common_start
)


# ==================================================
# 6. EMG Sampling Interval Check
# ==================================================

dt = np.diff(te)

median_fs = 1 / np.median(dt)

mean_fs = (
    (len(te) - 1)
    / (te[-1] - te[0])
)

# Identify long sampling gaps
cuts = np.flatnonzero(
    dt > GAP_MS / 1000
) + 1

print("\n========== EMG Sampling ==========")

print(
    f"Median frequency : {median_fs:.2f} Hz"
)

print(
    f"Mean frequency   : {mean_fs:.2f} Hz"
)

print(
    f"Long gaps        : {len(cuts)}"
)


# ==================================================
# 7. Uniform EMG Time Grid
# ==================================================

# Resample EMG to 1024 Hz
tg = te[0] + np.arange(
    int(np.floor(
        (te[-1] - te[0]) * FS
    )) + 1
) / FS

# Initialize arrays with NaN
resampled = np.full(
    (len(tg), 2),
    np.nan
)

filtered = np.full_like(
    resampled,
    np.nan
)

rms = np.full_like(
    resampled,
    np.nan
)


# ==================================================
# 8. Band-pass Filter
# ==================================================

# Butterworth band-pass filter
sos = butter(
    4,
    [LOW_HZ, HIGH_HZ],
    btype="bandpass",
    fs=FS,
    output="sos"
)


# ==================================================
# 9. RMS Window
# ==================================================

window = int(
    round(RMS_MS * FS / 1000)
)

# Use an odd window length
if window % 2 == 0:
    window += 1

kernel = np.ones(window) / window

edge = max(
    window // 2,
    int(np.ceil(
        EDGE_MS * FS / 1000
    ))
)


# ==================================================
# 10. EMG Processing
# ==================================================

# Process continuous segments separately
segments = np.split(
    np.arange(len(te)),
    cuts
)

for idx in segments:

    if len(idx) < 2:
        continue

    # Find corresponding uniform samples
    g = np.flatnonzero(
        (tg >= te[idx[0]])
        &
        (tg <= te[idx[-1]])
    )

    if len(g) <= 2 * edge + window:
        continue

    for ch in range(2):

        # ------------------------------------------
        # 10.1 Linear interpolation
        # ------------------------------------------

        x = np.interp(
            tg[g],
            te[idx],
            raw[idx, ch]
        )

        resampled[g, ch] = x

        # ------------------------------------------
        # 10.2 Zero-phase band-pass filtering
        # ------------------------------------------

        y = sosfiltfilt(
            sos,
            x
        )

        # ------------------------------------------
        # 10.3 Moving RMS
        # ------------------------------------------

        mean_square = np.convolve(
            y * y,
            kernel,
            mode="same"
        )

        r = np.sqrt(
            np.maximum(mean_square, 0)
        )

        # ------------------------------------------
        # 10.4 Remove unreliable edge samples
        # ------------------------------------------

        good = g[edge:-edge]

        filtered[good, ch] = (
            y[edge:-edge]
        )

        rms[good, ch] = (
            r[edge:-edge]
        )


# ==================================================
# 11. Crop Processed EMG
# ==================================================

# Filter first, crop afterwards

mask = (
    (tg >= common_start)
    &
    (tg <= common_end)
)

t = tg[mask] - common_start

resampled = resampled[mask]

filtered = filtered[mask]

rms = rms[mask]


# ==================================================
# 12. Crop Raw Sensor Data
# ==================================================

# EMG
mask_emg = (
    (te >= common_start)
    &
    (te <= common_end)
)

raw = raw[mask_emg]

te = (
    te[mask_emg] - common_start
)

# Force
mask_force = (
    (tf >= common_start)
    &
    (tf <= common_end)
)

force = force.loc[mask_force]

tf = (
    tf[mask_force] - common_start
)

# VR
mask_vr = (
    (tv >= common_start)
    &
    (tv <= common_end)
)

vr = vr.loc[mask_vr]

tv = (
    tv[mask_vr] - common_start
)


# ==================================================
# 13. Processing Information
# ==================================================

valid = np.all(
    np.isfinite(rms),
    axis=1
)

print("\n========== EMG Processing ==========")

print(
    f"Common duration : {duration:.3f} s"
)

print(
    f"Resampling rate : {FS} Hz"
)

print(
    f"Band-pass       : "
    f"{LOW_HZ} - {HIGH_HZ} Hz"
)

print(
    f"RMS window      : "
    f"{window / FS * 1000:.2f} ms"
)

print(
    f"Valid RMS data  : "
    f"{np.mean(valid) * 100:.2f}%"
)

print(
    "Normalization   : OFF"
)

print(
    "Baseline removal: OFF"
)

print(
    "Coactivation    : OFF"
)

print("====================================")


# ==================================================
# 14. Save Processed EMG CSV
# ==================================================

processed = pd.DataFrame({

    "time_s": t,

    "ch1_resampled_mV": resampled[:, 0],
    "ch2_resampled_mV": resampled[:, 1],

    "ch1_filtered_mV": filtered[:, 0],
    "ch2_filtered_mV": filtered[:, 1],

    "ch1_rms_mV": rms[:, 0],
    "ch2_rms_mV": rms[:, 1],

    "valid": valid

})

processed.to_csv(
    OUT_DIR / "emg_processed.csv",
    index=False
)


# ==================================================
# 15. Plot Settings
# ==================================================

muscle_names = [
    "Biceps brachii",
    "Triceps brachii"
]

colors = [
    "tab:blue",
    "tab:orange"
]


# ==================================================
# 16. EMG Processing Comparison
# ==================================================

# Left column : Biceps
# Right column: Triceps

fig_emg, axes = plt.subplots(
    3,
    2,
    figsize=(15, 9),
    sharex=True,
    layout="constrained"
)

fig_emg.suptitle(
    f"EMG Processing - {TEST_NAME}",
    fontsize=16
)

for ch in range(2):

    # ----------------------------------------------
    # Raw EMG
    # ----------------------------------------------

    axes[0, ch].plot(
        te,
        raw[:, ch],
        color=colors[ch],
        linewidth=0.6
    )

    axes[0, ch].set_title(
        muscle_names[ch] + " - Raw EMG"
    )

    axes[0, ch].set_ylabel(
        "EMG (mV)"
    )

    # ----------------------------------------------
    # Filtered EMG
    # ----------------------------------------------

    axes[1, ch].plot(
        t,
        filtered[:, ch],
        color=colors[ch],
        linewidth=0.6
    )

    axes[1, ch].set_title(
        muscle_names[ch] + " - Filtered EMG"
    )

    axes[1, ch].set_ylabel(
        "EMG (mV)"
    )

    # ----------------------------------------------
    # RMS
    # ----------------------------------------------

    axes[2, ch].plot(
        t,
        rms[:, ch],
        color=colors[ch],
        linewidth=1.0
    )

    axes[2, ch].set_title(
        muscle_names[ch] + " - RMS"
    )

    axes[2, ch].set_ylabel(
        "RMS (mV)"
    )

    axes[2, ch].set_xlabel(
        "Time (s)"
    )


# Common plot settings
for ax in axes.flat:

    ax.set_xlim(
        0,
        duration
    )

    ax.grid(
        True,
        alpha=0.3
    )

fig_emg.savefig(
    FIG_DIR / "emg_processing.png",
    dpi=SAVE_DPI
)


# ==================================================
# 17. Multimodal Plot Function
# ==================================================

def plot_multimodal(
    filename,
    start_time,
    end_time
):

    fig, axes = plt.subplots(
        6,
        1,
        figsize=(15, 13),
        sharex=True,
        layout="constrained"
    )

    fig.suptitle(
        f"EMG RMS and Sensor Data - {TEST_NAME}",
        fontsize=16
    )

    # ----------------------------------------------
    # 17.1 Biceps RMS
    # ----------------------------------------------

    axes[0].plot(
        t,
        rms[:, 0],
        color="tab:blue",
        linewidth=1.0
    )

    axes[0].set_title(
        "CH1 - Biceps brachii RMS"
    )

    axes[0].set_ylabel(
        "RMS (mV)"
    )

    # ----------------------------------------------
    # 17.2 Triceps RMS
    # ----------------------------------------------

    axes[1].plot(
        t,
        rms[:, 1],
        color="tab:orange",
        linewidth=1.0
    )

    axes[1].set_title(
        "CH2 - Triceps brachii RMS"
    )

    axes[1].set_ylabel(
        "RMS (mV)"
    )

    # ----------------------------------------------
    # 17.3 Force
    # ----------------------------------------------

    for col in [
        "Fx_N",
        "Fy_N",
        "Fz_N"
    ]:

        axes[2].plot(
            tf,
            force[col],
            linewidth=0.9,
            label=col
        )

    axes[2].set_title(
        "Force (Sensor Frame)"
    )

    axes[2].set_ylabel(
        "Force (N)"
    )

    axes[2].legend(
        loc="upper right"
    )

    # ----------------------------------------------
    # 17.4 Torque
    # ----------------------------------------------

    for col in [
        "Mx_Nm",
        "My_Nm",
        "Mz_Nm"
    ]:

        axes[3].plot(
            tf,
            force[col],
            linewidth=0.9,
            label=col
        )

    axes[3].set_title(
        "Torque (Sensor Frame)"
    )

    axes[3].set_ylabel(
        "Torque (Nm)"
    )

    axes[3].legend(
        loc="upper right"
    )

    # ----------------------------------------------
    # 17.5 VR Position
    # ----------------------------------------------

    for col in [
        "x_m",
        "y_m",
        "z_m"
    ]:

        axes[4].plot(
            tv,
            vr[col],
            linewidth=0.9,
            label=col
        )

    axes[4].set_title(
        "VR Position (Original Frame)"
    )

    axes[4].set_ylabel(
        "Position (m)"
    )

    axes[4].legend(
        loc="upper right"
    )

    # ----------------------------------------------
    # 17.6 VR Orientation
    # ----------------------------------------------

    for col in [
        "qx",
        "qy",
        "qz",
        "qw"
    ]:

        axes[5].plot(
            tv,
            vr[col],
            linewidth=0.9,
            label=col
        )

    axes[5].set_title(
        "VR Orientation"
    )

    axes[5].set_ylabel(
        "Quaternion"
    )

    axes[5].set_xlabel(
        "Time (s)"
    )

    axes[5].legend(
        loc="upper right"
    )

    # ----------------------------------------------
    # Common time axis
    # ----------------------------------------------

    for ax in axes:

        ax.set_xlim(
            start_time,
            end_time
        )

        ax.grid(
            True,
            alpha=0.3
        )

    fig.savefig(
        FIG_DIR / filename,
        dpi=SAVE_DPI
    )

    return fig


# ==================================================
# 18. Full Multimodal Plot
# ==================================================

plot_multimodal(

    "emg_multimodal.png",

    0,

    duration

)


# ==================================================
# 19. Zoomed Multimodal Plot
# ==================================================

if 0 <= ZOOM_START < min(
    ZOOM_END,
    duration
):

    plot_multimodal(

        "emg_multimodal_zoom.png",

        ZOOM_START,

        min(ZOOM_END, duration)

    )


# ==================================================
# 20. Display Results
# ==================================================

print("\nProcessed data saved to:")

print(OUT_DIR)

print("\nFigures saved to:")

print(FIG_DIR)

if SHOW_FIGURES:

    plt.show()

else:

    plt.close("all")
