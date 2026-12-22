from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial.transform import Rotation, Slerp
from scipy.signal import find_peaks, peak_widths
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr


# ==================================================
# 1. Parameter Settings
# ==================================================

plt.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 14,
    "figure.titlesize": 24
})

BASE_DIR = Path(__file__).resolve().parent


# ==================================================
# Select Muscle Group
# ==================================================

# "upper_arm": Biceps and Triceps
# "forearm": FCR and ECRL

MUSCLE_GROUP = "forearm"


if MUSCLE_GROUP == "upper_arm":

    TRIALS = [
        ("test02", "Success", 61.0, 64.0),
        ("test03", "Success", 22.0, 25.0),
        ("test04", "Failure", 22.0, 25.0),
    ]

    WIPE_RANGES = {
        "test02": (22.0, 104.0),
        "test03": (2.18, 72.18),
        "test04": (2.0, 90.0),
    }

    MUSCLE_NAMES = ["Biceps", "Triceps"]

    HIGHLIGHT_REFERENCE_TRIAL = "test04"

    SELECTED_TRIALS = ["test03", "test04"]


elif MUSCLE_GROUP == "forearm":

    TRIALS = [
        ("test07", "Success", 62.0, 65.0),
        ("test08", "Success", 22.0, 25.0),
        ("test09", "Failure", 22.0, 25.0),
    ]

    WIPE_RANGES = {
        "test07": (3.5, 80.0),
        "test08": (3.0, 81.5),
        "test09": (2.5, 90.5),
    }

    MUSCLE_NAMES = ["FCR", "ECRL"]

    HIGHLIGHT_REFERENCE_TRIAL = "test09"

    SELECTED_TRIALS = ["test08", "test09"]


else:
    raise ValueError("Invalid MUSCLE_GROUP.")


SAVE_DPI = 300

SHOW_FIGURES = True

OUT_DIR = BASE_DIR / "comparison"

OUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. Force Transformation Parameters
# ==================================================

ENABLE_FORCE_TRANSFORMATION = True

MOUNT_ANGLE_DEG = 20.0

MOUNT_ROTATION_X_DEG = -90.0 + MOUNT_ANGLE_DEG

SENSOR_ROLL_DEG = -90.0

# Negative normal force represents compression.

NORMAL_FORCE_SIGN = 1.0

MAX_VR_GAP_S = 0.2


# ==================================================
# 3. Rudolph CCI Parameters
# ==================================================

CCI_REFERENCE_PERCENTILE = 95.0


# ==================================================
# 4. Pressing Event Detection Settings
# ==================================================

HIGHLIGHT_ENABLED = True

HIGHLIGHT_COLOR = "tab:red"
HIGHLIGHT_ALPHA = 0.15

HIGHLIGHT_BOUNDARIES = True

SHOW_PRESSING_PEAKS = False

PEAK_DETECTION_FS = 100.0

PEAK_SMOOTH_SIGMA_S = 0.025

MIN_PEAK_DISTANCE_S = 0.18

MIN_PEAK_WIDTH_S = 0.08

PEAK_PROMINENCE_RATIO = 0.25

PEAK_REL_HEIGHT = 0.70

MAX_PEAK_GAP_S = 0.05


# ==================================================
# 5. CCI Highlight Settings
# ==================================================

CCI_HIGHLIGHT_ENABLED = False

CCI_HIGHLIGHT_COLOR = "tab:blue"
CCI_HIGHLIGHT_ALPHA = 0.15

CCI_HIGHLIGHT_BOUNDARIES = False

SHOW_CCI_THRESHOLD = False

MAX_CCI_GAP_S = 0.05

HIGHLIGHT_RANGES = {}

CCI_HIGHLIGHT_RANGES = {}

PRESSING_EVENTS = {}


# ==================================================
# 6. Correlation Analysis Parameters
# ==================================================

ENABLE_CORRELATION_ANALYSIS = True

CORRELATION_FS = 100.0

MAX_LAG_S = 1.0

CORRELATION_MAX_GAP_S = 0.05

MIN_CORRELATION_SAMPLES = 200


# ==================================================
# 7. Additional CCI Analysis Parameters
# ==================================================

ENABLE_CCI_DISTRIBUTION = True

ENABLE_PEAK_ALIGNED_CCI = True

CCI_PLOT_FS = 100.0

# Time window before and after each normal-force peak.

CCI_PEAK_WINDOW_S = 0.40


# ==================================================
# 8. Statistics Helper Functions
# ==================================================

def finite_values(values):

    values = np.asarray(values, dtype=float)

    return values[np.isfinite(values)]


def finite_mean(values):

    values = finite_values(values)

    return np.mean(values) if len(values) else np.nan


def finite_percentile(values, percentile):

    values = finite_values(values)

    if len(values) == 0:
        return np.nan

    return np.percentile(values, percentile)


def finite_max(values):

    values = finite_values(values)

    return np.max(values) if len(values) else np.nan


def finite_min(values):

    values = finite_values(values)

    return np.min(values) if len(values) else np.nan


def trial_information(trial):

    return {
        "Trial": trial["name"],
        "Result": trial["result"],
        "Start_s": trial["start"],
        "End_s": trial["end"],
        "Duration_s": trial["duration"]
    }


def trial_title(trial):

    return (
        f"{trial['name']} - {trial['result']}\n"
        f"{trial['start']:.1f}-{trial['end']:.1f} s"
    )


def trial_color(trial):

    return (
        "green"
        if trial["result"] == "Success"
        else "red"
    )


def save_table(rows, filename, columns=None):

    pd.DataFrame(
        rows,
        columns=columns
    ).to_csv(
        OUT_DIR / filename,
        index=False,
        float_format="%.8f"
    )


# ==================================================
# 9. Fit Wiping Plane
# ==================================================

def fit_plane_svd(points):

    points = np.asarray(points, dtype=float)

    if len(points) < 3:
        raise ValueError("Not enough points for plane fitting.")

    if not np.all(np.isfinite(points)):
        raise ValueError("Invalid VR position data.")

    centroid = np.mean(points, axis=0)

    centered = points - centroid

    _, singular_values, vt = np.linalg.svd(
        centered,
        full_matrices=False
    )

    if singular_values[1] < 1e-8:
        raise ValueError("Degenerate wiping plane.")

    # Z': plane normal

    normal = vt[2].copy()

    if np.dot(normal, [0.0, 1.0, 0.0]) < 0:
        normal = -normal

    normal /= np.linalg.norm(normal)

    # X': projection of original X axis

    reference_x = np.array([1.0, 0.0, 0.0])

    e1 = (
        reference_x
        - np.dot(reference_x, normal) * normal
    )

    if np.linalg.norm(e1) < 1e-8:
        raise ValueError("Cannot define X' axis.")

    e1 /= np.linalg.norm(e1)

    # Y': in-plane direction

    e2 = np.cross(normal, e1)

    e2 /= np.linalg.norm(e2)

    R = np.column_stack([e1, e2, normal])

    return centroid, R


# ==================================================
# 10. Crop Data
# ==================================================

def crop_data(df, start, end):

    selected = df.loc[
        df["time_s"].between(start, end)
    ].copy()

    if selected.empty:
        raise ValueError(
            f"No data in interval {start}-{end} s."
        )

    selected["segment_time_s"] = (
        selected["time_s"] - start
    )

    return selected


# ==================================================
# 11. Load Trial Data
# ==================================================

def load_trial(test_name, result, start, end):

    trial_dir = BASE_DIR / "data" / test_name

    raw_dir = trial_dir / "raw"

    processed_dir = trial_dir / "processed"

    # Processed EMG

    emg = pd.read_csv(
        processed_dir / "emg_processed.csv"
    )

    # Raw force and VR

    force = pd.read_csv(
        raw_dir / "force.csv"
    )

    vr = pd.read_csv(
        raw_dir / "vr_right.csv"
    )

    # Original EMG timestamps

    emg_files = sorted(
        raw_dir.glob("*Calibrated_PC.csv")
    )

    if len(emg_files) != 1:
        raise ValueError(
            f"{test_name}: Invalid EMG file count."
        )

    raw_emg = pd.read_csv(
        emg_files[0],
        sep="\t",
        skiprows=[0, 2]
    )

    time_cols = [
        c for c in raw_emg.columns
        if c.endswith("TimestampSync_Unix_CAL")
    ]

    if len(time_cols) != 1:
        raise ValueError(
            f"{test_name}: EMG timestamp not found."
        )

    emg_ms = raw_emg[
        time_cols[0]
    ].to_numpy(dtype=float)

    force_ns = force[
        "timestamp_ns"
    ].to_numpy(dtype=np.int64)

    vr_ns = vr[
        "timestamp_ns"
    ].to_numpy(dtype=np.int64)

    # ----------------------------------------------
    # Common time origin
    # ----------------------------------------------

    t0_ns = min(
        int(round(emg_ms[0] * 1e6)),
        int(force_ns[0]),
        int(vr_ns[0])
    )

    te = (emg_ms - t0_ns / 1e6) / 1000

    tf = (force_ns - t0_ns) / 1e9

    tv = (vr_ns - t0_ns) / 1e9

    common_start = max(
        te[0], tf[0], tv[0]
    )

    common_end = min(
        te[-1], tf[-1], tv[-1]
    )

    duration = common_end - common_start

    if not 0 <= start < end <= duration:

        raise ValueError(
            f"{test_name}: Invalid segment "
            f"{start}-{end} s. "
            f"Available duration: {duration:.2f} s"
        )

    force["time_s"] = tf - common_start

    vr["time_s"] = tv - common_start

    # Processed EMG must already use the same
    # common time origin as the previous EMG script.

    force = force.loc[
        force["time_s"].between(0, duration)
    ].copy()

    vr = vr.loc[
        vr["time_s"].between(0, duration)
    ].copy()

    emg = emg.loc[
        emg["time_s"].between(0, duration)
    ].copy()

    force = force.sort_values("time_s")

    vr = vr.sort_values("time_s")

    emg = emg.sort_values("time_s")

    # ----------------------------------------------
    # Fit wiping plane
    # ----------------------------------------------

    wipe_start, wipe_end = WIPE_RANGES[test_name]

    wipe_start = max(0.0, wipe_start)

    wipe_end = min(duration, wipe_end)

    if wipe_end <= wipe_start:
        raise ValueError("Invalid wiping interval.")

    mask_wipe = vr["time_s"].between(
        wipe_start,
        wipe_end
    )

    points_wipe = vr.loc[
        mask_wipe,
        ["x_m", "y_m", "z_m"]
    ].to_numpy(dtype=float)

    centroid, R = fit_plane_svd(points_wipe)

    vr_xyz = vr[
        ["x_m", "y_m", "z_m"]
    ].to_numpy(dtype=float)

    points_rotated = (
        vr_xyz - centroid
    ) @ R

    vr["x_prime_m"] = points_rotated[:, 0]

    vr["y_prime_m"] = points_rotated[:, 1]

    vr["z_prime_m"] = points_rotated[:, 2]

    wipe_rotated = (
        points_wipe - centroid
    ) @ R

    plane_distance = wipe_rotated[:, 2]

    print(f"\n========== {test_name} ==========")

    print(
        f"Plane fitting interval: "
        f"{wipe_start:.3f}-{wipe_end:.3f} s"
    )

    print(f"Plane fitting points: {len(points_wipe)}")

    print("Plane centroid:")
    print(centroid)

    print("Plane normal:")
    print(R[:, 2])

    print("Rotation matrix:")
    print(R)

    print(
        f"Mean plane distance: "
        f"{np.mean(np.abs(plane_distance)) * 1000:.2f} mm"
    )

    print(
        f"RMS plane distance: "
        f"{np.sqrt(np.mean(plane_distance**2)) * 1000:.2f} mm"
    )

    # Keep full data

    vr_full = vr.copy()

    emg_full = emg.copy()

    force_full = force.copy()

    # Selected comparison segments

    emg = crop_data(emg, start, end)

    force = crop_data(force, start, end)

    vr = crop_data(vr, start, end)

    # Relative position

    for axis in ["x", "y", "z"]:

        col = f"{axis}_prime_m"

        vr[f"d{axis}_prime_m"] = (
            vr[col] - vr[col].iloc[0]
        )

    return {
        "name": test_name,
        "result": result,
        "start": start,
        "end": end,
        "duration": end - start,

        "emg": emg,
        "force": force,
        "vr": vr,

        "emg_full": emg_full,
        "force_full": force_full,
        "vr_full": vr_full,

        "wipe_start": wipe_start,
        "wipe_end": wipe_end,

        "R_plane": R,
        "plane_centroid": centroid
    }


# ==================================================
# 12. Load All Trials
# ==================================================

data = [
    load_trial(*trial)
    for trial in TRIALS
]

max_duration = max(
    trial["duration"]
    for trial in data
)


# ==================================================
# 13. Original Statistics
# ==================================================

statistics = []

for trial in data:

    emg = trial["emg"]

    force = trial["force"]

    vr = trial["vr"]

    ch1 = emg["ch1_rms_mV"].to_numpy()

    ch2 = emg["ch2_rms_mV"].to_numpy()

    fx = force["Fx_N"].to_numpy()

    fy = force["Fy_N"].to_numpy()

    fz = force["Fz_N"].to_numpy()

    my = force["My_Nm"].to_numpy()

    force_norm = np.sqrt(
        fx**2 + fy**2 + fz**2
    )

    minus_fz = -fz

    valid = (
        np.isfinite(ch1)
        & np.isfinite(ch2)
    )

    if not valid.any():

        raise ValueError(
            f"{trial['name']}: No valid RMS data."
        )

    row = trial_information(trial)

    row.update({

        "CH1_RMS_mean_mV": finite_mean(ch1),
        "CH1_RMS_P95_mV": finite_percentile(ch1, 95),
        "CH1_RMS_max_mV": finite_max(ch1),

        "CH2_RMS_mean_mV": finite_mean(ch2),
        "CH2_RMS_P95_mV": finite_percentile(ch2, 95),
        "CH2_RMS_max_mV": finite_max(ch2),

        "Minus_Fz_mean_N": finite_mean(minus_fz),
        "Minus_Fz_P95_N": finite_percentile(minus_fz, 95),
        "Minus_Fz_max_N": finite_max(minus_fz),

        "Force_norm_mean_N": finite_mean(force_norm),
        "Force_norm_P95_N": finite_percentile(force_norm, 95),

        "Abs_My_mean_Nm": finite_mean(np.abs(my)),
        "Abs_My_max_Nm": finite_max(np.abs(my)),

        "EMG_valid_percent": valid.mean() * 100,

        "X_prime_range_m":
            vr["x_prime_m"].max()
            - vr["x_prime_m"].min(),

        "Y_prime_range_m":
            vr["y_prime_m"].max()
            - vr["y_prime_m"].min(),

        "Z_prime_range_m":
            vr["z_prime_m"].max()
            - vr["z_prime_m"].min()
    })

    statistics.append(row)


summary = pd.DataFrame(statistics)

summary.to_csv(
    OUT_DIR / "trial_statistics.csv",
    index=False,
    float_format="%.6f"
)

print("\n========== Trial Statistics ==========")

print(
    summary.round(4).to_string(index=False)
)


# ==================================================
# 14. Original Multimodal Figure
# ==================================================

fig, axes = plt.subplots(
    6,
    len(data),
    figsize=(18, 13),
    sharex=True,
    sharey="row",
    squeeze=False,
    layout="constrained"
)

fig.suptitle(
    "Successful vs Failed Wiping"
)

for j, trial in enumerate(data):

    emg = trial["emg"]

    force = trial["force"]

    vr = trial["vr"]

    te = emg["segment_time_s"]

    tf = force["segment_time_s"]

    tv = vr["segment_time_s"]

    # RMS CH1

    axes[0, j].plot(
        te,
        emg["ch1_rms_mV"],
        color="tab:blue",
        linewidth=1.5
    )

    axes[0, j].set_title(
        trial_title(trial),
        color=trial_color(trial)
    )

    # RMS CH2

    axes[1, j].plot(
        te,
        emg["ch2_rms_mV"],
        color="tab:orange",
        linewidth=1.5
    )

    # Measured force

    for col, color, label in zip(
        ["Fx_N", "Fy_N", "Fz_N"],
        ["tab:blue", "tab:orange", "tab:green"],
        [r"$F_x$", r"$F_y$", r"$F_z$"]
    ):

        axes[2, j].plot(
            tf,
            force[col],
            color=color,
            linewidth=1.5,
            label=label
        )

    axes[2, j].legend(
        loc="upper right"
    )

    # Negative Fz

    axes[3, j].plot(
        tf,
        -force["Fz_N"],
        color="tab:green",
        linewidth=1.5
    )

    # Torque

    axes[4, j].plot(
        tf,
        force["My_Nm"],
        color="tab:orange",
        linewidth=1.5
    )

    # Relative position

    for col, color, label in zip(
        ["dx_prime_m", "dy_prime_m", "dz_prime_m"],
        ["tab:blue", "tab:orange", "tab:green"],
        [r"$\Delta X'$", r"$\Delta Y'$", r"$\Delta Z'$"]
    ):

        axes[5, j].plot(
            tv,
            vr[col],
            color=color,
            linewidth=1.5,
            label=label
        )

    axes[5, j].axhline(
        0,
        color="gray",
        linestyle="--",
        alpha=0.5
    )

    axes[5, j].legend(
        loc="upper right"
    )

    for i in range(6):

        axes[i, j].grid(
            True,
            alpha=0.3
        )

        axes[i, j].set_xlim(
            0,
            max_duration
        )

    axes[5, j].set_xlabel(
        "Segment Time (s)"
    )


labels = [
    f"{MUSCLE_NAMES[0]}\nRMS\n(mV)",
    f"{MUSCLE_NAMES[1]}\nRMS\n(mV)",
    "Force\n(N)",
    "-Fz\n(N)",
    "My\n(Nm)",
    "Relative Position\n(m)"
]

for i, label in enumerate(labels):

    axes[i, 0].set_ylabel(label)

axes[0, 0].set_ylim(bottom=0)

axes[1, 0].set_ylim(bottom=0)

fig.align_ylabels(axes[:, 0])

fig.savefig(
    OUT_DIR / "trial_comparison.png",
    dpi=SAVE_DPI
)


# ==================================================
# 15. Bar Chart Helper
# ==================================================

def plot_bar_statistics(
    table,
    metrics,
    title,
    filename
):

    fig_bar, bar_axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
        layout="constrained"
    )

    fig_bar.suptitle(title)

    colors = np.array([
        "tab:blue"
        if result == "Success"
        else "tab:red"
        for result in table["Result"]
    ])

    for ax, (col, name, unit) in zip(
        bar_axes.flat,
        metrics
    ):

        values = table[col].to_numpy(dtype=float)

        x = np.arange(len(values))

        valid = np.isfinite(values)

        bars = ax.bar(
            x[valid],
            values[valid],
            color=colors[valid],
            width=0.55
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4
        )

        ax.set_xticks(
            x,
            table["Trial"]
        )

        for k in np.where(~valid)[0]:

            ax.text(
                k,
                0,
                "N/A",
                ha="center",
                va="bottom"
            )

        ax.set_title(name)

        ax.set_ylabel(unit)

        ax.axhline(
            0,
            color="gray",
            linewidth=0.8
        )

        ax.grid(
            True,
            axis="y",
            alpha=0.3
        )

        ax.margins(y=0.2)

    fig_bar.savefig(
        OUT_DIR / filename,
        dpi=SAVE_DPI
    )


# ==================================================
# 16. Original Bar Chart
# ==================================================

plot_bar_statistics(
    summary,
    [
        (
            "CH1_RMS_mean_mV",
            f"{MUSCLE_NAMES[0]} RMS",
            "RMS (mV)"
        ),
        (
            "CH2_RMS_mean_mV",
            f"{MUSCLE_NAMES[1]} RMS",
            "RMS (mV)"
        ),
        (
            "Minus_Fz_mean_N",
            "Mean -Fz (Sensor Frame)",
            "Force (N)"
        ),
        (
            "Force_norm_mean_N",
            "Mean Resultant Force",
            "Force (N)"
        )
    ],
    "Comparison of Mean Values",
    "trial_statistics.png"
)


# ==================================================
# 17. Save Original Segments
# ==================================================

for trial in data:

    name = trial["name"]

    for sensor in ["emg", "force", "vr"]:

        trial[sensor].to_csv(
            OUT_DIR / f"{name}_{sensor}_segment.csv",
            index=False
        )


# ==================================================
# 18. Dynamic Force Coordinate Transformation
# ==================================================

def estimate_plane_force(trial, force_input=None):

    if force_input is None:

        force = trial["force"].copy()

    else:

        force = force_input.copy()

    vr = trial["vr_full"]

    R_plane = trial["R_plane"]

    # ----------------------------------------------
    # Fixed sensor-to-grip mounting rotation
    # ----------------------------------------------

    R_mount = (
        Rotation.from_euler(
            "x",
            MOUNT_ROTATION_X_DEG,
            degrees=True
        )
        *
        Rotation.from_euler(
            "z",
            SENSOR_ROLL_DEG,
            degrees=True
        )
    )

    # ----------------------------------------------
    # VR timestamps and quaternion
    # ----------------------------------------------

    vr_time = vr["time_s"].to_numpy(dtype=float)

    quat = vr[
        ["qx", "qy", "qz", "qw"]
    ].to_numpy(dtype=float)

    quat_norm = np.linalg.norm(
        quat,
        axis=1
    )

    valid_quat = (
        np.isfinite(vr_time)
        & np.isfinite(quat).all(axis=1)
        & (quat_norm > 1e-8)
    )

    vr_time = vr_time[valid_quat]

    quat = quat[valid_quat]

    vr_time, idx = np.unique(
        vr_time,
        return_index=True
    )

    quat = quat[idx]

    if len(vr_time) < 2:

        raise ValueError(
            f"{trial['name']}: "
            "Not enough valid VR orientations."
        )

    quat /= np.linalg.norm(
        quat,
        axis=1,
        keepdims=True
    )

    vr_rotation = Rotation.from_quat(quat)

    # ----------------------------------------------
    # Force timestamps and original force
    # ----------------------------------------------

    force_time = force[
        "time_s"
    ].to_numpy(dtype=float)

    force_sensor = force[
        ["Fx_N", "Fy_N", "Fz_N"]
    ].to_numpy(dtype=float)

    # ----------------------------------------------
    # Check interpolation gaps
    # ----------------------------------------------

    right_idx = np.searchsorted(
        vr_time,
        force_time,
        side="right"
    )

    right_idx = np.clip(
        right_idx,
        1,
        len(vr_time) - 1
    )

    left_idx = right_idx - 1

    interpolation_gap = (
        vr_time[right_idx]
        - vr_time[left_idx]
    )

    valid = (
        np.isfinite(force_time)
        & (force_time >= vr_time[0])
        & (force_time <= vr_time[-1])
        & (interpolation_gap <= MAX_VR_GAP_S)
        & np.isfinite(force_sensor).all(axis=1)
    )

    force_grip = np.full(
        (len(force), 3),
        np.nan
    )

    force_world = np.full(
        (len(force), 3),
        np.nan
    )

    force_plane = np.full(
        (len(force), 3),
        np.nan
    )

    inclination = np.full(
        len(force),
        np.nan
    )

    # ----------------------------------------------
    # Real-time quaternion interpolation
    # ----------------------------------------------

    if valid.any():

        slerp = Slerp(
            vr_time,
            vr_rotation
        )

        rotation_at_force_time = slerp(
            force_time[valid]
        )

        # Sensor -> Grip

        force_grip[valid] = R_mount.apply(
            force_sensor[valid]
        )

        # Grip -> VR World

        force_world[valid] = (
            rotation_at_force_time.apply(
                force_grip[valid]
            )
        )

        # VR World -> Estimated table plane

        force_plane[valid] = (
            force_world[valid] @ R_plane
        )

        # Tool inclination relative to table plane

        sensor_z_in_grip = R_mount.apply(
            [0.0, 0.0, 1.0]
        )

        tool_axis_world = (
            rotation_at_force_time.apply(
                np.tile(
                    sensor_z_in_grip,
                    (valid.sum(), 1)
                )
            )
        )

        inclination[valid] = np.degrees(
            np.arcsin(
                np.clip(
                    np.abs(
                        tool_axis_world @ R_plane[:, 2]
                    ),
                    0,
                    1
                )
            )
        )

    # ----------------------------------------------
    # Save transformed components
    # ----------------------------------------------

    force["Fx_grip_N"] = force_grip[:, 0]

    force["Fy_grip_N"] = force_grip[:, 1]

    force["Fz_grip_N"] = force_grip[:, 2]

    force["Fx_world_N"] = force_world[:, 0]

    force["Fy_world_N"] = force_world[:, 1]

    force["Fz_world_N"] = force_world[:, 2]

    force["Fx_prime_N"] = force_plane[:, 0]

    force["Fy_prime_N"] = force_plane[:, 1]

    force["Fz_prime_N"] = force_plane[:, 2]

    # Signed normal force

    force["Normal_est_N"] = (
        NORMAL_FORCE_SIGN
        * force["Fz_prime_N"]
    )

    # Positive compression direction

    force["Pressing_force_N"] = (
        -force["Fz_prime_N"]
    )

    # Tangential force

    force["Tangential_est_N"] = np.hypot(
        force["Fx_prime_N"],
        force["Fy_prime_N"]
    )

    force["Minus_Fz_N"] = -force["Fz_N"]

    force["Resultant_N"] = np.linalg.norm(
        force_sensor,
        axis=1
    )

    force["Resultant_transformed_N"] = np.linalg.norm(
        force_plane,
        axis=1
    )

    force["Force_transform_valid"] = valid

    force["VR_interpolation_gap_s"] = np.where(
        valid,
        interpolation_gap,
        np.nan
    )

    force["Tool_inclination_deg"] = inclination

    # ----------------------------------------------
    # Numerical validation
    # ----------------------------------------------

    print(
        f"\n========== {trial['name']} "
        "Force Transformation =========="
    )

    print(
        f"Mount rotation X: "
        f"{MOUNT_ROTATION_X_DEG:.1f} deg"
    )

    print(
        f"Sensor roll: "
        f"{SENSOR_ROLL_DEG:.1f} deg"
    )

    print(
        f"Valid samples: "
        f"{valid.mean() * 100:.2f}%"
    )

    if valid.any():

        error = np.abs(
            force.loc[valid, "Resultant_N"]
            - force.loc[
                valid,
                "Resultant_transformed_N"
            ]
        )

        print(
            f"Force magnitude preservation error: "
            f"{error.max():.10f} N"
        )

        print(
            f"Median tool inclination: "
            f"{np.nanmedian(inclination):.2f} deg"
        )

    else:

        print("WARNING: No valid force/VR pairs.")

    return force


# ==================================================
# 19. Shared EMG Normalization Reference
# ==================================================

def get_cci_reference(trials):

    pooled = []

    for trial in trials:

        emg = trial["emg_full"]

        mask = emg["time_s"].between(
            trial["wipe_start"],
            trial["wipe_end"]
        )

        values = emg.loc[
            mask,
            ["ch1_rms_mV", "ch2_rms_mV"]
        ].to_numpy(dtype=float)

        valid = np.all(
            np.isfinite(values)
            & (values >= 0),
            axis=1
        )

        if not valid.any():

            raise ValueError(
                f"{trial['name']}: "
                "No valid EMG reference data."
            )

        pooled.append(values[valid])

    pooled = np.concatenate(
        pooled,
        axis=0
    )

    refs = np.percentile(
        pooled,
        CCI_REFERENCE_PERCENTILE,
        axis=0
    )

    if (
        np.any(~np.isfinite(refs))
        or np.any(refs <= 0)
    ):

        raise ValueError(
            "Invalid EMG normalization reference."
        )

    return refs


# ==================================================
# 20. Rudolph Co-contraction Index
# ==================================================

def calculate_rudolph_cci(emg, refs):

    result = emg.copy()

    rms = result[
        ["ch1_rms_mV", "ch2_rms_mV"]
    ].to_numpy(dtype=float)

    normalized = rms / refs

    valid = np.all(
        np.isfinite(normalized)
        & (normalized >= 0),
        axis=1
    )

    normalized[~valid] = np.nan

    a1 = normalized[:, 0]

    a2 = normalized[:, 1]

    low = np.minimum(a1, a2)

    high = np.maximum(a1, a2)

    cci = np.full(
        len(result),
        np.nan
    )

    cci[valid & (high == 0)] = 0.0

    nonzero = (
        valid
        & (high > 0)
    )

    # Rudolph CCI

    cci[nonzero] = (
        low[nonzero]
        / high[nonzero]
    ) * (
        a1[nonzero]
        + a2[nonzero]
    )

    result["ch1_rms_normalized"] = a1

    result["ch2_rms_normalized"] = a2

    result["rudolph_cci"] = cci

    return result


# ==================================================
# 21. Time Series Interpolation
# ==================================================

def interpolate_valid_data(
    time,
    values,
    target_time,
    max_gap
):

    t = np.asarray(
        time,
        dtype=float
    )

    y = np.asarray(
        values,
        dtype=float
    )

    target_time = np.asarray(
        target_time,
        dtype=float
    )

    valid_time = np.isfinite(t)

    t = t[valid_time]

    y = y[valid_time]

    order = np.argsort(
        t,
        kind="stable"
    )

    t = t[order]

    y = y[order]

    t, idx = np.unique(
        t,
        return_index=True
    )

    y = y[idx]

    result = np.full(
        len(target_time),
        np.nan
    )

    if len(t) == 0:

        return result

    right = np.searchsorted(
        t,
        target_time,
        side="left"
    )

    right_safe = np.clip(
        right,
        0,
        len(t) - 1
    )

    exact = (
        (right < len(t))
        & np.isclose(
            t[right_safe],
            target_time,
            atol=1e-9,
            rtol=0
        )
    )

    result[exact] = y[
        right_safe[exact]
    ]

    between = (
        ~exact
        & (right > 0)
        & (right < len(t))
    )

    idx = np.flatnonzero(between)

    left_idx = right[idx] - 1

    right_idx = right[idx]

    gap = (
        t[right_idx]
        - t[left_idx]
    )

    valid = (
        (gap > 0)
        & (gap <= max_gap)
        & np.isfinite(y[left_idx])
        & np.isfinite(y[right_idx])
    )

    idx = idx[valid]

    left_idx = left_idx[valid]

    right_idx = right_idx[valid]

    weight = (
        target_time[idx] - t[left_idx]
    ) / (
        t[right_idx] - t[left_idx]
    )

    result[idx] = (
        y[left_idx]
        + weight * (
            y[right_idx] - y[left_idx]
        )
    )

    return result


# ==================================================
# 22. Detect Continuous Valid Regions
# ==================================================

def get_valid_regions(valid):

    valid = np.asarray(
        valid,
        dtype=bool
    )

    padded = np.r_[
        False,
        valid,
        False
    ].astype(int)

    change = np.diff(padded)

    starts = np.flatnonzero(
        change == 1
    )

    ends = np.flatnonzero(
        change == -1
    )

    return list(
        zip(starts, ends)
    )


# ==================================================
# 23. Detect Pressing Events
# ==================================================

def detect_pressing_events(
    time,
    pressing_force
):

    time = np.asarray(
        time,
        dtype=float
    )

    pressing_force = np.asarray(
        pressing_force,
        dtype=float
    )

    valid_time = np.isfinite(time)

    if valid_time.sum() < 3:

        return [], np.nan

    dt = 1.0 / PEAK_DETECTION_FS

    t_start = time[valid_time].min()

    t_end = time[valid_time].max()

    n_samples = int(
        np.floor(
            (t_end - t_start) / dt
        )
    ) + 1

    uniform_time = (
        t_start
        + np.arange(n_samples) * dt
    )

    # ----------------------------------------------
    # Resampling for event detection only
    # ----------------------------------------------

    force_uniform = interpolate_valid_data(
        time,
        pressing_force,
        uniform_time,
        MAX_PEAK_GAP_S
    )

    valid = np.isfinite(
        force_uniform
    )

    if valid.sum() < 3:

        return [], np.nan

    # ----------------------------------------------
    # Smooth continuous valid regions separately
    # ----------------------------------------------

    force_smooth = np.full(
        len(force_uniform),
        np.nan
    )

    sigma = (
        PEAK_SMOOTH_SIGMA_S
        * PEAK_DETECTION_FS
    )

    regions = get_valid_regions(valid)

    for i_start, i_end in regions:

        values = force_uniform[
            i_start:i_end
        ]

        if len(values) < 3:

            continue

        if sigma > 0:

            smooth = gaussian_filter1d(
                values,
                sigma=sigma,
                mode="nearest"
            )

        else:

            smooth = values.copy()

        force_smooth[
            i_start:i_end
        ] = smooth

    smooth_valid = finite_values(
        force_smooth
    )

    if len(smooth_valid) < 3:

        return [], np.nan

    # ----------------------------------------------
    # Adaptive peak prominence
    # ----------------------------------------------

    p10 = np.percentile(
        smooth_valid,
        10
    )

    p90 = np.percentile(
        smooth_valid,
        90
    )

    force_range = p90 - p10

    if force_range <= 1e-8:

        return [], np.nan

    min_prominence = (
        PEAK_PROMINENCE_RATIO
        * force_range
    )

    min_distance = max(
        1,
        int(
            round(
                MIN_PEAK_DISTANCE_S
                * PEAK_DETECTION_FS
            )
        )
    )

    min_width = max(
        1,
        MIN_PEAK_WIDTH_S
        * PEAK_DETECTION_FS
    )

    events = []

    # ----------------------------------------------
    # Detect major peaks
    # ----------------------------------------------

    for i_start, i_end in get_valid_regions(
        np.isfinite(force_smooth)
    ):

        y = force_smooth[
            i_start:i_end
        ]

        t = uniform_time[
            i_start:i_end
        ]

        if len(y) < 3:

            continue

        peaks, properties = find_peaks(
            y,
            distance=min_distance,
            prominence=min_prominence,
            width=min_width,
            rel_height=0.5
        )

        if len(peaks) == 0:

            continue

        # ------------------------------------------
        # Estimate left/right peak boundaries
        # ------------------------------------------

        widths, width_heights, left_ips, right_ips = (
            peak_widths(
                y,
                peaks,
                rel_height=PEAK_REL_HEIGHT,
                prominence_data=(
                    properties["prominences"],
                    properties["left_bases"],
                    properties["right_bases"]
                )
            )
        )

        # Prevent neighboring events from overlapping.

        for k in range(len(peaks) - 1):

            if right_ips[k] > left_ips[k + 1]:

                left_peak = peaks[k]

                right_peak = peaks[k + 1]

                valley = (
                    left_peak
                    + np.argmin(
                        y[left_peak:right_peak + 1]
                    )
                )

                right_ips[k] = min(
                    right_ips[k],
                    valley
                )

                left_ips[k + 1] = max(
                    left_ips[k + 1],
                    valley
                )

        sample_index = np.arange(
            len(t)
        )

        # ------------------------------------------
        # Convert boundaries to timestamps
        # ------------------------------------------

        for k, peak in enumerate(peaks):

            if not (
                left_ips[k] < peak < right_ips[k]
            ):

                continue

            if (
                left_ips[k] <= 0
                or right_ips[k] >= len(t) - 1
            ):

                continue

            event_start = np.interp(
                left_ips[k],
                sample_index,
                t
            )

            event_end = np.interp(
                right_ips[k],
                sample_index,
                t
            )

            peak_time = t[peak]

            if event_end <= event_start:

                continue

            events.append({

                "start": float(event_start),

                "peak": float(peak_time),

                "end": float(event_end),

                "peak_force_smoothed":
                    float(y[peak]),

                "prominence":
                    float(
                        properties["prominences"][k]
                    ),

                "duration":
                    float(
                        event_end - event_start
                    )
            })

    events.sort(
        key=lambda event: event["start"]
    )

    return events, min_prominence


# ==================================================
# 24. Crop Pressing Events
# ==================================================

def crop_pressing_events(
    events,
    segment_start,
    segment_end
):

    selected_events = []

    for event in events:

        start = max(
            event["start"],
            segment_start
        )

        end = min(
            event["end"],
            segment_end
        )

        if end <= start:

            continue

        selected_events.append({

            "start":
                start - segment_start,

            "end":
                end - segment_start,

            "peak":
                event["peak"] - segment_start,

            "peak_force_smoothed":
                event["peak_force_smoothed"],

            "prominence":
                event["prominence"],

            "full_start":
                event["start"],

            "full_end":
                event["end"],

            "full_peak":
                event["peak"],

            "duration":
                end - start,

            "full_duration":
                event["duration"],

            "partial_event": (
                event["start"] < segment_start
                or event["end"] > segment_end
            )
        })

    return selected_events


# ==================================================
# 25. Detect CCI Intervals Above Threshold
# ==================================================

def detect_intervals(
    time,
    values,
    threshold,
    max_gap
):

    t = np.asarray(
        time,
        dtype=float
    )

    y = np.asarray(
        values,
        dtype=float
    )

    ranges = []

    for i in range(len(t) - 1):

        t1, t2 = t[i:i + 2]

        y1, y2 = y[i:i + 2]

        if not np.all(
            np.isfinite([t1, t2, y1, y2])
        ):

            continue

        if not 0 < t2 - t1 <= max_gap:

            continue

        above1 = y1 > threshold

        above2 = y2 > threshold

        if not (above1 or above2):

            continue

        start = t1

        end = t2

        # Interpolated threshold crossing

        if above1 != above2:

            crossing = t1 + (
                (threshold - y1)
                / (y2 - y1)
            ) * (t2 - t1)

            if above1:

                end = crossing

            else:

                start = crossing

        if end <= start:

            continue

        if (
            ranges
            and above1
            and np.isclose(
                ranges[-1][1],
                start,
                atol=1e-9,
                rtol=0
            )
        ):

            ranges[-1] = (
                ranges[-1][0],
                end
            )

        else:

            ranges.append(
                (start, end)
            )

    return ranges


# ==================================================
# 26. Intersect Red and Blue Intervals
# ==================================================

def intersect_intervals(
    ranges_a,
    ranges_b
):

    intersections = []

    i = 0

    j = 0

    while (
        i < len(ranges_a)
        and j < len(ranges_b)
    ):

        a_start, a_end = ranges_a[i]

        b_start, b_end = ranges_b[j]

        start = max(a_start, b_start)

        end = min(a_end, b_end)

        if end > start:

            intersections.append(
                (start, end)
            )

        if a_end < b_end:

            i += 1

        else:

            j += 1

    return intersections


def interval_duration(ranges):

    return sum(
        end - start
        for start, end in ranges
    )


# ==================================================
# 27. Calculate Highlight Intervals
# ==================================================

def calculate_highlight_intervals(
    force_est_data,
    cci_data
):

    reference_cci_trial = next(
        (
            trial
            for trial in cci_data
            if trial["name"]
            == HIGHLIGHT_REFERENCE_TRIAL
        ),
        None
    )

    if reference_cci_trial is None:

        raise ValueError(
            "Reference failure trial not found."
        )

    cci_threshold = finite_max(
        reference_cci_trial["emg"]["rudolph_cci"]
    )

    if (
        not np.isfinite(cci_threshold)
        or cci_threshold < 0
    ):

        raise ValueError(
            "Invalid CCI threshold."
        )

    print(
        "\n========== CCI Threshold =========="
    )

    print(
        f"Reference trial: "
        f"{HIGHLIGHT_REFERENCE_TRIAL}"
    )

    print(
        f"Reference segment: "
        f"{reference_cci_trial['start']:.2f}-"
        f"{reference_cci_trial['end']:.2f} s"
    )

    print(
        f"CCI threshold: {cci_threshold:.4f}"
    )

    HIGHLIGHT_RANGES.clear()

    CCI_HIGHLIGHT_RANGES.clear()

    PRESSING_EVENTS.clear()

    pressing_event_rows = []

    cci_interval_rows = []

    overlap_interval_rows = []

    pressing_summary_rows = []

    cci_summary_rows = []

    combined_summary_rows = []

    for force_trial, cci_trial in zip(
        force_est_data,
        cci_data
    ):

        name = force_trial["name"]

        duration = force_trial["duration"]

        force = force_trial["force"]

        force_full = force_trial["force_full"]

        emg = cci_trial["emg"]

        # Detect peaks in full wiping interval.

        events_full, min_prominence = (
            detect_pressing_events(
                force_full["time_s"],
                force_full["Pressing_force_N"]
            )
        )

        # Crop to selected 3-second window.

        events = crop_pressing_events(
            events_full,
            force_trial["start"],
            force_trial["end"]
        )

        force_ranges = [
            (
                event["start"],
                event["end"]
            )
            for event in events
        ]

        cci_ranges = detect_intervals(
            time=emg["segment_time_s"],
            values=emg["rudolph_cci"],
            threshold=cci_threshold,
            max_gap=MAX_CCI_GAP_S
        )

        overlap_ranges = intersect_intervals(
            force_ranges,
            cci_ranges
        )

        HIGHLIGHT_RANGES[name] = force_ranges

        CCI_HIGHLIGHT_RANGES[name] = cci_ranges

        PRESSING_EVENTS[name] = events

        pressing_duration = interval_duration(
            force_ranges
        )

        cci_duration = interval_duration(
            cci_ranges
        )

        overlap_duration = interval_duration(
            overlap_ranges
        )

        # Calculate CCI inside/outside events.

        emg_time = emg[
            "segment_time_s"
        ].to_numpy(dtype=float)

        cci_values = emg[
            "rudolph_cci"
        ].to_numpy(dtype=float)

        valid_cci = np.isfinite(
            cci_values
        )

        inside_event = np.zeros(
            len(emg),
            dtype=bool
        )

        for t1, t2 in force_ranges:

            inside_event |= (
                (emg_time >= t1)
                & (emg_time <= t2)
            )

        force_at_emg_time = interpolate_valid_data(
            force["segment_time_s"],
            force["Pressing_force_N"],
            emg_time,
            MAX_PEAK_GAP_S
        )

        valid_joint = (
            valid_cci
            & np.isfinite(force_at_emg_time)
        )

        mean_cci_inside = finite_mean(
            cci_values[
                inside_event & valid_joint
            ]
        )

        mean_cci_outside = finite_mean(
            cci_values[
                ~inside_event & valid_joint
            ]
        )

        print(f"\n========== {name} ==========")

        print(
            f"Minimum peak prominence: "
            f"{min_prominence:.3f} N"
        )

        print(
            f"Pressing events in full wiping interval: "
            f"{len(events_full)}"
        )

        print(
            f"Pressing events in selected segment: "
            f"{len(events)}"
        )

        print(
            f"Pressing-event duration: "
            f"{pressing_duration:.3f} s"
        )

        print(
            f"Pressing-event percentage: "
            f"{pressing_duration / duration * 100:.2f}%"
        )

        print(
            f"High CCI duration: "
            f"{cci_duration:.3f} s"
        )

        print(
            f"Overlap duration: "
            f"{overlap_duration:.3f} s"
        )

        print(
            f"Mean CCI inside pressing events: "
            f"{mean_cci_inside:.4f}"
        )

        print(
            f"Mean CCI outside pressing events: "
            f"{mean_cci_outside:.4f}"
        )

        # Save pressing events.

        for k, event in enumerate(
            events,
            start=1
        ):

            pressing_event_rows.append({

                "Trial": name,

                "Result": force_trial["result"],

                "Event": k,

                "Segment_start_s":
                    event["start"],

                "Segment_peak_s":
                    event["peak"],

                "Segment_end_s":
                    event["end"],

                "Trial_start_s":
                    event["start"]
                    + force_trial["start"],

                "Trial_peak_s":
                    event["full_peak"],

                "Trial_end_s":
                    event["end"]
                    + force_trial["start"],

                "Full_event_start_s":
                    event["full_start"],

                "Full_event_end_s":
                    event["full_end"],

                "Duration_s":
                    event["duration"],

                "Full_event_duration_s":
                    event["full_duration"],

                "Peak_force_smoothed_N":
                    event["peak_force_smoothed"],

                "Peak_prominence_N":
                    event["prominence"],

                "Partial_event":
                    event["partial_event"]
            })

        # Save high CCI intervals.

        for k, (t1, t2) in enumerate(
            cci_ranges,
            start=1
        ):

            cci_interval_rows.append({

                "Trial": name,

                "Result": force_trial["result"],

                "Interval": k,

                "Segment_start_s": t1,

                "Segment_end_s": t2,

                "Trial_start_s":
                    force_trial["start"] + t1,

                "Trial_end_s":
                    force_trial["start"] + t2,

                "Duration_s": t2 - t1,

                "CCI_threshold": cci_threshold
            })

        # Save overlapping intervals.

        for k, (t1, t2) in enumerate(
            overlap_ranges,
            start=1
        ):

            overlap_interval_rows.append({

                "Trial": name,

                "Result": force_trial["result"],

                "Interval": k,

                "Segment_start_s": t1,

                "Segment_end_s": t2,

                "Trial_start_s":
                    force_trial["start"] + t1,

                "Trial_end_s":
                    force_trial["start"] + t2,

                "Duration_s": t2 - t1
            })

        pressing_summary_rows.append({

            "Trial": name,

            "Result": force_trial["result"],

            "Minimum_peak_prominence_N":
                min_prominence,

            "Number_of_events":
                len(events),

            "Number_of_full_wiping_events":
                len(events_full),

            "Total_pressing_duration_s":
                pressing_duration,

            "Segment_duration_s":
                duration,

            "Pressing_percentage":
                pressing_duration / duration * 100,

            "Mean_peak_force_smoothed_N":
                finite_mean([
                    event["peak_force_smoothed"]
                    for event in events
                    if not event["partial_event"]
                ]),

            "Mean_event_duration_s":
                finite_mean([
                    event["full_duration"]
                    for event in events
                    if not event["partial_event"]
                ]),

            "Valid_force_sample_percent":
                force["Force_transform_valid"].mean() * 100
        })

        cci_summary_rows.append({

            "Trial": name,

            "Result": force_trial["result"],

            "Reference_trial":
                HIGHLIGHT_REFERENCE_TRIAL,

            "CCI_threshold":
                cci_threshold,

            "CCI_mean":
                finite_mean(cci_values),

            "CCI_max":
                finite_max(cci_values),

            "Number_of_intervals":
                len(cci_ranges),

            "Total_high_CCI_duration_s":
                cci_duration,

            "Segment_duration_s":
                duration,

            "High_CCI_percentage":
                cci_duration / duration * 100,

            "Valid_CCI_sample_percent":
                valid_cci.mean() * 100
        })

        combined_summary_rows.append({

            "Trial": name,

            "Result": force_trial["result"],

            "CCI_threshold":
                cci_threshold,

            "Number_of_pressing_events":
                len(events),

            "Pressing_duration_s":
                pressing_duration,

            "High_CCI_duration_s":
                cci_duration,

            "Overlap_duration_s":
                overlap_duration,

            "Segment_duration_s":
                duration,

            "Pressing_percentage":
                pressing_duration / duration * 100,

            "High_CCI_percentage":
                cci_duration / duration * 100,

            "Overlap_percentage":
                overlap_duration / duration * 100,

            "Overlap_in_pressing_percent": (
                overlap_duration
                / pressing_duration
                * 100
                if pressing_duration > 0
                else np.nan
            ),

            "Mean_CCI_inside_pressing_events":
                mean_cci_inside,

            "Mean_CCI_outside_pressing_events":
                mean_cci_outside
        })

    base_columns = [
        "Trial",
        "Result",
        "Interval",
        "Segment_start_s",
        "Segment_end_s",
        "Trial_start_s",
        "Trial_end_s",
        "Duration_s"
    ]

    event_columns = [
        "Trial",
        "Result",
        "Event",
        "Segment_start_s",
        "Segment_peak_s",
        "Segment_end_s",
        "Trial_start_s",
        "Trial_peak_s",
        "Trial_end_s",
        "Full_event_start_s",
        "Full_event_end_s",
        "Duration_s",
        "Full_event_duration_s",
        "Peak_force_smoothed_N",
        "Peak_prominence_N",
        "Partial_event"
    ]

    save_table(
        pressing_event_rows,
        "pressing_event_intervals.csv",
        event_columns
    )

    save_table(
        cci_interval_rows,
        "high_cci_intervals.csv",
        base_columns + ["CCI_threshold"]
    )

    save_table(
        overlap_interval_rows,
        "pressing_cci_overlap_intervals.csv",
        base_columns
    )

    save_table(
        pressing_summary_rows,
        "pressing_event_summary.csv"
    )

    save_table(
        cci_summary_rows,
        "high_cci_summary.csv"
    )

    save_table(
        combined_summary_rows,
        "pressing_cci_highlight_summary.csv"
    )

    print(
        "\n========== Pressing and CCI Summary =========="
    )

    print(
        pd.DataFrame(
            combined_summary_rows
        ).round(4).to_string(index=False)
    )

    return cci_threshold


# ==================================================
# 28. Add Highlight
# ==================================================

def add_highlight(
    ax,
    trial_name,
    duration
):

    if HIGHLIGHT_ENABLED:

        ranges = HIGHLIGHT_RANGES.get(
            trial_name,
            []
        )

        for t1, t2 in ranges:

            if not 0 <= t1 < t2 <= duration:

                continue

            ax.axvspan(
                t1,
                t2,
                color=HIGHLIGHT_COLOR,
                alpha=HIGHLIGHT_ALPHA,
                zorder=0
            )

            if HIGHLIGHT_BOUNDARIES:

                for t in [t1, t2]:

                    ax.axvline(
                        t,
                        color=HIGHLIGHT_COLOR,
                        linestyle="--",
                        linewidth=0.8,
                        alpha=0.6,
                        zorder=1
                    )

    if CCI_HIGHLIGHT_ENABLED:

        ranges = CCI_HIGHLIGHT_RANGES.get(
            trial_name,
            []
        )

        for t1, t2 in ranges:

            if not 0 <= t1 < t2 <= duration:

                continue

            ax.axvspan(
                t1,
                t2,
                color=CCI_HIGHLIGHT_COLOR,
                alpha=CCI_HIGHLIGHT_ALPHA,
                zorder=0.1
            )

            if CCI_HIGHLIGHT_BOUNDARIES:

                for t in [t1, t2]:

                    ax.axvline(
                        t,
                        color=CCI_HIGHLIGHT_COLOR,
                        linestyle="--",
                        linewidth=0.8,
                        alpha=0.6,
                        zorder=1
                    )


# ==================================================
# 29. Additional Force and CCI Analysis
# ==================================================

def run_additional_force_analysis():

    force_est_data = []

    cci_data = []

    print(
        "\nWARNING: Mounting rotation is provisional."
    )

    print(
        "WARNING: Gravity and inertia are not compensated."
    )

    # ----------------------------------------------
    # Transform force
    # ----------------------------------------------

    for trial in data:

        force_full = estimate_plane_force(
            trial,
            trial["force_full"]
        )

        force_wiping = crop_data(
            force_full,
            trial["wipe_start"],
            trial["wipe_end"]
        )

        force_segment = crop_data(
            force_full,
            trial["start"],
            trial["end"]
        )

        force_est_data.append({

            "name": trial["name"],

            "result": trial["result"],

            "start": trial["start"],

            "end": trial["end"],

            "duration": trial["duration"],

            "wipe_start": trial["wipe_start"],

            "wipe_end": trial["wipe_end"],

            "force": force_segment,

            "force_full": force_wiping
        })

        force_segment.to_csv(
            OUT_DIR
            / f"{trial['name']}_force_transformed.csv",
            index=False
        )

    # ----------------------------------------------
    # Shared EMG normalization
    # ----------------------------------------------

    cci_refs = get_cci_reference(data)

    print(
        "\n========== EMG Normalization =========="
    )

    for muscle, reference in zip(
        MUSCLE_NAMES,
        cci_refs
    ):

        print(
            f"{muscle} P95 reference: "
            f"{reference:.6f} mV"
        )

    pd.DataFrame({

        "Muscle": MUSCLE_NAMES,

        "Reference_RMS_mV": cci_refs,

        "Percentile": CCI_REFERENCE_PERCENTILE,

        "Reference_trials": ",".join(
            trial["name"]
            for trial in data
        )

    }).to_csv(
        OUT_DIR / "cci_normalization_reference.csv",
        index=False
    )

    # ----------------------------------------------
    # Calculate CCI
    # ----------------------------------------------

    for trial in data:

        emg_cci = calculate_rudolph_cci(
            trial["emg"],
            cci_refs
        )

        emg_full_cci = calculate_rudolph_cci(
            trial["emg_full"],
            cci_refs
        )

        cci_data.append({

            "name": trial["name"],

            "result": trial["result"],

            "start": trial["start"],

            "end": trial["end"],

            "duration": trial["duration"],

            "emg": emg_cci,

            "emg_full": emg_full_cci
        })

        emg_cci.to_csv(
            OUT_DIR
            / f"{trial['name']}_cci_segment.csv",
            index=False
        )

    cci_threshold = calculate_highlight_intervals(
        force_est_data,
        cci_data
    )

    # ----------------------------------------------
    # Measured and estimated force figure
    # ----------------------------------------------

    fig_force, axes_force = plt.subplots(
        3,
        len(force_est_data),
        figsize=(18, 9),
        sharex=True,
        sharey="row",
        squeeze=False,
        layout="constrained"
    )

    fig_force.suptitle(
        "Measured and Estimated Wiping Forces "
        "(Provisional Mounting)"
    )

    for j, trial in enumerate(force_est_data):

        force = trial["force"]

        t = force["segment_time_s"]

        for col, color, label in zip(
            ["Fx_N", "Fy_N", "Fz_N"],
            ["tab:blue", "tab:orange", "tab:green"],
            [r"$F_x$", r"$F_y$", r"$F_z$"]
        ):

            axes_force[0, j].plot(
                t,
                force[col],
                color=color,
                linewidth=1.5,
                label=label
            )

        axes_force[0, j].set_title(
            trial_title(trial),
            color=trial_color(trial)
        )

        axes_force[0, j].legend(
            loc="upper right"
        )

        axes_force[1, j].plot(
            t,
            force["Normal_est_N"],
            color="tab:green",
            linewidth=1.5
        )

        axes_force[2, j].plot(
            t,
            force["Tangential_est_N"],
            color="tab:orange",
            linewidth=1.5
        )

        for i in range(3):

            axes_force[i, j].grid(
                True,
                alpha=0.3
            )

            axes_force[i, j].set_xlim(
                0,
                max_duration
            )

        axes_force[2, j].set_xlabel(
            "Segment Time (s)"
        )

    force_labels = [
        "Measured Force\n(N)",
        "Normal Force (Est.)\n(N)",
        "Tangential Force (Est.)\n(N)"
    ]

    for i, label in enumerate(force_labels):

        axes_force[i, 0].set_ylabel(
            label,
            fontsize=18,
            labelpad=10
        )

    axes_force[2, 0].set_ylim(
        bottom=0
    )

    fig_force.align_ylabels(
        axes_force[:, 0]
    )

    fig_force.savefig(
        OUT_DIR / "trial_normal_force_comparison.png",
        dpi=SAVE_DPI
    )

    # ----------------------------------------------
    # Force statistics
    # ----------------------------------------------

    force_statistics = []

    for trial in force_est_data:

        force = trial["force"]

        valid = force[
            "Force_transform_valid"
        ].to_numpy(dtype=bool)

        selected = force.loc[valid]

        row = trial_information(trial)

        row.update({

            "Mount_angle_deg":
                MOUNT_ANGLE_DEG,

            "Mount_rotation_x_deg":
                MOUNT_ROTATION_X_DEG,

            "Sensor_roll_deg":
                SENSOR_ROLL_DEG,

            "Normal_force_sign":
                NORMAL_FORCE_SIGN,

            "Minus_Fz_mean_N":
                finite_mean(
                    selected["Minus_Fz_N"]
                ),

            "Minus_Fz_P95_N":
                finite_percentile(
                    selected["Minus_Fz_N"], 95
                ),

            "Normal_est_mean_N":
                finite_mean(
                    selected["Normal_est_N"]
                ),

            "Normal_est_P95_N":
                finite_percentile(
                    selected["Normal_est_N"], 95
                ),

            "Normal_est_max_N":
                finite_max(
                    selected["Normal_est_N"]
                ),

            "Pressing_force_mean_N":
                finite_mean(
                    selected["Pressing_force_N"]
                ),

            "Pressing_force_P95_N":
                finite_percentile(
                    selected["Pressing_force_N"], 95
                ),

            "Pressing_force_max_N":
                finite_max(
                    selected["Pressing_force_N"]
                ),

            "Tangential_est_mean_N":
                finite_mean(
                    selected["Tangential_est_N"]
                ),

            "Tangential_est_P95_N":
                finite_percentile(
                    selected["Tangential_est_N"], 95
                ),

            "Tangential_est_max_N":
                finite_max(
                    selected["Tangential_est_N"]
                ),

            "Resultant_mean_N":
                finite_mean(
                    selected["Resultant_N"]
                ),

            "Resultant_P95_N":
                finite_percentile(
                    selected["Resultant_N"], 95
                ),

            "Tool_inclination_median_deg":
                finite_percentile(
                    selected["Tool_inclination_deg"],
                    50
                ),

            "Valid_percent":
                valid.mean() * 100
        })

        force_statistics.append(row)

    force_summary = pd.DataFrame(
        force_statistics
    )

    force_summary.to_csv(
        OUT_DIR
        / "trial_normal_force_statistics.csv",
        index=False,
        float_format="%.6f"
    )

    plot_bar_statistics(
        force_summary,
        [
            (
                "Minus_Fz_mean_N",
                "Mean -Fz (Sensor Frame)",
                "Force (N)"
            ),
            (
                "Normal_est_mean_N",
                "Estimated Normal Force",
                "Force (N)"
            ),
            (
                "Tangential_est_mean_N",
                "Estimated Tangential Force",
                "Force (N)"
            ),
            (
                "Resultant_mean_N",
                "Mean Resultant Force",
                "Force (N)"
            )
        ],
        "Comparison of Estimated Forces "
        "(Provisional Mounting)",
        "trial_normal_force_statistics.png"
    )

    # ----------------------------------------------
    # Selected two-trial EMG and force figure
    # ----------------------------------------------

    selected_data = [

        (trial, force_trial, cci_trial)

        for trial, force_trial, cci_trial in zip(
            data,
            force_est_data,
            cci_data
        )

        if trial["name"] in SELECTED_TRIALS
    ]

    selected_data.sort(
        key=lambda x:
            SELECTED_TRIALS.index(
                x[0]["name"]
            )
    )

    if len(selected_data) != 2:

        raise ValueError(
            f"Selected trials are missing: "
            f"{SELECTED_TRIALS}"
        )

    fig_emg_force, axes_emg_force = plt.subplots(
        5,
        2,
        figsize=(12, 10),
        sharex=True,
        sharey="row",
        squeeze=False,
        layout="constrained"
    )

    fig_emg_force.get_layout_engine().set(
        h_pad=0.1,
        w_pad=0.12,
        hspace=0.04,
        wspace=0.04
    )

    for j, (
        trial,
        force_trial,
        cci_trial
    ) in enumerate(selected_data):

        emg = cci_trial["emg"]

        force = force_trial["force"]

        te = emg["segment_time_s"]

        tf = force["segment_time_s"]

        # CH1 RMS

        axes_emg_force[0, j].plot(
            te,
            emg["ch1_rms_mV"],
            color="tab:blue",
            linewidth=1.5
        )

        axes_emg_force[0, j].set_title(
            trial_title(trial),
            color=trial_color(trial),
            fontsize=20
        )

        # CH2 RMS

        axes_emg_force[1, j].plot(
            te,
            emg["ch2_rms_mV"],
            color="tab:orange",
            linewidth=1.5
        )

        # Rudolph CCI

        axes_emg_force[2, j].plot(
            te,
            emg["rudolph_cci"],
            color="tab:brown",
            linewidth=1.5
        )

        # Estimated normal force

        axes_emg_force[3, j].plot(
            tf,
            force["Normal_est_N"],
            color="tab:green",
            linewidth=1.5
        )

        # Estimated tangential force

        axes_emg_force[4, j].plot(
            tf,
            force["Tangential_est_N"],
            color="tab:purple",
            linewidth=1.5
        )

        # Red pressing-event intervals

        for i in range(5):

            ax = axes_emg_force[i, j]

            add_highlight(
                ax,
                trial["name"],
                trial["duration"]
            )

            ax.grid(
                True,
                alpha=0.3
            )

            ax.set_xlim(
                0,
                trial["duration"]
            )

            ax.set_xticks(
                np.arange(
                    0,
                    trial["duration"] + 0.01,
                    0.5
                )
            )

            ax.tick_params(
                axis="both",
                labelsize=14
            )

        if SHOW_PRESSING_PEAKS:

            for event in PRESSING_EVENTS.get(
                trial["name"],
                []
            ):

                peak_time = event["peak"]

                if 0 <= peak_time <= trial["duration"]:

                    for i in range(5):

                        axes_emg_force[i, j].axvline(
                            peak_time,
                            color="tab:red",
                            linewidth=0.9,
                            alpha=0.8
                        )

        if SHOW_CCI_THRESHOLD:

            axes_emg_force[2, j].axhline(
                cci_threshold,
                color="tab:blue",
                linestyle="--",
                linewidth=1.0
            )

        axes_emg_force[4, j].set_xlabel(
            "Segment Time (s)",
            fontsize=17
        )

    emg_force_labels = [
        f"{MUSCLE_NAMES[0]}\nRMS (mV)",
        f"{MUSCLE_NAMES[1]}\nRMS (mV)",
        "Rudolph\nCCI",
        "Normal Force\n(Est.) (N)",
        "Tangential Force\n(Est.) (N)"
    ]

    for i, label in enumerate(
        emg_force_labels
    ):

        axes_emg_force[i, 0].set_ylabel(
            label,
            fontsize=16,
            labelpad=10
        )

    # Unified y-axis range

    Y_LIMITS = [
        (0.0, 0.3),
        (0.0, 0.3),
        (0.0, 2.5),
        (-60.0, 10.0),
        (0.0, 50.0)
    ]

    Y_TICKS = [
        np.arange(0.0, 0.31, 0.1),
        np.arange(0.0, 0.31, 0.1),
        np.arange(0.0, 2.51, 0.5),
        [-60, -40, -20, 0],
        np.arange(0, 51, 10)
    ]

    for i in range(5):

        for j in range(2):

            ax = axes_emg_force[i, j]

            ax.set_yticks(
                Y_TICKS[i]
            )

            ax.set_ylim(
                Y_LIMITS[i]
            )

    fig_emg_force.align_ylabels(
        axes_emg_force[:, 0]
    )

    output_path = (
        OUT_DIR
        / f"trial_emg_force_{'_'.join(SELECTED_TRIALS)}_vertical.png"
    )

    fig_emg_force.savefig(
        output_path,
        dpi=SAVE_DPI,
        bbox_inches="tight"
    )

    print("\nFigure saved to:")

    print(output_path)

    print(
        "\nForce and CCI analysis completed."
    )

    return force_est_data, cci_data


# ==================================================
# 30. Pearson Correlation
# ==================================================

def calculate_pearson(x, y):

    x = np.asarray(
        x,
        dtype=float
    )

    y = np.asarray(
        y,
        dtype=float
    )

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[valid]

    y = y[valid]

    if len(x) < MIN_CORRELATION_SAMPLES:

        return np.nan

    if (
        np.std(x) < 1e-12
        or np.std(y) < 1e-12
    ):

        return np.nan

    return np.corrcoef(x, y)[0, 1]


# ==================================================
# 31. Spearman Correlation
# ==================================================

def calculate_spearman(x, y):

    x = np.asarray(
        x,
        dtype=float
    )

    y = np.asarray(
        y,
        dtype=float
    )

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[valid]

    y = y[valid]

    if len(x) < MIN_CORRELATION_SAMPLES:

        return np.nan

    if (
        np.std(x) < 1e-12
        or np.std(y) < 1e-12
    ):

        return np.nan

    rho, _ = spearmanr(x, y)

    return rho


# ==================================================
# 32. Cross-correlation
# ==================================================

def calculate_cross_correlation(
    cci,
    pressing_force,
    fs,
    max_lag_s
):

    cci = np.asarray(
        cci,
        dtype=float
    )

    pressing_force = np.asarray(
        pressing_force,
        dtype=float
    )

    if len(cci) != len(pressing_force):

        raise ValueError(
            "CCI and force length mismatch."
        )

    n = len(cci)

    max_lag_samples = int(
        round(
            max_lag_s * fs
        )
    )

    lags_samples = np.arange(
        -max_lag_samples,
        max_lag_samples + 1
    )

    lags_s = lags_samples / fs

    correlation = np.full(
        len(lags_samples),
        np.nan
    )

    pair_counts = np.zeros(
        len(lags_samples),
        dtype=int
    )

    valid = (
        np.isfinite(cci)
        & np.isfinite(pressing_force)
    )

    run_id = np.cumsum(~valid)

    for k, lag in enumerate(
        lags_samples
    ):

        i = np.arange(
            max(0, -lag),
            min(n, n - lag)
        )

        j = i + lag

        paired_valid = (
            valid[i]
            & valid[j]
            & (run_id[i] == run_id[j])
        )

        x = cci[
            i[paired_valid]
        ]

        y = pressing_force[
            j[paired_valid]
        ]

        pair_counts[k] = len(x)

        if len(x) < MIN_CORRELATION_SAMPLES:

            continue

        correlation[k] = calculate_pearson(
            x,
            y
        )

    return (
        lags_s,
        correlation,
        pair_counts
    )


# ==================================================
# 33. Prepare Full Wiping Data
# ==================================================

def prepare_full_wiping_data(
    force_trial,
    cci_trial
):

    name = force_trial["name"]

    wipe_start = force_trial["wipe_start"]

    wipe_end = force_trial["wipe_end"]

    force = force_trial["force_full"]

    emg = crop_data(
        cci_trial["emg_full"],
        wipe_start,
        wipe_end
    )

    te = emg[
        "segment_time_s"
    ].to_numpy(dtype=float)

    tf = force[
        "segment_time_s"
    ].to_numpy(dtype=float)

    cci = emg[
        "rudolph_cci"
    ].to_numpy(dtype=float)

    pressing_force = force[
        "Pressing_force_N"
    ].to_numpy(dtype=float)

    common_start = max(
        np.min(te),
        np.min(tf)
    )

    common_end = min(
        np.max(te),
        np.max(tf)
    )

    if common_end <= common_start:

        raise ValueError(
            f"{name}: No common EMG-force interval."
        )

    dt = 1.0 / CORRELATION_FS

    n_samples = int(
        np.floor(
            (common_end - common_start) / dt
        )
    ) + 1

    common_time = (
        common_start
        + np.arange(n_samples) * dt
    )

    cci_sync = interpolate_valid_data(
        te,
        cci,
        common_time,
        CORRELATION_MAX_GAP_S
    )

    force_sync = interpolate_valid_data(
        tf,
        pressing_force,
        common_time,
        CORRELATION_MAX_GAP_S
    )

    valid = (
        np.isfinite(cci_sync)
        & np.isfinite(force_sync)
    )

    valid_percent = (
        valid.mean() * 100
    )

    pd.DataFrame({

        "segment_time_s":
            common_time,

        "trial_time_s":
            common_time + wipe_start,

        "rudolph_cci":
            cci_sync,

        "pressing_force_N":
            force_sync,

        "normal_force_signed_N":
            -NORMAL_FORCE_SIGN * force_sync,

        "valid":
            valid

    }).to_csv(
        OUT_DIR
        / f"{name}_full_wiping_synchronized.csv",
        index=False,
        float_format="%.8f"
    )

    print(
        f"\n{name}: Valid synchronized samples "
        f"{valid_percent:.2f}%"
    )

    return {

        "name": name,

        "result": force_trial["result"],

        "start": wipe_start,

        "end": wipe_end,

        "time": common_time,

        "cci": cci_sync,

        "pressing_force": force_sync,

        "valid": valid,

        "valid_percent": valid_percent
    }


# ==================================================
# 34. Correlation Analysis
# ==================================================

def run_correlation_analysis(
    force_est_data,
    cci_data
):

    full_data = []

    for force_trial, cci_trial in zip(
        force_est_data,
        cci_data
    ):

        full_data.append(
            prepare_full_wiping_data(
                force_trial,
                cci_trial
            )
        )

    correlation_rows = []

    cross_correlation_rows = []

    for trial in full_data:

        cci = trial["cci"]

        pressing_force = trial["pressing_force"]

        valid = trial["valid"]

        x = cci[valid]

        y = pressing_force[valid]

        pearson_r = calculate_pearson(
            x,
            y
        )

        spearman_rho = calculate_spearman(
            x,
            y
        )

        lags, correlation, pair_counts = (
            calculate_cross_correlation(
                cci,
                pressing_force,
                CORRELATION_FS,
                MAX_LAG_S
            )
        )

        zero_idx = np.argmin(
            np.abs(lags)
        )

        zero_lag_r = correlation[zero_idx]

        if np.any(np.isfinite(correlation)):

            max_idx = np.nanargmax(
                correlation
            )

            min_idx = np.nanargmin(
                correlation
            )

            max_corr = correlation[max_idx]

            max_corr_lag = lags[max_idx]

            min_corr = correlation[min_idx]

            min_corr_lag = lags[min_idx]

        else:

            max_corr = np.nan

            max_corr_lag = np.nan

            min_corr = np.nan

            min_corr_lag = np.nan

        trial.update({

            "pearson_r": pearson_r,

            "spearman_rho": spearman_rho,

            "lags": lags,

            "correlation": correlation,

            "pair_counts": pair_counts,

            "zero_lag_r": zero_lag_r,

            "max_corr": max_corr,

            "max_corr_lag": max_corr_lag,

            "min_corr": min_corr,

            "min_corr_lag": min_corr_lag
        })

        correlation_rows.append({

            "Trial": trial["name"],

            "Result": trial["result"],

            "Start_s": trial["start"],

            "End_s": trial["end"],

            "Resampling_Hz":
                CORRELATION_FS,

            "Valid_sample_percent":
                trial["valid_percent"],

            "Number_of_valid_samples":
                valid.sum(),

            "CCI_mean":
                finite_mean(x),

            "CCI_max":
                finite_max(x),

            "Pressing_force_mean_N":
                finite_mean(y),

            "Pressing_force_max_N":
                finite_max(y),

            "Pearson_r":
                pearson_r,

            "Spearman_rho":
                spearman_rho,

            "Zero_lag_correlation":
                zero_lag_r,

            "Maximum_correlation":
                max_corr,

            "Lag_at_maximum_correlation_s":
                max_corr_lag,

            "Minimum_correlation":
                min_corr,

            "Lag_at_minimum_correlation_s":
                min_corr_lag
        })

        for lag, r, count in zip(
            lags,
            correlation,
            pair_counts
        ):

            cross_correlation_rows.append({

                "Trial": trial["name"],

                "Result": trial["result"],

                "Lag_s": lag,

                "Correlation": r,

                "Number_of_pairs": count
            })

    # ----------------------------------------------
    # CCI-force scatter plot
    # ----------------------------------------------

    fig_scatter, axes_scatter = plt.subplots(
        1,
        len(full_data),
        figsize=(18, 6),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained"
    )

    fig_scatter.suptitle(
        "Relationship Between Rudolph CCI "
        "and Estimated Normal Pressing Force\n"
        "(Full Wiping Intervals)",
        fontsize=23
    )

    for j, trial in enumerate(full_data):

        ax = axes_scatter[0, j]

        valid = trial["valid"]

        x = trial["cci"][valid]

        y = trial["pressing_force"][valid]

        color = (
            "tab:blue"
            if trial["result"] == "Success"
            else "tab:red"
        )

        ax.scatter(
            x,
            y,
            s=10,
            color=color,
            alpha=0.15,
            edgecolors="none",
            rasterized=True
        )

        # Linear fit

        if (
            len(x) >= MIN_CORRELATION_SAMPLES
            and np.std(x) > 1e-12
        ):

            slope, intercept = np.polyfit(
                x,
                y,
                1
            )

            x_line = np.linspace(
                x.min(),
                x.max(),
                200
            )

            y_line = (
                slope * x_line
                + intercept
            )

            ax.plot(
                x_line,
                y_line,
                color="black",
                linewidth=2.0,
                label="Linear fit"
            )

            ax.legend(
                loc="lower right",
                fontsize=12
            )

        text = (
            f"Pearson r = "
            f"{trial['pearson_r']:.3f}\n"
            f"Spearman rho = "
            f"{trial['spearman_rho']:.3f}"
        )

        ax.text(
            0.04,
            0.96,
            text,
            transform=ax.transAxes,
            fontsize=15,
            verticalalignment="top",
            bbox={
                "facecolor": "white",
                "edgecolor": "gray",
                "alpha": 0.9,
                "boxstyle": "round"
            }
        )

        ax.set_title(
            trial_title(trial),
            color=trial_color(trial)
        )

        ax.set_xlabel(
            "Rudolph CCI"
        )

        ax.set_xlim(left=0)

        ax.grid(
            True,
            alpha=0.3
        )

    axes_scatter[0, 0].set_ylabel(
        "Normal Pressing Force (Est.) (N)"
    )

    fig_scatter.savefig(
        OUT_DIR / "cci_force_scatter.png",
        dpi=SAVE_DPI
    )

    # ----------------------------------------------
    # Cross-correlation figure
    # ----------------------------------------------

    fig_corr, axes_corr = plt.subplots(
        1,
        len(full_data),
        figsize=(18, 6),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained"
    )

    fig_corr.suptitle(
        "Cross-correlation Between Rudolph CCI "
        "and Estimated Normal Pressing Force\n"
        "Positive Lag: CCI Leads Force",
        fontsize=23
    )

    for j, trial in enumerate(full_data):

        ax = axes_corr[0, j]

        ax.plot(
            trial["lags"],
            trial["correlation"],
            color="tab:purple",
            linewidth=2.0
        )

        ax.axhline(
            0,
            color="gray",
            linewidth=1.0
        )

        ax.axvline(
            0,
            color="gray",
            linestyle="--",
            linewidth=1.2
        )

        if np.isfinite(trial["max_corr"]):

            ax.scatter(
                trial["max_corr_lag"],
                trial["max_corr"],
                color="tab:red",
                s=60,
                zorder=5
            )

            ax.axvline(
                trial["max_corr_lag"],
                color="tab:red",
                linestyle="--",
                alpha=0.8
            )

        if np.isfinite(trial["min_corr"]):

            ax.scatter(
                trial["min_corr_lag"],
                trial["min_corr"],
                color="tab:blue",
                s=60,
                zorder=5
            )

        text = (
            f"r(0) = {trial['zero_lag_r']:.3f}\n"
            f"Max r = {trial['max_corr']:.3f}\n"
            f"Lag = {trial['max_corr_lag']:.3f} s\n"
            f"Min r = {trial['min_corr']:.3f}"
        )

        ax.text(
            0.04,
            0.96,
            text,
            transform=ax.transAxes,
            fontsize=14,
            verticalalignment="top",
            bbox={
                "facecolor": "white",
                "edgecolor": "gray",
                "alpha": 0.9,
                "boxstyle": "round"
            }
        )

        ax.set_title(
            trial_title(trial),
            color=trial_color(trial)
        )

        ax.set_xlabel(
            "Time Lag (s)"
        )

        ax.set_xlim(
            -MAX_LAG_S,
            MAX_LAG_S
        )

        ax.set_ylim(
            -1.0,
            1.0
        )

        ax.grid(
            True,
            alpha=0.3
        )

    axes_corr[0, 0].set_ylabel(
        "Correlation Coefficient"
    )

    fig_corr.savefig(
        OUT_DIR
        / "cci_force_cross_correlation.png",
        dpi=SAVE_DPI
    )

    save_table(
        correlation_rows,
        "cci_force_correlation_summary.csv"
    )

    save_table(
        cross_correlation_rows,
        "cci_force_cross_correlation.csv"
    )

    print(
        "\n========== Correlation Summary =========="
    )

    print(
        pd.DataFrame(
            correlation_rows
        ).round(4).to_string(index=False)
    )


# ==================================================
# 35. Plot Style for Additional CCI Analysis
# ==================================================

def cci_trial_styles(trials):

    success_colors = [
        "tab:blue",
        "tab:cyan",
        "tab:green"
    ]

    failure_colors = [
        "tab:red",
        "tab:orange",
        "tab:brown"
    ]

    counts = {
        "Success": 0,
        "Failure": 0
    }

    styles = {}

    for trial in trials:

        result = trial["result"]

        colors = (
            success_colors
            if result == "Success"
            else failure_colors
        )

        k = counts.get(
            result,
            0
        )

        styles[trial["name"]] = (

            colors[k % len(colors)],

            "-"
            if result == "Success"
            else "--"
        )

        counts[result] = k + 1

    return styles


# ==================================================
# 36. NEW: CCI Cumulative Distribution Analysis
#
# Complementary cumulative distribution:
#
# P(CCI >= x)
#
# Full wiping intervals
# ==================================================

def run_cci_cumulative_distribution_analysis(
    force_est_data,
    cci_data
):

    print(
        "\n========== CCI Exceedance Distribution =========="
    )

    styles = cci_trial_styles(
        force_est_data
    )

    cci_by_name = {

        trial["name"]: trial

        for trial in cci_data
    }

    group_name = "_".join(
        trial["name"]
        for trial in force_est_data
    )

    trials = []

    dt = 1.0 / CCI_PLOT_FS

    # ----------------------------------------------
    # Extract full wiping CCI
    # ----------------------------------------------

    for trial in force_est_data:

        name = trial["name"]

        start = trial["wipe_start"]

        end = trial["wipe_end"]

        emg = crop_data(
            cci_by_name[name]["emg_full"],
            start,
            end
        )

        # Uniform time grid.
        # Every valid sample represents the same time.

        time = np.arange(
            start + dt / 2,
            end,
            dt
        )

        if len(time) == 0:

            print(
                f"{name}: Empty wiping interval."
            )

            continue

        cci = interpolate_valid_data(
            emg["time_s"],
            emg["rudolph_cci"],
            time,
            MAX_CCI_GAP_S
        )

        valid = np.isfinite(cci)

        values = np.sort(
            cci[valid]
        )

        if len(values) == 0:

            print(
                f"{name}: No valid CCI samples."
            )

            continue

        coverage = (
            100.0
            * len(values)
            / len(time)
        )

        print(
            f"{name}: "
            f"Valid CCI coverage = {coverage:.2f}%"
        )

        trials.append({

            "name": name,

            "result": trial["result"],

            "cci": values,

            "coverage": coverage
        })

    if len(trials) == 0:

        print(
            "No valid CCI data "
            "for cumulative distribution."
        )

        return

    # ----------------------------------------------
    # Common CCI threshold axis
    # ----------------------------------------------

    max_cci = max(
        trial["cci"][-1]
        for trial in trials
    )

    thresholds = np.linspace(
        0,
        max(0.1, max_cci * 1.05),
        501
    )

    # ----------------------------------------------
    # Create figure
    # ----------------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 6),
        layout="constrained"
    )

    rows = []

    # ----------------------------------------------
    # Calculate proportion of time with CCI >= x
    # ----------------------------------------------

    for trial in trials:

        name = trial["name"]

        result = trial["result"]

        values = trial["cci"]

        coverage = trial["coverage"]

        color, linestyle = styles[name]

        # Complementary empirical CDF.
        #
        # Number of samples with CCI >= threshold
        # divided by the total number of valid samples.

        proportion = 100.0 * (

            len(values)

            - np.searchsorted(
                values,
                thresholds,
                side="left"
            )

        ) / len(values)

        ax.plot(
            thresholds,
            proportion,
            color=color,
            linestyle=linestyle,
            linewidth=2.2,
            label=f"{name} ({result})"
        )

        # Save numerical data.

        for x, y in zip(
            thresholds,
            proportion
        ):

            rows.append({

                "Trial": name,

                "Result": result,

                "CCI_threshold": x,

                "Time_proportion_percent": y,

                "Valid_CCI_percent": coverage
            })

    # ----------------------------------------------
    # Figure settings
    # ----------------------------------------------

    ax.set_title(
        "CCI Exceedance Distribution\n"
        "(Full Wiping Intervals)",
        fontsize=20
    )

    ax.set_xlabel(
        "CCI threshold (x)",
        fontsize=18
    )

    ax.set_ylabel(
        r"Valid time with CCI $\geq x$ (%)",
        fontsize=18
    )

    ax.set_xlim(
        0,
        thresholds[-1]
    )

    ax.set_ylim(
        0,
        100
    )

    ax.set_yticks(
        np.arange(0, 101, 20)
    )

    ax.grid(
        True,
        alpha=0.3
    )

    ax.legend(
        fontsize=13
    )

    # ----------------------------------------------
    # Save figure and CSV
    # ----------------------------------------------

    output_path = (
        OUT_DIR
        / f"cci_cumulative_distribution_{group_name}.png"
    )

    fig.savefig(
        output_path,
        dpi=SAVE_DPI,
        bbox_inches="tight"
    )

    save_table(
        rows,
        f"cci_cumulative_distribution_{group_name}.csv"
    )

    print(
        "\nCCI distribution saved to:"
    )

    print(output_path)


# ==================================================
# 37. NEW: Peak-aligned Force and CCI Analysis
#
# Align each event at the normal-force peak.
#
# Peak time = 0 s
#
# Window = -0.4 to +0.4 s
#
# Full wiping intervals
# ==================================================

def run_peak_aligned_cci_analysis(
    force_est_data,
    cci_data
):

    print(
        "\n========== Peak-aligned CCI Analysis =========="
    )

    styles = cci_trial_styles(
        force_est_data
    )

    cci_by_name = {

        trial["name"]: trial

        for trial in cci_data
    }

    group_name = "_".join(
        trial["name"]
        for trial in force_est_data
    )

    # ----------------------------------------------
    # Relative time axis
    # ----------------------------------------------

    n_side = int(
        round(
            CCI_PEAK_WINDOW_S
            * CCI_PLOT_FS
        )
    )

    rel_time = np.arange(
        -n_side,
        n_side + 1
    ) / CCI_PLOT_FS

    results = []

    rows = []

    event_rows = []

    # ----------------------------------------------
    # Process each trial
    # ----------------------------------------------

    for trial in force_est_data:

        name = trial["name"]

        result = trial["result"]

        start = trial["wipe_start"]

        end = trial["wipe_end"]

        force = trial["force_full"]

        emg = crop_data(
            cci_by_name[name]["emg_full"],
            start,
            end
        )

        # Absolute trial time

        tf = force[
            "time_s"
        ].to_numpy(dtype=float)

        fn = force[
            "Pressing_force_N"
        ].to_numpy(dtype=float)

        te = emg[
            "time_s"
        ].to_numpy(dtype=float)

        cci = emg[
            "rudolph_cci"
        ].to_numpy(dtype=float)

        # ------------------------------------------
        # Detect normal force peaks
        #
        # Same method as red highlights
        # ------------------------------------------

        events, min_prominence = (
            detect_pressing_events(
                tf,
                fn
            )
        )

        force_segments = []

        cci_segments = []

        # ------------------------------------------
        # Align each event to the smoothed peak
        # ------------------------------------------

        for k, event in enumerate(
            events,
            start=1
        ):

            peak = event["peak"]

            target = (
                peak + rel_time
            )

            status = "Used"

            # Reject incomplete windows outside
            # the full wiping interval.

            if (
                target[0] < start
                or target[-1] > end
            ):

                status = (
                    "Outside wiping interval"
                )

            else:

                # Force interpolation

                force_interp = interpolate_valid_data(
                    tf,
                    fn,
                    target,
                    MAX_PEAK_GAP_S
                )

                # CCI interpolation

                cci_interp = interpolate_valid_data(
                    te,
                    cci,
                    target,
                    MAX_CCI_GAP_S
                )

                # Only use complete paired windows.
                #
                # This ensures the same number of events
                # contributes to every relative time.

                if (
                    np.isfinite(force_interp).all()
                    and np.isfinite(cci_interp).all()
                ):

                    force_segments.append(
                        force_interp
                    )

                    cci_segments.append(
                        cci_interp
                    )

                else:

                    status = (
                        "Missing force or CCI samples"
                    )

            event_rows.append({

                "Trial": name,

                "Result": result,

                "Event": k,

                "Peak_time_s": peak,

                "Peak_force_smoothed_N":
                    event["peak_force_smoothed"],

                "Minimum_peak_prominence_N":
                    min_prominence,

                "Status": status
            })

        # ------------------------------------------
        # Check number of valid events
        # ------------------------------------------

        n_events = len(cci_segments)

        print(
            f"{name}: "
            f"{n_events}/{len(events)} "
            "valid peak-aligned windows"
        )

        if n_events == 0:

            continue

        # ------------------------------------------
        # Calculate mean and standard deviation
        # ------------------------------------------

        force_segments = np.asarray(
            force_segments,
            dtype=float
        )

        cci_segments = np.asarray(
            cci_segments,
            dtype=float
        )

        force_mean = np.mean(
            force_segments,
            axis=0
        )

        force_std = np.std(
            force_segments,
            axis=0
        )

        cci_mean = np.mean(
            cci_segments,
            axis=0
        )

        cci_std = np.std(
            cci_segments,
            axis=0
        )

        results.append({

            "name": name,

            "result": result,

            "n_events": n_events,

            "force_mean": force_mean,

            "force_std": force_std,

            "cci_mean": cci_mean,

            "cci_std": cci_std
        })

        # ------------------------------------------
        # Save mean and SD at each relative time
        # ------------------------------------------

        for (
            t,
            fm,
            fs,
            cm,
            cs
        ) in zip(

            rel_time,

            force_mean,

            force_std,

            cci_mean,

            cci_std
        ):

            rows.append({

                "Trial": name,

                "Result": result,

                "Detected_events":
                    len(events),

                "Used_events":
                    n_events,

                "Relative_time_s":
                    t,

                "Normal_compression_mean_N":
                    fm,

                "Normal_compression_SD_N":
                    fs,

                "CCI_mean":
                    cm,

                "CCI_SD":
                    cs
            })

    # ----------------------------------------------
    # Save individual event information
    # ----------------------------------------------

    save_table(
        event_rows,
        f"peak_aligned_cci_events_{group_name}.csv",
        columns=[
            "Trial",
            "Result",
            "Event",
            "Peak_time_s",
            "Peak_force_smoothed_N",
            "Minimum_peak_prominence_N",
            "Status"
        ]
    )

    if len(results) == 0:

        print(
            "No valid complete peak-aligned windows."
        )

        return

    # ----------------------------------------------
    # Create peak-aligned figure
    # ----------------------------------------------

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 8),
        sharex=True,
        layout="constrained"
    )

    ax_force = axes[0]

    ax_cci = axes[1]

    # ----------------------------------------------
    # Plot each trial
    # ----------------------------------------------

    for trial in results:

        name = trial["name"]

        result = trial["result"]

        n_events = trial["n_events"]

        color, linestyle = styles[name]

        label = (
            f"{name} ({result}, n={n_events})"
        )

        force_mean = trial["force_mean"]

        force_std = trial["force_std"]

        cci_mean = trial["cci_mean"]

        cci_std = trial["cci_std"]

        # ------------------------------------------
        # Normal force: mean and SD
        # ------------------------------------------

        ax_force.plot(
            rel_time,
            force_mean,
            color=color,
            linestyle=linestyle,
            linewidth=2.2,
            label=label
        )

        ax_force.fill_between(
            rel_time,
            force_mean - force_std,
            force_mean + force_std,
            color=color,
            alpha=0.12,
            linewidth=0
        )

        # ------------------------------------------
        # CCI: mean and SD
        # ------------------------------------------

        ax_cci.plot(
            rel_time,
            cci_mean,
            color=color,
            linestyle=linestyle,
            linewidth=2.2,
            label=label
        )

        ax_cci.fill_between(
            rel_time,
            cci_mean - cci_std,
            cci_mean + cci_std,
            color=color,
            alpha=0.12,
            linewidth=0
        )

    # ----------------------------------------------
    # Common figure settings
    # ----------------------------------------------

    for ax in axes:

        ax.axvline(
            0,
            color="gray",
            linestyle="--",
            linewidth=1.2
        )

        ax.grid(
            True,
            alpha=0.3
        )

        ax.set_xlim(
            rel_time[0],
            rel_time[-1]
        )

    # ----------------------------------------------
    # Normal force figure
    # ----------------------------------------------

    ax_force.set_title(
        "Estimated Normal Force",
        fontsize=18
    )

    ax_force.set_ylabel(
        "Normal compression (N)",
        fontsize=16
    )

    ax_force.legend(
        fontsize=11
    )

    # ----------------------------------------------
    # CCI figure
    # ----------------------------------------------

    ax_cci.set_title(
        "Rudolph CCI",
        fontsize=18
    )

    ax_cci.set_ylabel(
        "CCI",
        fontsize=16
    )

    ax_cci.set_xlabel(
        "Time relative to normal force peak (s)",
        fontsize=16
    )

    ax_cci.set_ylim(
        bottom=0
    )

    fig.suptitle(
        "Peak-aligned Force and CCI\n"
        "(Mean ± SD; Full Wiping Intervals)",
        fontsize=21
    )

    # ----------------------------------------------
    # Save figure and CSV
    # ----------------------------------------------

    output_path = (
        OUT_DIR
        / f"peak_aligned_cci_{group_name}.png"
    )

    fig.savefig(
        output_path,
        dpi=SAVE_DPI,
        bbox_inches="tight"
    )

    save_table(
        rows,
        f"peak_aligned_cci_{group_name}.csv"
    )

    print(
        "\nPeak-aligned analysis saved to:"
    )

    print(output_path)


# ==================================================
# 38. Execute Analysis
# ==================================================

if ENABLE_FORCE_TRANSFORMATION:

    force_est_data, cci_data = (
        run_additional_force_analysis()
    )

    # ----------------------------------------------
    # NEW: CCI cumulative distribution
    # ----------------------------------------------

    if ENABLE_CCI_DISTRIBUTION:

        run_cci_cumulative_distribution_analysis(
            force_est_data,
            cci_data
        )

    # ----------------------------------------------
    # NEW: Peak-aligned force and CCI
    # ----------------------------------------------

    if ENABLE_PEAK_ALIGNED_CCI:

        run_peak_aligned_cci_analysis(
            force_est_data,
            cci_data
        )

    # ----------------------------------------------
    # Original correlation analysis
    # ----------------------------------------------

    if ENABLE_CORRELATION_ANALYSIS:

        run_correlation_analysis(
            force_est_data,
            cci_data
        )


# ==================================================
# 39. Display Results
# ==================================================

print(
    "\n========== Analysis Completed =========="
)

print(
    f"\nMuscle group: {MUSCLE_GROUP}"
)

print(
    "\nResults saved to:"
)

print(OUT_DIR)

if SHOW_FIGURES:

    plt.show()

else:

    plt.close("all")