
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==================================================
# Global Font Settings
# ==================================================

plt.rcParams.update({
    "font.size": 18,
    "axes.titlesize": 24,
    "axes.labelsize": 20,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
    "figure.titlesize": 26
})


# ==================================================
# 1. Parameter Settings
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

TEST_NAME = "test03"

# Wiping time ranges after cropping (s)
WIPE_RANGES = {
    "test02": (22.0, 104.0),
    "test03": (2.18, 72.18),
    "test04": (2.0, 90.0),
}

if TEST_NAME not in WIPE_RANGES:
    raise ValueError(
        f"Wiping range not defined for {TEST_NAME}"
    )

WIPE_START, WIPE_END = WIPE_RANGES[TEST_NAME]

# Zoom time range after cropping (s)
ZOOM_START = 20.18
ZOOM_END = 30.18

# Figure settings
SAVE_DPI = 300
SHOW_FIGURES = True

# ==================================================
# Common 3D Figure Settings
# ==================================================

VIEW_ELEV = 25
VIEW_AZIM = -60

# Fixed coordinate ranges (m)
COMMON_XLIM = (-0.10, 0.20)
COMMON_YLIM = (-0.10, 0.10)
COMMON_ZLIM = (-0.025, 0.15)

# Fixed tick positions
COMMON_XTICKS = np.arange(-0.10, 0.201, 0.05)
COMMON_YTICKS = np.arange(-0.10, 0.101, 0.05)
COMMON_ZTICKS = np.arange(0.0, 0.151, 0.05)

# Figure size
TRAJECTORY_FIGSIZE = (10, 8)

# Trajectory appearance
TRAJECTORY_COLOR = "tab:blue"
TRAJECTORY_WIDTH = 1.0

# Font sizes
TITLE_SIZE = 24
AXIS_LABEL_SIZE = 20
TICK_SIZE = 16
LEGEND_SIZE = 18

# Start and end marker size
MARKER_SIZE = 70


# ==================================================
# 2. File Paths
# ==================================================

RAW_DIR = BASE_DIR / "data" / TEST_NAME / "raw"
FIG_DIR = BASE_DIR / "data" / TEST_NAME / "figures"

FIG_DIR.mkdir(parents=True, exist_ok=True)

emg_files = sorted(
    RAW_DIR.glob("*Calibrated_PC.csv")
)

if len(emg_files) != 1:
    raise RuntimeError(
        f"Expected one EMG file, found {len(emg_files)}"
    )

emg_file = emg_files[0]
force_file = RAW_DIR / "force.csv"
vr_file = RAW_DIR / "vr_right.csv"


# ==================================================
# 3. Read Raw Data
# ==================================================

# EMG: Tab-separated Shimmer CSV
emg = pd.read_csv(
    emg_file,
    sep="\t",
    skiprows=[0, 2]
)

# Remove empty columns
emg = emg.loc[
    :, ~emg.columns.str.startswith("Unnamed")
]


def find_column(df, suffix):

    columns = [
        col for col in df.columns
        if col.endswith(suffix)
    ]

    if len(columns) != 1:
        raise ValueError(
            f"Cannot uniquely identify column: {suffix}"
        )

    return columns[0]


emg_time_col = find_column(
    emg, "TimestampSync_Unix_CAL"
)

emg_ch1_col = find_column(
    emg, "EMG_CH1_24BIT_CAL"
)

emg_ch2_col = find_column(
    emg, "EMG_CH2_24BIT_CAL"
)

# Force and VR: comma-separated CSV
force = pd.read_csv(force_file)
vr = pd.read_csv(vr_file)


# ==================================================
# 4. Extract Sensor Data
# ==================================================

# EMG
emg_ch1 = emg[emg_ch1_col].to_numpy(
    dtype=np.float64
)

emg_ch2 = emg[emg_ch2_col].to_numpy(
    dtype=np.float64
)

# Force
force_xyz = force[
    ["Fx_N", "Fy_N", "Fz_N"]
].to_numpy(dtype=np.float64)

# Torque
torque_xyz = force[
    ["Mx_Nm", "My_Nm", "Mz_Nm"]
].to_numpy(dtype=np.float64)

# VR position
vr_xyz = vr[
    ["x_m", "y_m", "z_m"]
].to_numpy(dtype=np.float64)

# VR orientation
vr_quat = vr[
    ["qx", "qy", "qz", "qw"]
].to_numpy(dtype=np.float64)


# ==================================================
# 5. Timestamp Processing
# ==================================================

# EMG timestamp: milliseconds
emg_time_ms = emg[emg_time_col].to_numpy(
    dtype=np.float64
)

# Force and VR timestamps: nanoseconds
force_time_ns = force["timestamp_ns"].to_numpy(
    dtype=np.int64
)

vr_time_ns = vr["timestamp_ns"].to_numpy(
    dtype=np.int64
)

# Earliest timestamp as temporary time origin
t0_ns = min(
    int(round(emg_time_ms[0] * 1e6)),
    int(force_time_ns[0]),
    int(vr_time_ns[0])
)

# Convert timestamps to seconds
t_emg = (
    emg_time_ms - t0_ns / 1e6
) / 1e3

t_force = (
    force_time_ns - t0_ns
) / 1e9

t_vr = (
    vr_time_ns - t0_ns
) / 1e9


# ==================================================
# 6. Raw Data Information
# ==================================================

def print_data_info(name, t):

    if len(t) < 2:
        raise ValueError(
            f"Not enough samples: {name}"
        )

    if not np.all(np.isfinite(t)):
        raise ValueError(
            f"Invalid timestamp: {name}"
        )

    if np.any(np.diff(t) <= 0):
        raise ValueError(
            f"Non-increasing timestamps: {name}"
        )

    duration = t[-1] - t[0]

    frequency = (
        (len(t) - 1) / duration
    )

    print(f"\n{name}")
    print(f"Samples   : {len(t)}")
    print(f"Duration  : {duration:.3f} s")
    print(f"Frequency : {frequency:.2f} Hz")
    print(f"Start time: {t[0]:.3f} s")
    print(f"End time  : {t[-1]:.3f} s")


print("\n========== Original Data ==========")

print_data_info("EMG", t_emg)
print_data_info("Force", t_force)
print_data_info("VR", t_vr)


# ==================================================
# 7. Find Common Time Range
# ==================================================

common_start = max(
    t_emg[0],
    t_force[0],
    t_vr[0]
)

common_end = min(
    t_emg[-1],
    t_force[-1],
    t_vr[-1]
)

if common_end <= common_start:
    raise ValueError(
        "No overlapping time range."
    )

common_duration = common_end - common_start

print("\n========== Common Time Range ==========")

print(f"Start   : {common_start:.3f} s")
print(f"End     : {common_end:.3f} s")
print(f"Duration: {common_duration:.3f} s")


# ==================================================
# 8. Crop All Sensor Data
# ==================================================

mask_emg = (
    (t_emg >= common_start)
    &
    (t_emg <= common_end)
)

mask_force = (
    (t_force >= common_start)
    &
    (t_force <= common_end)
)

mask_vr = (
    (t_vr >= common_start)
    &
    (t_vr <= common_end)
)

# EMG
emg_ch1 = emg_ch1[mask_emg]
emg_ch2 = emg_ch2[mask_emg]

t_emg = (
    t_emg[mask_emg] - common_start
)

# Force and torque
force_xyz = force_xyz[mask_force]
torque_xyz = torque_xyz[mask_force]

t_force = (
    t_force[mask_force] - common_start
)

# VR position and orientation
vr_xyz = vr_xyz[mask_vr]
vr_quat = vr_quat[mask_vr]

t_vr = (
    t_vr[mask_vr] - common_start
)


# ==================================================
# 9. Cropped Data Information
# ==================================================

print("\n========== Cropped Data ==========")

print_data_info("EMG", t_emg)
print_data_info("Force", t_force)
print_data_info("VR", t_vr)

print(
    f"\nCommon time axis: "
    f"0.000 ~ {common_duration:.3f} s"
)


# ==================================================
# 10. Validate Time Ranges
# ==================================================

WIPE_START = max(0.0, WIPE_START)
WIPE_END = min(common_duration, WIPE_END)

ZOOM_START = max(0.0, ZOOM_START)
ZOOM_END = min(common_duration, ZOOM_END)

if WIPE_END <= WIPE_START:
    raise ValueError(
        "Invalid wiping time range."
    )

if ZOOM_END <= ZOOM_START:
    raise ValueError(
        "Invalid zoom time range."
    )

if not np.all(np.isfinite(vr_xyz)):
    raise ValueError(
        "Invalid VR position data."
    )

print("\n========== Selected Time Range ==========")

print(f"Trial        : {TEST_NAME}")
print(f"Wiping start : {WIPE_START:.3f} s")
print(f"Wiping end   : {WIPE_END:.3f} s")
print(f"Zoom start   : {ZOOM_START:.3f} s")
print(f"Zoom end     : {ZOOM_END:.3f} s")


# ==================================================
# 11. Raw Signal Plot Function
# ==================================================

def plot_raw_signals(
    filename,
    start_time=0.0,
    end_time=None
):

    if end_time is None:
        end_time = common_duration

    fig, axes = plt.subplots(
        6,
        1,
        figsize=(16, 17),
        sharex=True,
        layout="constrained"
    )

    fig.suptitle(
        f"Time-Aligned Raw Sensor Data - {TEST_NAME}",
        fontsize=26
    )

    # ----------------------------------------------
    # CH1: Biceps brachii
    # ----------------------------------------------

    axes[0].plot(
        t_emg,
        emg_ch1,
        color="tab:blue",
        linewidth=0.6
    )

    axes[0].set_title(
        "CH1 - Biceps brachii"
    )

    axes[0].set_ylabel("EMG (mV)")

    # ----------------------------------------------
    # CH2: Triceps brachii
    # ----------------------------------------------

    axes[1].plot(
        t_emg,
        emg_ch2,
        color="tab:orange",
        linewidth=0.6
    )

    axes[1].set_title(
        "CH2 - Triceps brachii"
    )

    axes[1].set_ylabel("EMG (mV)")

    # ----------------------------------------------
    # Force
    # ----------------------------------------------

    for i, label in enumerate(
        ["Fx", "Fy", "Fz"]
    ):

        axes[2].plot(
            t_force,
            force_xyz[:, i],
            label=label,
            linewidth=0.9
        )

    axes[2].set_title(
        "Force (Sensor Frame)"
    )

    axes[2].set_ylabel("Force (N)")
    axes[2].legend(loc="upper right")

    # ----------------------------------------------
    # Torque
    # ----------------------------------------------

    for i, label in enumerate(
        ["Mx", "My", "Mz"]
    ):

        axes[3].plot(
            t_force,
            torque_xyz[:, i],
            label=label,
            linewidth=0.9
        )

    axes[3].set_title(
        "Torque (Sensor Frame)"
    )

    axes[3].set_ylabel("Torque (Nm)")
    axes[3].legend(loc="upper right")

    # ----------------------------------------------
    # VR Position
    # ----------------------------------------------

    for i, label in enumerate(
        ["X", "Y", "Z"]
    ):

        axes[4].plot(
            t_vr,
            vr_xyz[:, i],
            label=label,
            linewidth=1.0
        )

    axes[4].set_title(
        "VR Controller Position"
    )

    axes[4].set_ylabel("Position (m)")
    axes[4].legend(loc="upper right")

    # ----------------------------------------------
    # VR Orientation
    # ----------------------------------------------

    for i, label in enumerate(
        ["qx", "qy", "qz", "qw"]
    ):

        axes[5].plot(
            t_vr,
            vr_quat[:, i],
            label=label,
            linewidth=1.0
        )

    axes[5].set_title(
        "VR Controller Orientation"
    )

    axes[5].set_ylabel("Quaternion")
    axes[5].set_xlabel("Time (s)")
    axes[5].legend(loc="upper right")

    # ----------------------------------------------
    # Common time axis
    # ----------------------------------------------

    for ax in axes:

        ax.grid(True, alpha=0.3)

        ax.set_xlim(
            start_time,
            end_time
        )

    fig.savefig(
        FIG_DIR / filename,
        dpi=SAVE_DPI
    )

    return fig


# ==================================================
# 12. Plot Full Raw Signals
# ==================================================

fig_raw = plot_raw_signals(
    "raw_signals.png"
)


# ==================================================
# 13. Plot Zoomed Raw Signals
# ==================================================

fig_zoom = plot_raw_signals(
    "raw_signals_zoom.png",
    start_time=ZOOM_START,
    end_time=ZOOM_END
)


# ==================================================
# 14. 3D Trajectory Plot Function
# ==================================================

def plot_3d_trajectory(
    points,
    title,
    filename,
    labels=("X (m)", "Y (m)", "Z (m)")
):

    fig = plt.figure(
        figsize=TRAJECTORY_FIGSIZE,
        layout="constrained"
    )

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    # Full trajectory
    ax.plot(
        x,
        y,
        z,
        color=TRAJECTORY_COLOR,
        linewidth=TRAJECTORY_WIDTH,
        label="Trajectory"
    )

    # Start point
    ax.scatter(
        x[0],
        y[0],
        z[0],
        color="green",
        s=MARKER_SIZE,
        label="Start",
        depthshade=False
    )

    # End point
    ax.scatter(
        x[-1],
        y[-1],
        z[-1],
        color="red",
        s=MARKER_SIZE,
        label="End",
        depthshade=False
    )

    # Axis labels
    ax.set_xlabel(
        labels[0],
        fontsize=AXIS_LABEL_SIZE,
        labelpad=12
    )

    ax.set_ylabel(
        labels[1],
        fontsize=AXIS_LABEL_SIZE,
        labelpad=12
    )

    ax.set_zlabel(
        labels[2],
        fontsize=AXIS_LABEL_SIZE,
        labelpad=12
    )

    ax.set_title(
        title,
        fontsize=TITLE_SIZE,
        pad=20
    )

    for axis in ["x", "y", "z"]:
        ax.tick_params(
            axis=axis,
            labelsize=TICK_SIZE
        )

    # Preserve physical scale
    ax.set_box_aspect(
        np.maximum(
            np.ptp(points, axis=0),
            1e-6
        )
    )

    # Viewing angle
    ax.view_init(
        elev=VIEW_ELEV,
        azim=VIEW_AZIM
    )

    ax.set_proj_type("ortho")

    ax.legend(
        loc="upper right",
        fontsize=LEGEND_SIZE
    )

    fig.savefig(
        FIG_DIR / filename,
        dpi=SAVE_DPI
    )

    return fig


# ==================================================
# 15. Original 3D Trajectory
# ==================================================

fig_3d = plot_3d_trajectory(
    vr_xyz,
    "VR Controller 3D Trajectory",
    "vr_trajectory.png"
)


# ==================================================
# 16. Extract Wiping Segment
# ==================================================

mask_wipe = (
    (t_vr >= WIPE_START)
    &
    (t_vr <= WIPE_END)
)

points_wipe = vr_xyz[mask_wipe]
t_wipe = t_vr[mask_wipe]

if len(points_wipe) < 3:
    raise ValueError(
        "Not enough points in wiping segment."
    )

fig_wipe = plot_3d_trajectory(
    points_wipe,
    "3D Trajectory - Wiping Segment",
    "vr_trajectory_wiping_only.png"
)


# ==================================================
# 17. Plane Fitting Using SVD
# ==================================================

def fit_plane_svd(points):

    # Center of point cloud
    centroid = np.mean(
        points,
        axis=0
    )

    centered = points - centroid

    # Singular Value Decomposition
    _, singular_values, vt = np.linalg.svd(
        centered,
        full_matrices=False
    )

    if singular_values[1] < 1e-8:
        raise ValueError(
            "Trajectory is nearly a straight line."
        )

    # ----------------------------------------------
    # Z' axis: fitted plane normal
    # ----------------------------------------------

    normal = vt[2].copy()

    # Keep positive direction consistent
    reference_up = np.array([
        0.0, 1.0, 0.0
    ])

    if np.dot(normal, reference_up) < 0:
        normal = -normal

    normal = (
        normal / np.linalg.norm(normal)
    )

    # ----------------------------------------------
    # X' axis: projected original VR X axis
    # ----------------------------------------------

    reference_x = np.array([
        1.0, 0.0, 0.0
    ])

    # Project reference X axis onto fitted plane
    e1 = reference_x - (
        np.dot(reference_x, normal)
        * normal
    )

    if np.linalg.norm(e1) < 1e-8:
        raise ValueError(
            "Reference X axis is parallel "
            "to the fitted plane normal."
        )

    e1 = e1 / np.linalg.norm(e1)

    # ----------------------------------------------
    # Y' axis: right-handed coordinate system
    # ----------------------------------------------

    e2 = np.cross(
        normal,
        e1
    )

    e2 = e2 / np.linalg.norm(e2)

    # Rotation matrix
    R = np.column_stack([
        e1,
        e2,
        normal
    ])

    return centroid, R, singular_values


# Fit wiping plane
centroid, R, singular_values = fit_plane_svd(
    points_wipe
)

# Transform all cropped VR trajectory points
points_rotated = (
    vr_xyz - centroid
) @ R

# Extract transformed wiping segment
wipe_rotated = points_rotated[mask_wipe]

# Local coordinate system
u = wipe_rotated[:, 0]
v = wipe_rotated[:, 1]
h = wipe_rotated[:, 2]


# ==================================================
# 18. Plane Fitting Information
# ==================================================

mean_distance = np.mean(
    np.abs(h)
)

rms_distance = np.sqrt(
    np.mean(h ** 2)
)

max_distance = np.max(
    np.abs(h)
)

print("\n========== Plane Fitting ==========")

print(f"Wiping start : {WIPE_START:.3f} s")
print(f"Wiping end   : {WIPE_END:.3f} s")
print(f"Wiping points: {len(points_wipe)}")

print("\nPlane center:")
print(centroid)

print("\nPlane normal:")
print(R[:, 2])

print("\nRotation matrix:")
print(R)

print(
    f"\nMean distance: "
    f"{mean_distance * 1000:.2f} mm"
)

print(
    f"RMS distance : "
    f"{rms_distance * 1000:.2f} mm"
)

print(
    f"Max distance : "
    f"{max_distance * 1000:.2f} mm"
)


# ==================================================
# 19. Rotated 3D Trajectory
#     Common settings for all trials
# ==================================================

fig_rotated = plt.figure(
    figsize=TRAJECTORY_FIGSIZE,
    layout="constrained"
)

ax_rotated = fig_rotated.add_subplot(
    111,
    projection="3d"
)

# ----------------------------------------------
# Full trajectory: single blue line
# ----------------------------------------------

ax_rotated.plot(
    points_rotated[:, 0],
    points_rotated[:, 1],
    points_rotated[:, 2],
    color=TRAJECTORY_COLOR,
    linewidth=TRAJECTORY_WIDTH,
    label="Trajectory"
)

# ----------------------------------------------
# Draw fitted plane at Z' = 0
# ----------------------------------------------

margin = 0.01

u_plane = np.linspace(
    u.min() - margin,
    u.max() + margin,
    10
)

v_plane = np.linspace(
    v.min() - margin,
    v.max() + margin,
    10
)

U, V = np.meshgrid(
    u_plane,
    v_plane
)

H = np.zeros_like(U)

ax_rotated.plot_surface(
    U,
    V,
    H,
    color="lightblue",
    alpha=0.25,
    edgecolor="none"
)

# ----------------------------------------------
# Start point
# ----------------------------------------------

ax_rotated.scatter(
    *points_rotated[0],
    color="green",
    s=MARKER_SIZE,
    label="Start",
    depthshade=False
)

# ----------------------------------------------
# End point
# ----------------------------------------------

ax_rotated.scatter(
    *points_rotated[-1],
    color="red",
    s=MARKER_SIZE,
    label="End",
    depthshade=False
)

# ----------------------------------------------
# Title
# ----------------------------------------------

ax_rotated.set_title(
    "3D Wiping Trajectory",
    fontsize=TITLE_SIZE,
    pad=20
)

# ----------------------------------------------
# Axis labels
# ----------------------------------------------

ax_rotated.set_xlabel(
    "X' (m)",
    fontsize=AXIS_LABEL_SIZE,
    labelpad=12
)

ax_rotated.set_ylabel(
    "Y' (m)",
    fontsize=AXIS_LABEL_SIZE,
    labelpad=12
)

ax_rotated.set_zlabel(
    "Z' (m)",
    fontsize=AXIS_LABEL_SIZE,
    labelpad=12
)

# ----------------------------------------------
# Fixed tick positions
# ----------------------------------------------

ax_rotated.set_xticks(COMMON_XTICKS)
ax_rotated.set_yticks(COMMON_YTICKS)
ax_rotated.set_zticks(COMMON_ZTICKS)

for axis in ["x", "y", "z"]:

    ax_rotated.tick_params(
        axis=axis,
        labelsize=TICK_SIZE
    )

# ----------------------------------------------
# Fixed coordinate ranges
# ----------------------------------------------

ax_rotated.set_xlim(COMMON_XLIM)
ax_rotated.set_ylim(COMMON_YLIM)
ax_rotated.set_zlim(COMMON_ZLIM)

# ----------------------------------------------
# Fixed physical scale
# ----------------------------------------------

x_range = (
    COMMON_XLIM[1] - COMMON_XLIM[0]
)

y_range = (
    COMMON_YLIM[1] - COMMON_YLIM[0]
)

z_range = (
    COMMON_ZLIM[1] - COMMON_ZLIM[0]
)

ax_rotated.set_box_aspect((
    x_range,
    y_range,
    z_range
))

# ----------------------------------------------
# Fixed viewing angle
# ----------------------------------------------

ax_rotated.view_init(
    elev=VIEW_ELEV,
    azim=VIEW_AZIM
)

# Orthographic projection
ax_rotated.set_proj_type("ortho")

# Disable automatic axis scaling
ax_rotated.set_autoscale_on(False)

# ----------------------------------------------
# Legend
# ----------------------------------------------

ax_rotated.legend(
    loc="upper right",
    fontsize=LEGEND_SIZE
)

# ----------------------------------------------
# Check fixed coordinate ranges
# ----------------------------------------------

print("\n========== 3D Coordinate Ranges ==========")

for i, (name, limits) in enumerate([
    ("X'", COMMON_XLIM),
    ("Y'", COMMON_YLIM),
    ("Z'", COMMON_ZLIM)
]):

    actual_min = points_rotated[:, i].min()
    actual_max = points_rotated[:, i].max()

    print(
        f"{name} actual range: "
        f"{actual_min:.3f} ~ "
        f"{actual_max:.3f} m"
    )

    print(
        f"{name} display range: "
        f"{limits[0]:.3f} ~ "
        f"{limits[1]:.3f} m"
    )

    if (
        actual_min < limits[0]
        or actual_max > limits[1]
    ):

        print(
            f"WARNING: {name} trajectory "
            f"exceeds the fixed display range."
        )

print("\nViewing angle:")
print(f"Elevation: {VIEW_ELEV}")
print(f"Azimuth  : {VIEW_AZIM}")

print("\nProjection: Orthographic")

# ----------------------------------------------
# Save figure
# ----------------------------------------------

fig_rotated.savefig(
    FIG_DIR / "vr_trajectory_rotated.png",
    dpi=SAVE_DPI
)


# ==================================================
# 20. Flattened 2D Wiping Trajectory
# ==================================================

fig_flat, ax_flat = plt.subplots(
    figsize=(9, 8),
    layout="constrained"
)

ax_flat.plot(
    u,
    v,
    color=TRAJECTORY_COLOR,
    linewidth=0.8,
    alpha=0.7,
    label="Wiping trajectory"
)

ax_flat.scatter(
    u[0],
    v[0],
    color="green",
    s=MARKER_SIZE,
    label="Start"
)

ax_flat.scatter(
    u[-1],
    v[-1],
    color="red",
    s=MARKER_SIZE,
    label="End"
)

ax_flat.set_title(
    "Flattened Wiping Trajectory",
    fontsize=TITLE_SIZE
)

ax_flat.set_xlabel(
    "X' (m)",
    fontsize=AXIS_LABEL_SIZE
)

ax_flat.set_ylabel(
    "Y' (m)",
    fontsize=AXIS_LABEL_SIZE
)

ax_flat.set_aspect(
    "equal",
    adjustable="box"
)

# Fixed coordinate ranges
ax_flat.set_xlim(-0.10, 0.10)
ax_flat.set_ylim(-0.10, 0.10)

# Fixed tick intervals
ax_flat.set_xticks(np.arange(-0.10, 0.101, 0.05))
ax_flat.set_yticks(np.arange(-0.10, 0.101, 0.05))

ax_flat.grid(
    True,
    alpha=0.3
)

ax_flat.legend(
    fontsize=LEGEND_SIZE
)

fig_flat.savefig(
    FIG_DIR / "vr_wiping_flattened.png",
    dpi=SAVE_DPI
)


# ==================================================
# 21. Distance from Fitted Plane
# ==================================================

fig_dist, ax_dist = plt.subplots(
    figsize=(14, 5),
    layout="constrained"
)

ax_dist.plot(
    t_wipe,
    h * 1000,
    color="tab:blue",
    linewidth=0.9,
    label="Signed distance"
)

ax_dist.axhline(
    y=0,
    color="black",
    linestyle="--",
    linewidth=1.0,
    label="Fitted plane"
)

ax_dist.set_title(
    "Distance from Best-fit Plane",
    fontsize=TITLE_SIZE
)

ax_dist.set_xlabel("Time (s)")
ax_dist.set_ylabel("Distance (mm)")

ax_dist.set_xlim(
    WIPE_START,
    WIPE_END
)

ax_dist.grid(
    True,
    alpha=0.3
)

ax_dist.legend(
    fontsize=LEGEND_SIZE
)

fig_dist.savefig(
    FIG_DIR / "vr_wiping_plane_distance.png",
    dpi=SAVE_DPI
)


# ==================================================
# 22. Display Results
# ==================================================

print("\n========== Processing Completed ==========")

print(f"\nTrial: {TEST_NAME}")

print("\nAll figures saved to:")
print(FIG_DIR)

print(
    f"\nCommon time range: "
    f"0 ~ {common_duration:.3f} s"
)

if SHOW_FIGURES:

    plt.show()

else:

    plt.close("all")
