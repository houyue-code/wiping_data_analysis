from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Patch


# ==================================================
# 1. Parameter Settings
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "comparison"

OUT_DIR = INPUT_DIR / "same_force_cci"


# Muscle group:
# "both"      : Upper arm and forearm
# "upper_arm" : Biceps and Triceps
# "forearm"   : FCR and ECRL

MUSCLE_GROUP = "both"


# Normal force bin width (N)

FORCE_BIN_WIDTH_N = 2.0


# Minimum normal compression force

MIN_FORCE_N = 0.0


# Maximum normal compression force
# None: automatically determine the common range

MAX_FORCE_N = None


# Minimum accumulated valid duration
# in each force bin for EACH trial

MIN_VALID_DURATION_S = 0.5


# Show outliers in boxplots

SHOW_FLIERS = False


# Figure settings

SHOW_FIGURES = True

SAVE_DPI = 300


# ==================================================
# 2. Trial Settings
# ==================================================

GROUPS = {

    "upper_arm": (

        "Upper arm (Biceps / Triceps)",

        [
            ("test02", "Success", "tab:blue"),
            ("test03", "Success", "tab:cyan"),
            ("test04", "Failure", "tab:red"),
        ]
    ),

    "forearm": (

        "Forearm (FCR / ECRL)",

        [
            ("test07", "Success", "tab:blue"),
            ("test08", "Success", "tab:cyan"),
            ("test09", "Failure", "tab:red"),
        ]
    )
}


plt.rcParams.update({

    "font.size": 13,

    "axes.titlesize": 17,

    "axes.labelsize": 15,

    "xtick.labelsize": 12,

    "ytick.labelsize": 12,

    "legend.fontsize": 11
})


# ==================================================
# 3. Load Synchronized Data
# ==================================================

def load_trial(name, result, color):

    path = (
        INPUT_DIR
        / f"{name}_full_wiping_synchronized.csv"
    )

    df = pd.read_csv(path)

    required_columns = [

        "trial_time_s",

        "rudolph_cci",

        "pressing_force_N",

        "valid"
    ]

    missing = (
        set(required_columns)
        - set(df.columns)
    )

    if missing:

        raise ValueError(

            f"{path.name}: "
            f"Missing columns {sorted(missing)}"
        )

    # ----------------------------------------------
    # Convert numerical columns
    # ----------------------------------------------

    for col in required_columns[:3]:

        df[col] = pd.to_numeric(

            df[col],

            errors="coerce"
        )

    df = (

        df.sort_values("trial_time_s")

        .drop_duplicates("trial_time_s")
    )

    # ----------------------------------------------
    # Extract synchronized data
    # ----------------------------------------------

    time = df[
        "trial_time_s"
    ].to_numpy(dtype=float)

    force = df[
        "pressing_force_N"
    ].to_numpy(dtype=float)

    cci = df[
        "rudolph_cci"
    ].to_numpy(dtype=float)

    valid = (
        df["valid"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0"])
        .to_numpy(copy=True)
    )

    valid &= (

        np.isfinite(time)

        & np.isfinite(force)

        & np.isfinite(cci)

        & (cci >= 0)
    )

    # ----------------------------------------------
    # Calculate sampling interval
    # ----------------------------------------------

    diffs = np.diff(

        time[np.isfinite(time)]
    )

    diffs = diffs[diffs > 0]

    if len(diffs) == 0:

        raise ValueError(

            f"{name}: Insufficient timestamps."
        )

    dt = float(

        np.median(diffs)
    )

    if not np.allclose(

        diffs,

        dt,

        rtol=0.01,

        atol=1e-7
    ):

        warnings.warn(

            f"{name}: Irregular sampling intervals. "

            "Duration is estimated from the "

            "median sample interval."
        )

    # ----------------------------------------------
    # Select valid force range
    # ----------------------------------------------

    eligible = (

        valid

        & (force >= MIN_FORCE_N)
    )

    if MAX_FORCE_N is not None:

        eligible &= (

            force < MAX_FORCE_N
        )

    if not eligible.any():

        raise ValueError(

            f"{name}: No valid samples "
            "in the selected force range."
        )

    print(

        f"{name}: {result}, "

        f"{eligible.sum()} valid samples, "

        f"Normal force range = "

        f"{force[eligible].min():.2f} - "

        f"{force[eligible].max():.2f} N"
    )

    return {

        "name": name,

        "result": result,

        "color": color,

        "t": time,

        "f": force,

        "c": cci,

        "eligible": eligible,

        "dt": dt
    }


# ==================================================
# 4. Count Continuous Visits to Force Bins
# ==================================================

def count_runs(time, mask, dt):

    idx = np.flatnonzero(mask)

    if len(idx) == 0:

        return 0

    # A new visit starts when the force leaves the bin
    # and enters it again, or when data are missing.

    number_of_runs = 1 + int(

        np.count_nonzero(

            (np.diff(idx) != 1)

            | (np.diff(time[idx]) > 1.5 * dt)
        )
    )

    return number_of_runs


# ==================================================
# 5. Analyze CCI at Comparable Normal Force
# ==================================================

def analyze_group(key):

    title, configs = GROUPS[key]

    # ----------------------------------------------
    # Check input files
    # ----------------------------------------------

    missing = [

        name

        for name, _, _ in configs

        if not (

            INPUT_DIR
            / f"{name}_full_wiping_synchronized.csv"

        ).is_file()
    ]

    if missing:

        print(

            f"\nSkipping {key}: "

            f"Missing synchronized CSVs for "

            f"{', '.join(missing)}"
        )

        print(

            "Run 03_compare_trials.py "

            "with correlation analysis enabled."
        )

        return None

    print(

        f"\n========== {title} =========="
    )

    # ----------------------------------------------
    # Load all trials
    # ----------------------------------------------

    trials = [

        load_trial(*config)

        for config in configs
    ]

    # ----------------------------------------------
    # Determine common force range
    # ----------------------------------------------

    upper = min(

        trial["f"][trial["eligible"]].max()

        for trial in trials
    )

    if MAX_FORCE_N is not None:

        upper = min(

            upper,

            MAX_FORCE_N
        )

    # ----------------------------------------------
    # Create force bins
    #
    # Example:
    # 0-2 N
    # 2-4 N
    # 4-6 N
    # ...
    # ----------------------------------------------

    n_bins = max(

        1,

        int(

            np.floor(

                (upper - MIN_FORCE_N)

                / FORCE_BIN_WIDTH_N
            )
        ) + 1
    )

    edges = (

        MIN_FORCE_N

        + np.arange(n_bins + 1)

        * FORCE_BIN_WIDTH_N
    )

    rows = []

    retained = []

    # ----------------------------------------------
    # Analyze each force bin
    # ----------------------------------------------

    for lo, hi in zip(

        edges[:-1],

        edges[1:]
    ):

        if MAX_FORCE_N is not None:

            hi = min(

                hi,

                MAX_FORCE_N
            )

        if hi <= lo:

            continue

        bin_rows = []

        values = []

        # ------------------------------------------
        # Extract CCI for each trial
        # ------------------------------------------

        for trial in trials:

            mask = (

                trial["eligible"]

                & (trial["f"] >= lo)

                & (trial["f"] < hi)
            )

            cci = trial["c"][mask]

            force = trial["f"][mask]

            # Accumulated time in this force bin

            duration = (

                len(cci)

                * trial["dt"]
            )

            # Check sufficient data

            enough = (

                duration + 1e-9

                >= MIN_VALID_DURATION_S
            )

            # --------------------------------------
            # Calculate CCI statistics
            # --------------------------------------

            if len(cci):

                q1, median, q3 = np.percentile(

                    cci,

                    [25, 50, 75]
                )

                cci_mean = np.mean(cci)

                force_median = np.median(force)

            else:

                q1 = np.nan

                median = np.nan

                q3 = np.nan

                cci_mean = np.nan

                force_median = np.nan

            # --------------------------------------
            # Save statistics
            # --------------------------------------

            bin_rows.append({

                "Muscle_group": key,

                "Trial": trial["name"],

                "Result": trial["result"],

                "Force_lower_N": lo,

                "Force_upper_N_exclusive": hi,

                "Samples": len(cci),

                "Valid_duration_s": duration,

                "Number_of_contiguous_visits":

                    count_runs(

                        trial["t"],

                        mask,

                        trial["dt"]
                    ),

                "Force_median_N":

                    force_median,

                "CCI_mean":

                    cci_mean,

                "CCI_Q1":

                    q1,

                "CCI_median":

                    median,

                "CCI_Q3":

                    q3,

                "Enough_data":

                    enough
            })

            values.append(cci)

        # ------------------------------------------
        # Keep bins only when ALL trials have
        # sufficient valid data.
        # ------------------------------------------

        keep = all(

            row["Enough_data"]

            for row in bin_rows
        )

        for row in bin_rows:

            row["Plotted_common_bin"] = keep

        rows.extend(bin_rows)

        if keep:

            retained.append(

                (lo, hi, values)
            )

            print(

                f"\nForce bin: "

                f"{lo:g}-{hi:g} N"
            )

            for row in bin_rows:

                print(

                    f"  {row['Trial']}: "

                    f"CCI median = "

                    f"{row['CCI_median']:.3f}, "

                    f"Duration = "

                    f"{row['Valid_duration_s']:.2f} s"
                )

    # ----------------------------------------------
    # Save statistics CSV
    # ----------------------------------------------

    table = pd.DataFrame(rows)

    csv_path = (

        OUT_DIR

        / f"cci_same_force_{key}.csv"
    )

    table.to_csv(

        csv_path,

        index=False,

        float_format="%.6f"
    )

    print(

        f"\nStatistics saved to: {csv_path}"
    )

    if not retained:

        print(

            f"\n{key}: "

            "No force bin meets the minimum "

            "duration in all trials."
        )

        print(

            "Check the CSV for valid duration "

            "and sample counts."
        )

    return {

        "key": key,

        "title": title,

        "trials": trials,

        "bins": retained
    }


# ==================================================
# 6. Draw CCI Boxplots
# ==================================================

def draw_group(ax, group):

    ax.set_title(

        group["title"],

        fontsize=18
    )

    ax.set_xlabel(

        "Estimated Normal Compression (N)",

        fontsize=15
    )

    ax.set_ylabel(

        "Rudolph CCI",

        fontsize=15
    )

    ax.grid(

        axis="y",

        alpha=0.25
    )

    ax.set_axisbelow(True)

    bins = group["bins"]

    # ----------------------------------------------
    # No valid common force bins
    # ----------------------------------------------

    if not bins:

        ax.text(

            0.5,

            0.5,

            "No common force bins\n"

            "with sufficient data",

            ha="center",

            va="center",

            transform=ax.transAxes
        )

        ax.set_xticks([])

        return

    # ----------------------------------------------
    # Boxplot positions
    # ----------------------------------------------

    x = np.arange(

        len(bins)
    )

    offsets = [

        -0.25,

        0.0,

        0.25
    ]

    # ----------------------------------------------
    # Draw each trial separately
    # ----------------------------------------------

    for j, trial in enumerate(

        group["trials"]
    ):

        color = trial["color"]

        values = [

            b[2][j]

            for b in bins
        ]

        ax.boxplot(

            values,

            positions=x + offsets[j],

            widths=0.20,

            patch_artist=True,

            manage_ticks=False,

            showfliers=SHOW_FLIERS,

            whis=1.5,

            boxprops={

                "facecolor": color,

                "alpha": 0.23,

                "edgecolor": color
            },

            medianprops={

                "color": color,

                "linewidth": 2.0
            },

            whiskerprops={

                "color": color,

                "linewidth": 1.3
            },

            capprops={

                "color": color,

                "linewidth": 1.3
            }
        )

    # ----------------------------------------------
    # X-axis settings
    # ----------------------------------------------

    labels = [

        f"{lo:g}-{hi:g}"

        for lo, hi, _ in bins
    ]

    ax.set_xticks(

        x,

        labels
    )

    if len(bins) > 8:

        ax.tick_params(

            axis="x",

            labelrotation=45
        )

    ax.set_xlim(

        -0.6,

        len(bins) - 0.4
    )

    ax.set_ylim(

        bottom=0
    )

    # ----------------------------------------------
    # Legend
    # ----------------------------------------------

    legend_handles = [

        Patch(

            facecolor=trial["color"],

            alpha=0.55,

            label=(

                f"{trial['name']} "

                f"({trial['result']})"
            )
        )

        for trial in group["trials"]
    ]

    ax.legend(

        handles=legend_handles,

        loc="best"
    )


# ==================================================
# 7. Main Analysis
# ==================================================

def main():

    # ----------------------------------------------
    # Check settings
    # ----------------------------------------------

    if MUSCLE_GROUP not in (

        "both",

        "upper_arm",

        "forearm"
    ):

        raise ValueError(

            "MUSCLE_GROUP must be "

            "'both', 'upper_arm' or 'forearm'."
        )

    if (

        FORCE_BIN_WIDTH_N <= 0

        or MIN_VALID_DURATION_S <= 0

        or MIN_FORCE_N < 0
    ):

        raise ValueError(

            "Check force bin and duration settings."
        )

    if (

        MAX_FORCE_N is not None

        and MAX_FORCE_N <= MIN_FORCE_N
    ):

        raise ValueError(

            "MAX_FORCE_N must exceed MIN_FORCE_N."
        )

    OUT_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    # ----------------------------------------------
    # Select muscle groups
    # ----------------------------------------------

    if MUSCLE_GROUP == "both":

        keys = [

            "upper_arm",

            "forearm"
        ]

    else:

        keys = [

            MUSCLE_GROUP
        ]

    # ----------------------------------------------
    # Analyze selected groups
    # ----------------------------------------------

    results = [

        analyze_group(key)

        for key in keys
    ]

    results = [

        result

        for result in results

        if result is not None
    ]

    if not results:

        print(

            "\nNo complete muscle group available."

            "\nNo figures generated."
        )

        return

    # ==============================================
    # 8. Individual Figures
    # ==============================================

    for group in results:

        width = max(

            8,

            len(group["bins"]) * 1.1 + 2
        )

        fig, ax = plt.subplots(

            figsize=(width, 5.8),

            layout="constrained"
        )

        draw_group(

            ax,

            group
        )

        fig.suptitle(

            "CCI at Comparable Normal Force\n"

            "(Full Wiping Intervals)",

            fontsize=19
        )

        path = (

            OUT_DIR

            / f"cci_same_force_{group['key']}.png"
        )

        fig.savefig(

            path,

            dpi=SAVE_DPI,

            bbox_inches="tight"
        )

        print(

            f"\nFigure saved to: {path}"
        )

    # ==============================================
    # 9. Combined Figure
    # Upper Arm and Forearm
    # ==============================================

    if len(results) == 2:

        width = max(

            14,

            sum(

                max(4, len(group["bins"]))

                for group in results

            ) * 1.05 + 3
        )

        fig, axes = plt.subplots(

            1,

            2,

            figsize=(width, 6),

            sharey=True,

            layout="constrained"
        )

        for ax, group in zip(

            axes,

            results
        ):

            draw_group(

                ax,

                group
            )

        fig.suptitle(

            "CCI at Comparable Normal Force\n"

            "(Full Wiping Intervals)",

            fontsize=22
        )

        path = (

            OUT_DIR

            / "cci_same_force_both.png"
        )

        fig.savefig(

            path,

            dpi=SAVE_DPI,

            bbox_inches="tight"
        )

        print(

            f"\nCombined figure saved to: {path}"
        )

    # ==============================================
    # 10. Display Results
    # ==============================================

    print(

        "\n========== Analysis Completed =========="
    )

    print(

        f"\nResults saved to:\n{OUT_DIR}"
    )

    print(

        "\nBox: Q1-Q3"

        "\nCenter line: Median"

        "\nWhiskers: 1.5 x IQR rule"
    )

    print(

        "\nNote: Samples within each trial "

        "are not independent observations."
    )

    print(

        "Very low normal force may include "

        "non-contact or unloaded phases."
    )

    print(

        "Different muscle groups use "

        "separate normalization references."
    )

    if SHOW_FIGURES:

        plt.show()

    else:

        plt.close("all")


# ==================================================
# 11. Execute
# ==================================================

if __name__ == "__main__":

    main()