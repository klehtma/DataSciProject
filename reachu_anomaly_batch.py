"""Reach-U anomaly candidate detector with folder-level CSV processing.

Usage:
    python reachu_anomaly_batch.py "/path/to/csv_folder"
    python reachu_anomaly_batch.py "/path/to/csv_folder" --output-folder "/path/to/results"

Every input CSV gets a corresponding *_with_anomaly_2.csv output. The output
retains the original columns and adds Boolean is_anomaly_2. True means the
existing detector selected the row as a candidate for review, not a confirmed
anomaly. A CSV with no session_id column is treated as one trajectory.

Dependencies: numpy, pandas, shapely, pyproj.
"""

# Reach-U anomaaliatuvastaja – täielik lähtekood


## reachu_anomaly_detector.py
"""Reach-U trajectory anomaly candidate detector.

Detects suspicious trajectory records using network coverage
geometry and temporal movement consistency.

Outputs candidates for review, not confirmed removal labels.

!!
Depends on 
    1) candidate_review.py
    2) reachu_anomaly_detector.py
!!
"""


import numpy as np
import pandas as pd

from functools import lru_cache
from collections import defaultdict

from shapely.geometry import Polygon
from pyproj import CRS, Transformer, Geod

geod = Geod(a=6378137.0, f=0.0033528106647474805)

GEOMETRY_COLUMNS = ['eci_nci', 'latitude', 'longitude', 'geometry_type', 'start_angle', 'end_angle', 'inner_radius', 'outer_radius']


# HANDOFF EXPLANATION: Sort input records and group consecutive identical coverage geometries.
def prepare_geometry_runs(raw_data):
    """
    Convert raw Reach-U trajectory records into geometry runs.

    Returns
    -------
    records : DataFrame
        Chronologically sorted records with geometry_run_id.

    runs : DataFrame
        One row per consecutive geometry run.
    """

    required = ["step", "timestamp"] + GEOMETRY_COLUMNS

    missing = [
        column for column in required
        if column not in raw_data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    records = raw_data.copy()

    if records["step"].isna().any():
        raise ValueError("Missing step identifiers")

    if records["step"].duplicated().any():
        raise ValueError("Duplicate step identifiers")

    records["timestamp"] = pd.to_datetime(
        records["timestamp"],
        utc=True,
        errors="raise"
    )

    if records["timestamp"].isna().any():
        raise ValueError("Missing timestamps")

    # Stable chronological ordering.
    records = records.sort_values(
        ["timestamp", "step"],
        kind="mergesort"
    ).reset_index(drop=True)

    # Treat two missing geometry values as equal.
    current = records[GEOMETRY_COLUMNS]
    previous = current.shift()

    same_geometry = (
        current.eq(previous)
        | (current.isna() & previous.isna())
    ).all(axis=1)

    same_geometry.iloc[0] = False

    # New run starts whenever the geometry or cell changes.
    records["geometry_run_id"] = (
        (~same_geometry).cumsum().astype(int)
    )

    runs = (
        records.groupby(
            "geometry_run_id",
            sort=True
        )
        .agg(
            start_step=("step", "first"),
            end_step=("step", "last"),
            start_time=("timestamp", "first"),
            end_time=("timestamp", "last"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            geometry_type=("geometry_type", "first"),
            start_angle=("start_angle", "first"),
            end_angle=("end_angle", "first"),
            inner_radius=("inner_radius", "first"),
            outer_radius=("outer_radius", "first"),
            eci_nci=("eci_nci", "first"),
            n_records=("step", "size")
        )
        .reset_index()
    )

    return records, runs

# HANDOFF EXPLANATION: Convert one CIRCLE/ARC coverage region into a Shapely polygon.
def create_coverage_polygon(row, transformer):

    lat = float(row["latitude"])
    lon = float(row["longitude"])

    outer = float(row["outer_radius"])
    inner = float(row["inner_radius"])

    geometry = row["geometry_type"]

    if geometry == "CIRCLE":
        angles = np.linspace(0, 360, 361)

    elif geometry == "ARC":
        start = float(row["start_angle"])
        end = float(row["end_angle"])

        width = (end - start) % 360

        if width == 0:
            raise ValueError("Invalid ARC angle width")

        angles = np.linspace(
            start, start + width, int(width) + 1
        )

    else:
        raise ValueError("Unknown geometry type")

    # Calculate points along the outer boundary
    outer_points = []

    for angle in angles:
        point_lon, point_lat, _ = geod.fwd(
            lon, lat, angle, outer
        )

        outer_points.append(
            transformer.transform(point_lon, point_lat)
        )

    # Construct region using inner radius
    if geometry == "ARC":

        if inner == 0:
            center = transformer.transform(lon, lat)
            coordinates = outer_points + [center]

        else:
            inner_points = []

            for angle in angles[::-1]:
                point_lon, point_lat, _ = geod.fwd(
                    lon, lat, angle, inner
                )

                inner_points.append(
                    transformer.transform(point_lon, point_lat)
                )

            coordinates = outer_points + inner_points

        return Polygon(coordinates)

    # CIRCLE, optionally with an inner hole
    polygon = Polygon(outer_points)

    if inner > 0:
        inner_points = []

        for angle in angles:
            point_lon, point_lat, _ = geod.fwd(
                lon, lat, angle, inner
            )

            inner_points.append(
                transformer.transform(point_lon, point_lat)
            )

        polygon = polygon.difference(
            Polygon(inner_points)
        )

    return polygon

# HANDOFF EXPLANATION: Create a dataset-specific cached coverage-distance calculator.
def make_region_gap(runs, polygon_factory):
    """
    Creates an independent coverage-region comparison function.

    Parameters
    ----------
    runs:
        Geometry-run DataFrame, ordered chronologically.

    polygon_factory:
        Function accepting (row, transformer)
        and returning a Shapely coverage polygon.

    Returns
    -------
    region_gap(i, j):
        (minimum_distance_m, overlap_area_m2)
    """

    local_runs = runs.reset_index(drop=True).copy()

    @lru_cache(maxsize=50000)
    def region_gap(i, j):
        i, j = int(i), int(j)

        a = local_runs.iloc[i]
        b = local_runs.iloc[j]

        center_lat = (
            float(a["latitude"]) + float(b["latitude"])
        ) / 2

        center_lon = (
            float(a["longitude"]) + float(b["longitude"])
        ) / 2

        local_crs = CRS.from_proj4(
            f"+proj=aeqd "
            f"+lat_0={center_lat} "
            f"+lon_0={center_lon} "
            "+datum=WGS84 +units=m +no_defs"
        )

        transformer = Transformer.from_crs(
            "EPSG:4326",
            local_crs,
            always_xy=True
        )

        polygon_a = polygon_factory(a, transformer)
        polygon_b = polygon_factory(b, transformer)

        distance_m = float(
            polygon_a.distance(polygon_b)
        )

        overlap_m2 = float(
            polygon_a.intersection(polygon_b).area
        )

        return distance_m, overlap_m2

    return region_gap

# HANDOFF EXPLANATION: Find suspicious isolated trajectory records (P1, P5, P6, P7).
def detect_single_record_anomalies(runs, region_gap):
    """
    runs:
        Chronologically ordered geometry-run DataFrame.

    region_gap(i, j):
        Function returning (minimum_gap_m, overlap_area_m2).

    Returns:
        One row per suspicious single-record geometry run.
    """

    seq = runs.reset_index(drop=True)
    cell_ids = seq["eci_nci"].astype("string").fillna("<MISSING>").tolist()

    SPEED_KMH = 300
    MIN_B_GAP_KM = 0.5
    MAX_RETURN_GAP_KM = 1.0
    MIN_EXCESS_KM = 0.5
    MAX_DURATION_S = 1200
    CONTEXT_RUNS = 4
    CONTEXT_SECONDS = 600

    @lru_cache(maxsize=50000)
    def gap_km(i, j):
        distance_m, _ = region_gap(int(i), int(j))
        return float(distance_m) / 1000

    def movement(i, j):
        dt = (
            seq.at[j, "start_time"]
            - seq.at[i, "end_time"]
        ).total_seconds()

        distance = gap_km(i, j)

        if dt < 0 or not np.isfinite(distance):
            return None

        excess = max(0.0, distance - SPEED_KMH * dt / 3600)

        return {
            "gap": distance,
            "dt": dt,
            "excess": excess
        }

    def context_support(positions, anchor, b):
        a_records = 0
        b_records = 0
        a_runs = 0

        for p in positions:
            da = gap_km(p, anchor)
            db = gap_km(p, b)

            if da + 0.25 < db:
                a_records += int(seq.at[p, "n_records"])
                a_runs += 1

            elif db + 0.25 < da:
                b_records += int(seq.at[p, "n_records"])

        return a_records, b_records, a_runs

    results = []

    for b in range(1, len(seq) - 1):

        if int(seq.at[b, "n_records"]) != 1:
            continue

        a, c = b - 1, b + 1

        ab = movement(a, b)
        bc = movement(b, c)
        ac = movement(a, c)

        if any(x is None for x in (ab, bc, ac)):
            continue

        if ac["dt"] > MAX_DURATION_S:
            continue

        if min(ab["gap"], bc["gap"]) < MIN_B_GAP_KM:
            continue

        if max(ab["excess"], bc["excess"]) <= MIN_EXCESS_KM:
            continue

        patterns = []

        if ac["gap"] <= MAX_RETURN_GAP_KM:

            if cell_ids[a] == cell_ids[c]:
                patterns.append("P1")
            else:
                patterns.append("P5")

        elif (
            cell_ids[a] != cell_ids[c]
            and ac["excess"] <= MIN_EXCESS_KM
        ):
            patterns.append("P7")

        if not patterns:
            continue

        before = [
            p for p in range(max(0, b - CONTEXT_RUNS), b)
            if 0 <= (
                seq.at[b, "start_time"]
                - seq.at[p, "end_time"]
            ).total_seconds() <= CONTEXT_SECONDS
        ]

        after = [
            p for p in range(
                b + 1,
                min(len(seq), b + CONTEXT_RUNS + 1)
            )
            if 0 <= (
                seq.at[p, "start_time"]
                - seq.at[b, "end_time"]
            ).total_seconds() <= CONTEXT_SECONDS
        ]

        before_a, before_b, before_runs = context_support(
            before, a, b
        )
        after_a, after_b, after_runs = context_support(
            after, c, b
        )

        stable_context = (
            before_a >= 3
            and after_a >= 3
            and before_runs >= 2
            and after_runs >= 2
            and before_b == 0
            and after_b == 0
        )

        # P6 is an additional stable-context pattern.
        if (
            ac["gap"] <= MAX_RETURN_GAP_KM
            and stable_context
        ):
            patterns.append("P6")

        both_bad = (
            ab["excess"] > MIN_EXCESS_KM
            and bc["excess"] > MIN_EXCESS_KM
        )

        if both_bad and stable_context:
            priority = "high_review"
        elif both_bad:
            priority = "medium_review"
        else:
            priority = "uncertain"

        results.append({
            "step": int(seq.at[b, "start_step"]),
            "patterns": ",".join(patterns),
            "priority": priority,
            "cell_B": cell_ids[b],
            "gap_AB_km": ab["gap"],
            "gap_BC_km": bc["gap"],
            "gap_AC_km": ac["gap"],
            "entry_excess_km": ab["excess"],
            "exit_excess_km": bc["excess"],
            "both_edges_bad": both_bad,
            "before_A_records": before_a,
            "after_A_records": after_a,
            "before_A_runs": before_runs,
            "after_A_runs": after_runs,
            "before_B_records": before_b,
            "after_B_records": after_b
        })

    return pd.DataFrame(results)

# HANDOFF EXPLANATION: Find multi-record side-trip candidates (P3, P4, P8) and P2 context.
def detect_multi_record_anomalies(runs, records, region_gap):
    seq = runs.reset_index(drop=True)
    cells = seq["eci_nci"].astype("string").fillna("<MISSING>").tolist()
    n = len(seq)

    MAX_B_RUNS = 20
    MAX_DURATION_S = 1200
    SPEED_KMH = 300
    BAD_EDGE_KM = 0.5
    MAX_INTERNAL_GAP_KM = 1.5

    # Exact original steps belonging to each geometry run.
    # This does not assume steps are consecutive integers.
    run_step_map = (
        records.groupby("geometry_run_id")["step"]
        .agg(lambda x: set(x.astype(int)))
        .to_dict()
    )

    steps = [
        run_step_map[rid]
        for rid in seq["geometry_run_id"]
    ]

    @lru_cache(maxsize=80000)
    def gap(i, j):
        distance_m, _ = region_gap(int(i), int(j))
        return float(distance_m) / 1000

    @lru_cache(maxsize=80000)
    def movement(i, j):
        dt = (
            seq.at[j, "start_time"]
            - seq.at[i, "end_time"]
        ).total_seconds()

        distance = gap(i, j)

        if dt < 0 or not np.isfinite(distance):
            return None

        excess = max(
            0.0,
            distance - SPEED_KMH * dt / 3600
        )

        return {
            "gap_km": distance,
            "dt_s": dt,
            "excess_km": excess
        }

    edges = [movement(i, i + 1) for i in range(n - 1)]

    bad_edges = {
        i for i, edge in enumerate(edges)
        if edge is not None
        and edge["excess_km"] > BAD_EDGE_KM
    }

    def suspicious_anchor(p):
        if p <= 0 or p >= n - 1:
            return False

        if int(seq.at[p, "n_records"]) != 1:
            return False

        if (p - 1) not in bad_edges or p not in bad_edges:
            return False

        shortcut = movement(p - 1, p + 1)

        return (
            shortcut is not None
            and shortcut["excess_km"] <= BAD_EDGE_KM
        )

    results = []

    for a in sorted(bad_edges):

        upper = min(a + MAX_B_RUNS, n - 2)

        for b_end in range(a + 1, upper + 1):

            c = b_end + 1

            duration = (
                seq.at[c, "start_time"]
                - seq.at[a, "end_time"]
            ).total_seconds()

            if duration > MAX_DURATION_S:
                break

            if duration < 0 or b_end not in bad_edges:
                continue

            b_positions = list(range(a + 1, b_end + 1))
            b_cells = {cells[p] for p in b_positions}

            b_records = sum(
                len(steps[p]) for p in b_positions
            )

            internal_gap = max(
                (
                    gap(p, p + 1)
                    for p in range(a + 1, b_end)
                ),
                default=0.0
            )

            ac = movement(a, c)

            if ac is None:
                continue

            pattern = None

            if cells[a] == cells[c]:
                # Return to the same cell or anchor area.
                if gap(a, c) > 1.0:
                    continue

                # Require the inner group to differ from A.
                if cells[a] in b_cells:
                    continue

                if len(b_cells) == 1 and b_records >= 2:
                    pattern = "P3"

                elif (
                    len(b_cells) >= 2
                    and internal_gap <= MAX_INTERNAL_GAP_KM
                ):
                    pattern = "P4"

            else:
                # Different A/C cells, but direct A-C
                # movement is physically plausible.
                if (
                    len(b_positions) >= 2
                    and len(b_cells) >= 2
                    and internal_gap <= MAX_INTERNAL_GAP_KM
                    and ac["excess_km"] <= BAD_EDGE_KM
                ):
                    pattern = "P8"

            if pattern is None:
                continue

            far_positions = [
                p for p in b_positions
                if min(gap(a, p), gap(p, c)) >= 0.5
            ]

            if not far_positions:
                continue

            candidate_steps = set().union(
                *(steps[p] for p in b_positions)
            )

            far_steps = set().union(
                *(steps[p] for p in far_positions)
            )

            results.append({
                "pattern": pattern,
                "first_step": min(candidate_steps),
                "last_step": max(candidate_steps),
                "candidate_steps": candidate_steps,
                "n_B_runs": len(b_positions),
                "n_B_cells": len(b_cells),
                "n_B_records": len(candidate_steps),
                "far_B_records": len(far_steps),
                "far_fraction": (
                    len(far_steps) / len(candidate_steps)
                ),
                "duration_s": duration,
                "gap_AC_km": ac["gap_km"],
                "entry_excess_km": edges[a]["excess_km"],
                "exit_excess_km": edges[b_end]["excess_km"],
                "max_internal_gap_km": internal_gap,
                "anchor_risk": (
                    suspicious_anchor(a)
                    or suspicious_anchor(c)
                ),
                "contains_anchor_cell": (
                    cells[a] in b_cells
                    or cells[c] in b_cells
                )
            })

    # P2: alternating A-B-A-B-A cell pattern.
    # Context only: we do not assume B is the wrong side.
    pingpong = []

    for p in range(n - 4):
        window = cells[p:p + 5]

        if not (
            window[0] == window[2] == window[4]
            and window[1] == window[3]
            and window[0] != window[1]
        ):
            continue

        if gap(p, p + 1) < 0.5:
            continue

        if not any(
            i in bad_edges for i in range(p, p + 4)
        ):
            continue

        context_steps = set().union(
            *(steps[i] for i in range(p, p + 5))
        )

        pingpong.append({
            "first_step": min(context_steps),
            "last_step": max(context_steps),
            "context_steps": context_steps,
            "cell_A": window[0],
            "cell_B": window[1],
            "n_records": len(context_steps)
        })

    return pd.DataFrame(results), pd.DataFrame(pingpong)

# HANDOFF EXPLANATION: Merge pattern evidence and create per-record candidate priorities.
def combine_detector_results(
    single,
    multi,
    pingpong,
    valid_steps,
    initial_steps=None
):
    valid_steps = set(map(int, valid_steps))
    initial_steps = set(map(int, initial_steps or []))

    evidence = defaultdict(lambda: {
        "patterns": set(),
        "single_priorities": set(),
        "anchor_risk": False,
        "strong_B_group": False,
        "episode_ids": set()
    })

    # 1. Single-record candidates
    for row in single.itertuples(index=False):
        step = int(row.step)

        if step not in valid_steps:
            continue

        info = evidence[step]

        info["patterns"].update(
            row.patterns.split(",")
        )
        info["single_priorities"].add(row.priority)

    # 2. Multi-record candidate episodes
    for index, row in enumerate(multi.itertuples(index=False)):
        pattern = str(row.pattern)
        episode_id = f"{pattern}_{index:04d}"

        strong_group = (
            not bool(row.anchor_risk)
            and not bool(row.contains_anchor_cell)
            and float(row.far_fraction) >= 0.8
            and int(row.n_B_records) <= 40
        )

        for step in row.candidate_steps:
            step = int(step)

            if step not in valid_steps:
                continue

            info = evidence[step]

            info["patterns"].add(pattern)
            info["anchor_risk"] |= bool(row.anchor_risk)
            info["strong_B_group"] |= strong_group
            info["episode_ids"].add(episode_id)

    # 3. Ping-pong episodes are context, not removal evidence
    pingpong_steps = set()

    for row in pingpong.itertuples(index=False):
        pingpong_steps.update(
            int(s) for s in row.context_steps
        )

    pingpong_steps &= valid_steps

    # 4. Keep initial candidates too
    candidate_steps = (
        set(evidence)
        | (initial_steps & valid_steps)
    )

    rows = []

    for step in sorted(candidate_steps):
        info = evidence[step]

        patterns = sorted(info["patterns"])
        priorities = info["single_priorities"]

        if "high_review" in priorities:
            priority = "high_review"

        elif info["anchor_risk"]:
            priority = "anchor_review"

        elif (
            "medium_review" in priorities
            or info["strong_B_group"]
        ):
            priority = "medium_review"

        else:
            priority = "uncertain"

        rows.append({
            "step": step,
            "detector": "trajectory_patterns",
            "initial_candidate": step in initial_steps,
            "patterns": ",".join(patterns),
            "n_patterns": len(patterns),
            "n_multi_hypotheses": len(info["episode_ids"]),
            "P2_context": step in pingpong_steps,
            "anchor_risk": info["anchor_risk"],
            "strong_B_group": info["strong_B_group"],
            "review_priority": priority,
            "suggested_action": "uncertain"
        })

    return pd.DataFrame(rows)

# HANDOFF EXPLANATION: Run single-record and multi-record detectors together.
def detect_anomalies(runs, records, region_gap, initial_steps=None):
    """
    Main detection function.

    Inputs:
        runs: geometry-run table
        records: original records with geometry_run_id
        region_gap: geometry comparison function
        initial_steps: optional additional detector candidates

    Output:
        candidates, single, multi, pingpong
    """

    single = detect_single_record_anomalies(
        runs, region_gap
    )

    multi, pingpong = detect_multi_record_anomalies(
        runs, records, region_gap
    )

    candidates = combine_detector_results(
        single=single,
        multi=multi,
        pingpong=pingpong,
        valid_steps=records["step"],
        initial_steps=initial_steps
    )

    return candidates, single, multi, pingpong


# HANDOFF EXPLANATION: Run preprocessing and detection directly on a raw DataFrame.
def analyze_dataframe(raw_data, initial_steps=None):
    """Run the full detector directly on a raw Reach-U DataFrame.

    Returns:
        candidates, single, multi, pingpong, records, runs
    """

    records, runs = prepare_geometry_runs(raw_data)

    region_gap = make_region_gap(
        runs,
        create_coverage_polygon
    )

    candidates, single, multi, pingpong = detect_anomalies(
        runs,
        records,
        region_gap,
        initial_steps=initial_steps
    )

    return candidates, single, multi, pingpong, records, runs

## candidate_review.py


# HANDOFF EXPLANATION: Separate suspicious anchor records from affected B-group records.
def audit_anchor_roles(runs, multi, candidates, region_gap):
    seq = runs.reset_index(drop=True)

    start_pos = {
        int(s): i for i, s in enumerate(seq["start_step"])
    }
    end_pos = {
        int(s): i for i, s in enumerate(seq["end_step"])
    }

    @lru_cache(maxsize=20000)
    def movement(p, q):
        gap_m, _ = region_gap(int(p), int(q))

        dt = (
            seq.at[q, "start_time"]
            - seq.at[p, "end_time"]
        ).total_seconds()

        if dt < 0 or not np.isfinite(gap_m):
            return None

        gap_km = float(gap_m) / 1000
        excess = max(0, gap_km - 300 * dt / 3600)

        return gap_km, excess

    anchor_rows = []
    episode_rows = []
    affected_B_steps = set()

    for idx, row in enumerate(multi.itertuples(index=False)):
        first = start_pos[int(row.first_step)]
        last = end_pos[int(row.last_step)]

        anchors = [
            ("A", first - 1),
            ("C", last + 1)
        ]

        suspicious = []

        for side, p in anchors:
            if not (0 < p < len(seq) - 1):
                continue

            if int(seq.at[p, "n_records"]) != 1:
                continue

            incoming = movement(p - 1, p)
            outgoing = movement(p, p + 1)
            shortcut = movement(p - 1, p + 1)

            if any(
                result is None
                for result in (incoming, outgoing, shortcut)
            ):
                continue

            if (
                incoming[1] > 0.5
                and outgoing[1] > 0.5
                and shortcut[1] <= 0.5
            ):
                step = int(seq.at[p, "start_step"])
                suspicious.append(step)

                anchor_rows.append({
                    "anchor_step": step,
                    "side": side,
                    "pattern": row.pattern,
                    "episode_first": int(row.first_step),
                    "episode_last": int(row.last_step),
                    "entry_excess_km": incoming[1],
                    "exit_excess_km": outgoing[1],
                    "shortcut_excess_km": shortcut[1]
                })

        if suspicious:
            affected_B_steps.update(
                int(s) for s in row.candidate_steps
            )

        episode_rows.append({
            "episode": idx,
            "pattern": row.pattern,
            "first_step": int(row.first_step),
            "last_step": int(row.last_step),
            "original_anchor_risk": bool(row.anchor_risk),
            "verified_anchor_risk": bool(suspicious),
            "suspect_anchor_steps": sorted(set(suspicious))
        })

    anchor_details = pd.DataFrame(
        anchor_rows,
        columns=[
            "anchor_step", "side", "pattern",
            "episode_first", "episode_last",
            "entry_excess_km", "exit_excess_km",
            "shortcut_excess_km"
        ]
    )

    episode_audit = pd.DataFrame(episode_rows)

    anchor_steps = set(anchor_details["anchor_step"])

    reviewed = candidates.copy()

    reviewed["suspected_anchor"] = (
        reviewed["step"].isin(anchor_steps)
    )

    reviewed["B_in_risky_episode"] = (
        reviewed["step"].isin(affected_B_steps)
    )

    reviewed["anchor_role"] = "none"

    reviewed.loc[
        reviewed["B_in_risky_episode"],
        "anchor_role"
    ] = "B_near_suspect_anchor"

    reviewed.loc[
        reviewed["suspected_anchor"],
        "anchor_role"
    ] = "suspect_anchor"

    reviewed.loc[
        reviewed["suspected_anchor"]
        & reviewed["B_in_risky_episode"],
        "anchor_role"
    ] = "both_roles"

    return reviewed, anchor_details, episode_audit


# HANDOFF EXPLANATION: Public API: process sessions and return candidate records.
def run_detector(
    raw_data,
    session_col=None,
    assume_single_session=False
):
    """Run detection and return review candidates."""

    if session_col is None and "session_id" in raw_data.columns:
        session_col = "session_id"

    if session_col is None:
        if not assume_single_session:
            raise ValueError(
                "No session column. Use "
                "assume_single_session=True only for "
                "a verified single trajectory."
            )

        groups = [("single", raw_data)]

    else:
        if session_col not in raw_data.columns:
            raise ValueError(
                f"Missing session column: {session_col}"
            )

        if raw_data[session_col].isna().any():
            raise ValueError("Missing session IDs")

        groups = raw_data.groupby(
            session_col, sort=False
        )

    outputs = []

    for session_id, frame in groups:

        if len(frame) < 3:
            continue

        candidates, single, multi, pingpong, records, runs = (
            analyze_dataframe(frame)
        )

        if candidates.empty:
            continue

        region_gap = make_region_gap(
            runs, create_coverage_polygon
        )

        reviewed, anchors, episodes = audit_anchor_roles(
            runs, multi, candidates, region_gap
        )

        reviewed["original_priority"] = reviewed["review_priority"]

        # A risky episode does not mean every B record is wrong.
        reviewed.loc[
            reviewed["review_priority"] == "anchor_review",
            "review_priority"
        ] = "uncertain"

        reviewed.loc[
            reviewed["B_in_risky_episode"],
            "review_priority"
        ] = "context_review"

        reviewed.loc[
            reviewed["suspected_anchor"],
            "review_priority"
        ] = "anchor_review"

        reviewed.loc[
            reviewed["original_priority"] == "high_review",
            "review_priority"
        ] = "high_review"

        reviewed.insert(0, "session_id", str(session_id))

        outputs.append(reviewed)

    if not outputs:
        return pd.DataFrame(columns=[
            "session_id", "step", "patterns",
            "review_priority", "suggested_action"
        ])

    return pd.concat(outputs, ignore_index=True)

## Batch runner: process every CSV in a folder and add is_anomaly_2.

import argparse
from pathlib import Path


def _step_as_int(value):
    """Normalize a step value the same way the detector does."""
    try:
        if pd.isna(value):
            return None
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def add_anomaly_flag(
    raw_data,
    session_col=None,
    flag_col="is_anomaly_2",
):
    """Return a copy of raw_data with a Boolean anomaly-candidate flag.

    If session_col is omitted, run_detector() automatically uses "session_id"
    when that column exists. If it does not exist, the data is treated as one
    trajectory (one session per CSV file).

    A True value means that the detector returned the record as a candidate
    for review. It does not mean that the record is a confirmed anomaly.
    """
    effective_session_col = session_col
    if effective_session_col is None and "session_id" in raw_data.columns:
        effective_session_col = "session_id"

    result = run_detector(
        raw_data,
        session_col=effective_session_col,
        assume_single_session=(effective_session_col is None),
    )

    output = raw_data.copy()
    output[flag_col] = False

    if result.empty:
        return output, result

    candidate_steps = set()
    if effective_session_col is None:
        candidate_steps = {
            step
            for step in result["step"].map(_step_as_int)
            if step is not None
        }
        output[flag_col] = output["step"].map(
            lambda value: _step_as_int(value) in candidate_steps
        )
    else:
        candidate_pairs = set()
        for session_id, raw_step in zip(
            result["session_id"], result["step"]
        ):
            normalized_step = _step_as_int(raw_step)
            if normalized_step is not None:
                candidate_pairs.add((str(session_id), normalized_step))
        output[flag_col] = [
            (str(session_id), step) in candidate_pairs
            if step is not None else False
            for session_id, step in zip(
                output[effective_session_col],
                output["step"].map(_step_as_int),
            )
        ]

    return output, result


def process_csv_file(input_path, output_path, session_col=None):
    """Process one CSV and save all original columns plus is_anomaly_2."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    data = pd.read_csv(input_path)
    flagged_data, candidates = add_anomaly_flag(
        data,
        session_col=session_col,
        flag_col="is_anomaly_2",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    flagged_data.to_csv(output_path, index=False)

    return len(data), int(flagged_data["is_anomaly_2"].sum()), len(candidates)


def process_folder(
    input_folder,
    output_folder=None,
    session_col=None,
    recursive=False,
):
    """Process all CSV files in a folder, writing separate output CSVs.

    Output filenames end in "_with_anomaly_2.csv". The relative folder
    structure is preserved when recursive=True.
    """
    input_folder = Path(input_folder).expanduser().resolve()
    if not input_folder.is_dir():
        raise NotADirectoryError(f"Input folder does not exist: {input_folder}")

    if output_folder is None:
        output_folder = input_folder / "anomaly_2_output"
    output_folder = Path(output_folder).expanduser().resolve()
    output_folder.mkdir(parents=True, exist_ok=True)

    paths = input_folder.rglob("*") if recursive else input_folder.iterdir()
    csv_files = []
    output_root = output_folder

    for path in paths:
        if not path.is_file() or path.suffix.lower() != ".csv":
            continue

        resolved = path.resolve()

        # Do not process files from the output directory on a recursive run.
        try:
            resolved.relative_to(output_root)
            continue
        except ValueError:
            pass

        # Avoid processing files generated by an earlier run when the user
        # deliberately chooses the input folder itself as the output folder.
        if path.stem.endswith("_with_anomaly_2"):
            continue

        csv_files.append(path)

    csv_files.sort()
    if not csv_files:
        print(f"No CSV files found in: {input_folder}")
        return 0, 0

    successful = 0
    failed = 0

    for input_path in csv_files:
        relative_parent = input_path.parent.relative_to(input_folder)
        output_path = (
            output_folder
            / relative_parent
            / f"{input_path.stem}_with_anomaly_2.csv"
        )

        try:
            rows, flagged, candidate_count = process_csv_file(
                input_path,
                output_path,
                session_col=session_col,
            )
            successful += 1
            print(
                f"OK: {input_path.name} | rows={rows} | "
                f"is_anomaly_2=True: {flagged} | "
                f"candidate rows={candidate_count} | saved={output_path}"
            )
        except Exception as exc:
            failed += 1
            print(f"ERROR: {input_path} | {type(exc).__name__}: {exc}")

    print(
        f"\nFinished. Successful files: {successful}; "
        f"failed files: {failed}; total CSV files: {len(csv_files)}"
    )
    return successful, failed


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run the Reach-U anomaly candidate detector on every CSV in a folder "
            "and add the Boolean column is_anomaly_2."
        )
    )

    parser.add_argument(
        "input_folder",
        nargs="?",
        help="Folder containing the input CSV files",
        default="../data"
    )
    parser.add_argument(
        "--output-folder",
        default=None,
        help=(
            "Folder for processed CSVs. Default: "
            "<input_folder>/anomaly_2_output"
        ),
    )
    parser.add_argument(
        "--session-col",
        default=None,
        help=(
            "Optional name of the column identifying separate sessions. "
            "Defaults to session_id when present; otherwise each CSV is "
            "treated as one session."
        ),
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Also process CSV files in subfolders",
    )

    args = parser.parse_args()
    successful, failed = process_folder(
        input_folder=args.input_folder,
        output_folder=args.output_folder,
        session_col=args.session_col,
        recursive=args.recursive,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
