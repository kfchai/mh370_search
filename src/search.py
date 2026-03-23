"""
MH370 Multi-Signal Fusion Search Analysis
==========================================
Combines Inmarsat BTO/BFO arcs, WSPR signal anomalies, debris drift
reversal, and hydroacoustic data to produce a crash location probability
heatmap over the Indian Ocean.

Data sources:
  Channel 1: Inmarsat BTO arcs + BFO velocity constraints
  Channel 2: Debris drift reversal from 20 recovery locations
  Channel 3: WSPR HF propagation anomalies (Fresnel zone intersection)
  Channel 4: Hydroacoustic analysis (Diego Garcia CTBTO station)
  Channel 5: Monte Carlo trajectory simulation
  Channel 6: Search area elimination (240,431 km2 searched, no find)

Fusion method: Bayesian signal fusion — weighted multiplication of
independent probability grids with physical constraints.
"""

import json
import csv
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# =========================================================================
# Grid definition — search area in the Indian Ocean
# =========================================================================

# Grid covers 15S-45S, 75E-120E (the broad search region)
LAT_MIN, LAT_MAX = -45.0, -15.0
LON_MIN, LON_MAX = 75.0, 120.0
GRID_RES = 0.5  # degrees (~55 km)

N_LAT = int((LAT_MAX - LAT_MIN) / GRID_RES)
N_LON = int((LON_MAX - LON_MIN) / GRID_RES)


# =========================================================================
# B777-200ER (9M-MRO) Performance Constraints
# =========================================================================

# Last radar contact position and time
LAST_RADAR_LAT = 6.583    # degrees N (over Strait of Malacca)
LAST_RADAR_LON = 96.333   # degrees E
LAST_RADAR_TIME = datetime(2014, 3, 7, 18, 22, 12)

# Aircraft performance limits
MAX_SPEED_KTS = 520.0       # absolute max (Mmo + margin)
MIN_SPEED_KTS = 350.0       # below this, B777 would stall at altitude
ENDURANCE_SPEED_KTS = 420.0 # Long Range Cruise
MAX_FUEL_HOURS = 7.5        # hours of fuel remaining after last radar
MAX_FUEL_RANGE_NM = MAX_FUEL_HOURS * MAX_SPEED_KTS  # ~3900 nm absolute max
MAX_FUEL_RANGE_KM = MAX_FUEL_RANGE_NM * 1.852       # ~7222 km


def lat_lon_to_grid(lat, lon):
    """Convert lat/lon to grid indices."""
    i = int((lat - LAT_MIN) / GRID_RES)
    j = int((lon - LON_MIN) / GRID_RES)
    return max(0, min(i, N_LAT - 1)), max(0, min(j, N_LON - 1))


def grid_to_lat_lon(i, j):
    """Convert grid indices to lat/lon (cell center)."""
    lat = LAT_MIN + (i + 0.5) * GRID_RES
    lon = LON_MIN + (j + 0.5) * GRID_RES
    return lat, lon


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two points in km."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))


# =========================================================================
# Great Circle Path Utilities
# =========================================================================

def great_circle_points(lat1, lon1, lat2, lon2, n_points=100):
    """Compute n intermediate points along the great circle from (lat1,lon1)
    to (lat2,lon2). Returns arrays of (lats, lons) in degrees."""
    lat1r, lon1r = np.radians(lat1), np.radians(lon1)
    lat2r, lon2r = np.radians(lat2), np.radians(lon2)

    # Angular distance
    d = 2 * np.arcsin(np.sqrt(
        np.sin((lat2r - lat1r) / 2)**2 +
        np.cos(lat1r) * np.cos(lat2r) * np.sin((lon2r - lon1r) / 2)**2
    ))
    if d < 1e-10:
        return np.array([lat1]), np.array([lon1])

    fracs = np.linspace(0, 1, n_points)
    A = np.sin((1 - fracs) * d) / np.sin(d)
    B = np.sin(fracs * d) / np.sin(d)

    x = A * np.cos(lat1r) * np.cos(lon1r) + B * np.cos(lat2r) * np.cos(lon2r)
    y = A * np.cos(lat1r) * np.sin(lon1r) + B * np.cos(lat2r) * np.sin(lon2r)
    z = A * np.sin(lat1r) + B * np.sin(lat2r)

    lats = np.degrees(np.arctan2(z, np.sqrt(x**2 + y**2)))
    lons = np.degrees(np.arctan2(y, x))
    return lats, lons


# =========================================================================
# Inmarsat BTO/BFO Channel
# =========================================================================

# Inmarsat 3F-1 satellite position
SAT_LON = 64.5  # degrees East
SAT_LAT = 0.0   # equatorial
SAT_ALT = 35786.0  # km


def satellite_range(lat, lon):
    """Distance from a point on Earth to the Inmarsat satellite (km)."""
    R = 6371.0
    # Convert to Cartesian
    lat_r, lon_r = np.radians(lat), np.radians(lon)
    slat_r, slon_r = np.radians(SAT_LAT), np.radians(SAT_LON)

    x1 = R * np.cos(lat_r) * np.cos(lon_r)
    y1 = R * np.cos(lat_r) * np.sin(lon_r)
    z1 = R * np.sin(lat_r)

    x2 = (R + SAT_ALT) * np.cos(slat_r) * np.cos(slon_r)
    y2 = (R + SAT_ALT) * np.cos(slat_r) * np.sin(slon_r)
    z2 = (R + SAT_ALT) * np.sin(slat_r)

    return np.sqrt((x2 - x1)**2 + (y2 - y1)**2 + (z2 - z1)**2)


def bto_to_range(bto_us):
    """Convert BTO to satellite range using empirical calibration.

    The BTO-to-range conversion involves complex system delays that
    are not fully public. Instead, we calibrate empirically:
    - KLIA (2.75N, 101.71E): BTO=17120, range=37289 km (known)
    - 7th arc point (-34S, 93E): BTO=49660, range=40340 km (known from ATSB)

    Linear interpolation between these two calibration points.
    """
    # Two known calibration points
    klia_bto, klia_range = 17120.0, satellite_range(2.75, 101.71)
    arc7_bto, arc7_range = 49660.0, satellite_range(-34.0, 93.0)

    # Linear: range = slope * bto + intercept
    slope = (arc7_range - klia_range) / (arc7_bto - klia_bto)
    intercept = klia_range - slope * klia_bto

    return slope * bto_us + intercept


def load_inmarsat_arcs():
    """Load the 7 handshake arcs with BTO/BFO values."""
    arcs = []
    with open(DATA_DIR / "inmarsat_arcs.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["arc_number"].startswith("phone"):
                continue
            try:
                bto = int(row["bto_microseconds"]) if row["bto_microseconds"] else None
                bfo = int(row["bfo_hz"]) if row["bfo_hz"] else None
            except (ValueError, KeyError):
                continue
            arcs.append({
                "arc": row["arc_number"],
                "time": row["handshake_time_utc"],
                "bto": bto,
                "bfo": bfo,
            })
    return arcs


def compute_bto_arc_probability(bto_us, sigma_km=10.0):
    """Compute probability grid from a single BTO measurement.

    Returns (N_LAT, N_LON) array where each cell's value is the
    probability of the aircraft being there given this BTO.
    """
    target_range = bto_to_range(bto_us)
    prob = np.zeros((N_LAT, N_LON))

    for i in range(N_LAT):
        for j in range(N_LON):
            lat, lon = grid_to_lat_lon(i, j)
            r = satellite_range(lat, lon)
            diff = abs(r - target_range)
            prob[i, j] = np.exp(-0.5 * (diff / sigma_km)**2)

    # Normalize
    total = prob.sum()
    if total > 0:
        prob /= total

    return prob


def compute_bfo_velocity_constraint(bfo_hz, prev_lat, prev_lon, dt_hours,
                                     sigma_kt=30.0):
    """Compute probability modifier from BFO (velocity constraint).

    BFO constrains the aircraft's radial velocity toward/away from satellite.
    Higher BFO = moving away faster = heading more southward.
    """
    # BFO to approximate speed component (simplified)
    # At L-band (~1.6 GHz), 1 Hz BFO ~ 0.19 m/s radial velocity
    # BFO of 142 Hz -> ~27 m/s away from satellite
    radial_speed_ms = bfo_hz * 0.19  # m/s (positive = away from sat)

    prob = np.zeros((N_LAT, N_LON))
    for i in range(N_LAT):
        for j in range(N_LON):
            lat, lon = grid_to_lat_lon(i, j)
            # Compute implied radial velocity if aircraft flew from prev to here
            if prev_lat is not None:
                dist_km = haversine_km(prev_lat, prev_lon, lat, lon)
                speed_kts = dist_km / (dt_hours * 1.852) if dt_hours > 0 else 0

                # Check if speed is plausible for B777 (350-520 kts)
                if MIN_SPEED_KTS <= speed_kts <= MAX_SPEED_KTS:
                    # Compute radial velocity component toward satellite
                    r_prev = satellite_range(prev_lat, prev_lon)
                    r_curr = satellite_range(lat, lon)
                    radial_v = (r_curr - r_prev) / (dt_hours * 3600) * 1000  # m/s

                    diff = abs(radial_v - radial_speed_ms)
                    prob[i, j] = np.exp(-0.5 * (diff / (sigma_kt * 0.5))**2)
                else:
                    prob[i, j] = 0.0  # impossible speed
            else:
                prob[i, j] = 1.0

    total = prob.sum()
    if total > 0:
        prob /= total
    return prob


def fuel_range_constraint():
    """Zero probability beyond max fuel range from last radar position.

    The B777-200ER (9M-MRO) had ~7.5 hours of fuel remaining after 18:22 UTC.
    At maximum speed (~520 kts), the aircraft could NOT have flown more than
    ~7222 km from last radar position (6.583N, 96.333E).
    """
    prob = np.zeros((N_LAT, N_LON))
    for i in range(N_LAT):
        for j in range(N_LON):
            lat, lon = grid_to_lat_lon(i, j)
            dist = haversine_km(lat, lon, LAST_RADAR_LAT, LAST_RADAR_LON)
            if dist <= MAX_FUEL_RANGE_KM:
                # Smooth falloff near the boundary (last 10% of range)
                if dist > MAX_FUEL_RANGE_KM * 0.9:
                    frac = (MAX_FUEL_RANGE_KM - dist) / (MAX_FUEL_RANGE_KM * 0.1)
                    prob[i, j] = frac
                else:
                    prob[i, j] = 1.0
            # else: 0.0 — physically impossible
    return prob


def speed_constraint_between_arcs(prev_lat, prev_lon, prev_time, arc_time):
    """For a given arc-to-arc transition, zero positions requiring implausible speed.

    Between any two handshake positions, the great circle distance / time interval
    must yield a speed within 350-520 kts (B777 stall to Mmo limits).
    Returns (N_LAT, N_LON) mask: 1.0 = plausible, 0.0 = impossible.
    """
    dt_hours = (arc_time - prev_time).total_seconds() / 3600.0
    if dt_hours <= 0:
        return np.ones((N_LAT, N_LON))

    prob = np.zeros((N_LAT, N_LON))
    for i in range(N_LAT):
        for j in range(N_LON):
            lat, lon = grid_to_lat_lon(i, j)
            dist_km = haversine_km(prev_lat, prev_lon, lat, lon)
            speed_kts = dist_km / (dt_hours * 1.852)

            if MIN_SPEED_KTS <= speed_kts <= MAX_SPEED_KTS:
                # Gaussian weighting around endurance cruise speed
                speed_dev = abs(speed_kts - ENDURANCE_SPEED_KTS) / 50.0
                prob[i, j] = np.exp(-0.5 * speed_dev**2)
            elif speed_kts < MIN_SPEED_KTS * 0.9 or speed_kts > MAX_SPEED_KTS * 1.05:
                prob[i, j] = 0.0
            else:
                # Small margin zone
                prob[i, j] = 0.01
    return prob


def final_descent_constraint():
    """The last two BFO values (00:19:29 and 00:19:37) show rapid descent
    (>15,000 ft/min). The crash location is VERY close to the 7th arc
    (within ~20-50 km). Apply strong weighting near the 7th arc.

    Uses a tight Gaussian centered on the 7th arc with sigma=25 km.
    """
    # Load 7th arc points
    arc_points = []
    try:
        with open(DATA_DIR / "seventh_arc.csv") as f:
            reader = csv.DictReader(f)
            for row in reader:
                arc_points.append((float(row["latitude"]), float(row["longitude"])))
    except Exception:
        return np.ones((N_LAT, N_LON))

    sigma_km = 25.0  # crash must be within ~25 km of arc (tight constraint)
    prob = np.zeros((N_LAT, N_LON))

    for i in range(N_LAT):
        for j in range(N_LON):
            lat, lon = grid_to_lat_lon(i, j)
            # Find minimum distance to any 7th arc point
            min_dist = float('inf')
            for alat, alon in arc_points:
                d = haversine_km(lat, lon, alat, alon)
                if d < min_dist:
                    min_dist = d
            prob[i, j] = np.exp(-0.5 * (min_dist / sigma_km)**2)

    total = prob.sum()
    if total > 0:
        prob /= total
    return prob


def build_inmarsat_probability():
    """Build cumulative probability from all 7 arcs with physical constraints.

    Strategy: compute BTO arc probability for each handshake independently,
    then apply speed/fuel constraints as soft multiplicative modifiers.
    This avoids cascading errors from sequential best-point tracking.

    The final descent constraint (last two BFOs show >15,000 ft/min descent)
    strongly weights probability near the 7th arc.
    """
    arcs = load_inmarsat_arcs()

    # Step 1: Compute individual BTO arc probabilities
    arc_probs = []
    arc_times = []
    for arc in arcs:
        if arc["bto"] is None:
            continue
        arc_time = datetime.fromisoformat(arc["time"].replace("Z", ""))
        bto_prob = compute_bto_arc_probability(arc["bto"])
        arc_probs.append(bto_prob)
        arc_times.append(arc_time)

    if not arc_probs:
        return np.ones((N_LAT, N_LON)) / (N_LAT * N_LON)

    # Step 2: Focus on the LAST arc (7th) which is where the crash happened.
    # The final descent BFOs prove the crash is on or very near this arc.
    # Use the 7th arc BTO as the primary constraint.
    cumulative = arc_probs[-1].copy()  # 7th arc

    # Step 3: Apply BFO velocity constraints using last radar as reference
    # The BFO values across arcs constrain the flight direction (southward)
    prev_lat, prev_lon = LAST_RADAR_LAT, LAST_RADAR_LON
    prev_time = LAST_RADAR_TIME

    for idx, arc in enumerate(arcs):
        if arc["bto"] is None:
            continue
        arc_time = datetime.fromisoformat(arc["time"].replace("Z", ""))

        if arc["bfo"] is not None:
            dt_hours = (arc_time - prev_time).total_seconds() / 3600
            if dt_hours > 0:
                bfo_prob = compute_bfo_velocity_constraint(
                    arc["bfo"], prev_lat, prev_lon, dt_hours
                )
                # Apply BFO as soft constraint (power < 1 to avoid over-constraining)
                cumulative *= np.power(bfo_prob + 1e-30, 0.3)

                # Update reference point using BTO arc probability peak
                bto_prob = arc_probs[min(idx, len(arc_probs) - 1)]
                best_idx = np.unravel_index(np.argmax(bto_prob * cumulative),
                                            cumulative.shape)
                prev_lat, prev_lon = grid_to_lat_lon(*best_idx)
                prev_time = arc_time

        # Renormalize
        total = cumulative.sum()
        if total > 0:
            cumulative /= total

    # Step 4: Apply fuel range constraint — hard physical limit
    fuel_mask = fuel_range_constraint()
    cumulative *= fuel_mask

    # Step 5: Apply speed constraint from last radar to final position
    # Total elapsed time: last radar to 7th arc
    total_time = arc_times[-1] if arc_times else LAST_RADAR_TIME
    speed_mask = speed_constraint_between_arcs(
        LAST_RADAR_LAT, LAST_RADAR_LON, LAST_RADAR_TIME, total_time
    )
    cumulative *= speed_mask

    # Step 6: Apply final descent constraint — crash VERY close to 7th arc
    descent = final_descent_constraint()
    cumulative *= descent

    total = cumulative.sum()
    if total > 0:
        cumulative /= total

    return cumulative


# =========================================================================
# Debris Drift Reversal Channel — CSIRO-derived Indian Ocean gyre model
# =========================================================================

def load_debris():
    """Load debris recovery data."""
    debris = []
    with open(DATA_DIR / "debris_recovery.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                debris.append({
                    "id": row["item_id"],
                    "description": row["description"],
                    "date": row["discovery_date"],
                    "lat": float(row["latitude"]),
                    "lon": float(row["longitude"]),
                    "status": row["confirmation_status"],
                })
            except (ValueError, KeyError):
                continue
    return debris


def _indian_ocean_current(lat, lon, month):
    """Model Indian Ocean surface current using gridded current field data.

    Returns (speed_km_day, direction_degrees) based on comprehensive current
    fields built from published oceanographic data including SEC, SICC,
    Agulhas, ITF, Leeuwin, Madagascar, and monsoon components.

    The current fields are loaded from:
        data/ocean_currents/u_field.npy (eastward, km/day)
        data/ocean_currents/v_field.npy (northward, km/day)

    Falls back to the analytical model if field data is not available.
    """
    try:
        from data.ocean_currents.indian_ocean_currents import get_current_fast
        u, v = get_current_fast(lat, lon, month)

        # Convert (u, v) to (speed, direction) for backward compatibility
        speed = np.sqrt(u**2 + v**2)
        if speed < 0.01:
            return 0.0, 270.0  # negligible current

        # Direction in degrees: 0=N, 90=E, 180=S, 270=W
        # atan2(u, v) gives angle from north, clockwise
        direction = np.degrees(np.arctan2(u, v)) % 360
        return speed, direction

    except (ImportError, FileNotFoundError):
        # Fallback: simple analytical model (original implementation)
        return _indian_ocean_current_fallback(lat, lon, month)


def _indian_ocean_current_fallback(lat, lon, month):
    """Fallback analytical Indian Ocean current model (original implementation).

    Used when gridded current field data is not available.
    """
    # Base westward flow (SEC) — latitude dependent
    if -20 <= lat <= -10:
        base_speed = 22.0
    elif -25 <= lat < -10:
        base_speed = 18.0
    elif -30 <= lat < -25:
        base_speed = 12.0
    elif -35 <= lat < -30:
        base_speed = 8.0
    elif -40 <= lat < -35:
        base_speed = 5.0
    elif lat > -10:
        base_speed = 15.0
    else:
        base_speed = 3.0

    seasonal_factor = 1.0 + 0.3 * np.cos(2 * np.pi * (month - 7) / 12)
    speed = base_speed * seasonal_factor

    if lat > -15:
        direction = 280.0
    elif -25 <= lat <= -15:
        direction = 270.0
    elif -35 <= lat < -25:
        direction = 250.0
    else:
        direction = 100.0

    if lon < 50 and lat < -20:
        direction = 200.0
        speed *= 1.3

    return speed, direction


def _drift_time_consistency(origin_lat, origin_lon, dest_lat, dest_lon,
                            days_in_water):
    """Score how consistent a drift from origin to destination is with
    Indian Ocean current patterns, given the observed time in water.

    Uses daily-resolution forward drift simulation with gridded current
    fields (SEC, SICC, Agulhas, ITF, Leeuwin, monsoon components).
    Tracks minimum distance to destination over the simulation window
    to account for debris potentially arriving early and washing ashore.

    Returns 0-1 score (1 = highly consistent with observed drift patterns).
    """
    crash_date = datetime(2014, 3, 8)
    R = 6371.0

    # Try to use the gridded current field for daily stepping
    try:
        from data.ocean_currents.indian_ocean_currents import get_current_fast
        use_gridded = True
    except (ImportError, FileNotFoundError):
        use_gridded = False

    sim_lat, sim_lon = origin_lat, origin_lon
    min_dist = float('inf')

    # Simulate with 7-day steps (good balance of accuracy and speed)
    step_days = 7
    max_days = min(days_in_water + 90, 1100)

    for day in range(0, max_days, step_days):
        current_date = crash_date + timedelta(days=day)
        current_month = current_date.month

        if use_gridded:
            # Direct u,v from gridded fields (km/day)
            u_km, v_km = get_current_fast(sim_lat, sim_lon, current_month)
            dlat = (v_km * step_days / R) * (180 / np.pi)
            dlon = (u_km * step_days / R) * (180 / np.pi) / max(np.cos(np.radians(sim_lat)), 0.01)
        else:
            # Fallback: speed/direction model
            speed, direction = _indian_ocean_current(sim_lat, sim_lon, current_month)
            dir_rad = np.radians(direction)
            drift_km = speed * step_days
            dlat = (drift_km / R) * np.cos(dir_rad) * (180 / np.pi)
            dlon = (drift_km / R) * np.sin(dir_rad) * (180 / np.pi) / max(np.cos(np.radians(sim_lat)), 0.01)

        sim_lat += dlat
        sim_lon += dlon

        # Track closest approach to destination (debris may arrive and stop)
        dist = haversine_km(sim_lat, sim_lon, dest_lat, dest_lon)

        # Weight by time proximity: closest approach near actual find date scores best
        time_weight = np.exp(-0.5 * ((day - days_in_water) / (days_in_water * 0.3))**2)
        weighted_dist = dist / max(time_weight, 0.1)
        min_dist = min(min_dist, weighted_dist)

    # Also check final simulated position at the actual find date
    final_dist = haversine_km(sim_lat, sim_lon, dest_lat, dest_lon)

    # Combined score: use the better of time-weighted closest approach and final position
    sigma = 500.0  # km tolerance (drift is stochastic)
    score_closest = np.exp(-0.5 * (min_dist / sigma)**2)
    score_final = np.exp(-0.5 * (final_dist / sigma)**2)
    score = max(score_closest, score_final)

    return score


def reverse_drift_probability(debris_list):
    """Estimate crash origin probability from debris recovery locations
    using CSIRO-derived Indian Ocean current patterns.

    Key constraints from CSIRO findings:
    - Origin must be in southern Indian Ocean (south of 20S)
    - Debris from ~33-35S, 91-96E reaches Reunion in 16-18 months (matches flaperon)
    - Debris reaches East Africa in 18-24 months (matches 2016 finds)
    - ANY origin must be consistent with ALL debris reaching observed locations

    Confirmation status weighting:
    - Confirmed: weight 3.0
    - Almost certainly: weight 2.0
    - Probably: weight 1.0
    """
    crash_date = datetime(2014, 3, 8)
    prob = np.zeros((N_LAT, N_LON))

    status_weights = {
        "Confirmed MH370": 3.0,
        "Almost certainly MH370": 2.0,
        "Probably MH370": 1.0,
    }

    for i in range(N_LAT):
        for j in range(N_LON):
            lat, lon = grid_to_lat_lon(i, j)

            # Origin must be in southern Indian Ocean (CSIRO constraint)
            if lat > -15:
                prob[i, j] = 0.0
                continue
            elif lat > -20:
                lat_weight = 0.5 * ((-15 - lat) / 5.0)
            elif lat > -25:
                lat_weight = 0.5 + 0.5 * ((-20 - lat) / 5.0)
            else:
                lat_weight = 1.0

            # Origin must be in Indian Ocean (east of Africa, west of Australia)
            if lon < 80 or lon > 105:
                prob[i, j] = 0.0
                continue

            # Score this candidate origin against ALL debris finds
            total_score = 0.0
            total_weight = 0.0

            for d in debris_list:
                try:
                    found_date = datetime.strptime(d["date"], "%Y-%m-%d")
                except ValueError:
                    continue
                days = (found_date - crash_date).days
                if days <= 0:
                    continue

                weight = status_weights.get(d["status"], 0.5)

                # Score drift consistency from this origin to this debris find
                score = _drift_time_consistency(
                    lat, lon, d["lat"], d["lon"], days
                )
                total_score += weight * score
                total_weight += weight

            if total_weight > 0:
                prob[i, j] = lat_weight * total_score / total_weight

    total = prob.sum()
    if total > 0:
        prob /= total
    return prob


# =========================================================================
# WSPR Signal Anomaly Channel — Fresnel zone intersection with arcs
# =========================================================================

def load_wspr_data(month_file):
    """Load WSPR data, return list of spots."""
    spots = []
    with open(month_file) as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                spots.append({
                    "timestamp": int(row["timestamp"]),
                    "reporter": row["reporter_call"],
                    "reporter_grid": row["reporter_grid"],
                    "call": row["call_sign"],
                    "grid": row["grid"],
                    "snr": float(row["snr"]),
                    "freq": float(row["frequency"]),
                    "distance": float(row["distance"]),
                    "band": int(row["band"]) if row["band"] else 0,
                })
            except (ValueError, KeyError):
                continue
    return spots


def load_wspr_key_paths():
    """Load key WSPR paths that cross the search area."""
    paths = []
    with open(DATA_DIR / "wspr" / "wspr_key_paths.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                if row.get("crosses_search_area", "no") == "yes":
                    paths.append({
                        "tx": row["tx_callsign"],
                        "rx": row["rx_callsign"],
                        "tx_lat": float(row["tx_lat"]),
                        "tx_lon": float(row["tx_lon"]),
                        "rx_lat": float(row["rx_lat"]),
                        "rx_lon": float(row["rx_lon"]),
                    })
            except (ValueError, KeyError):
                continue
    return paths


def compute_wspr_baseline(feb_spots, key_paths):
    """Compute baseline SNR statistics for key paths from February data.

    For each TX-RX path, compute mean/std SNR during February 2014.
    Uses prefix matching (VK6RR matches VK6RR/P etc).
    Also builds baselines for ALL VK-to-overseas paths (broader coverage).
    """
    baselines = {}

    # Strategy 1: specific key paths with prefix matching
    for path in key_paths:
        path_key = f"{path['tx']}_{path['rx']}"
        snrs = []
        tx_prefix = path['tx'][:4]
        rx_prefix = path['rx'][:4]
        for spot in feb_spots:
            if (spot["call"].startswith(tx_prefix) and
                spot["reporter"].startswith(rx_prefix)):
                snrs.append(spot["snr"])
            elif (spot["call"].startswith(rx_prefix) and
                  spot["reporter"].startswith(tx_prefix)):
                snrs.append(spot["snr"])

        if len(snrs) >= 3:
            baselines[path_key] = {
                "mean": np.mean(snrs),
                "std": max(np.std(snrs), 1.0),
                "n": len(snrs),
                "path": path,
            }

    # Strategy 2: all VK (Australia) paths crossing Indian Ocean
    vk_paths = {}
    for spot in feb_spots:
        is_vk = spot["call"].startswith("VK") or spot["reporter"].startswith("VK")
        if not is_vk:
            continue

        pair = tuple(sorted([spot["call"][:6], spot["reporter"][:6]]))
        band = spot.get("band", 0)
        key = f"{pair[0]}_{pair[1]}_b{band}"

        if key not in vk_paths:
            vk_paths[key] = {"snrs": [], "spot": spot}
        vk_paths[key]["snrs"].append(spot["snr"])

    for key, data in vk_paths.items():
        if len(data["snrs"]) >= 5 and key not in baselines:
            spot = data["spot"]
            baselines[key] = {
                "mean": np.mean(data["snrs"]),
                "std": max(np.std(data["snrs"]), 1.0),
                "n": len(data["snrs"]),
                "path": {
                    "tx": spot["call"],
                    "rx": spot["reporter"],
                    "tx_lat": 0, "tx_lon": 0,
                    "rx_lat": 0, "rx_lon": 0,
                },
            }

    return baselines


def detect_wspr_anomalies(march_spots, baselines, event_start=1394222400,
                           event_end=1394243969):
    """Detect WSPR anomalies during the event window.

    event_start: 2014-03-07 18:00 UTC (epoch)
    event_end:   2014-03-08 00:20 UTC (epoch)

    An anomaly = SNR deviates from baseline by > 2 sigma.
    """
    anomalies = []

    # Build a quick index of baseline keys by callsign prefix
    prefix_to_baselines = {}
    for path_key, baseline in baselines.items():
        path = baseline["path"]
        tx_pre = path["tx"][:4]
        rx_pre = path["rx"][:4]
        for pre in [tx_pre, rx_pre]:
            if pre not in prefix_to_baselines:
                prefix_to_baselines[pre] = []
            prefix_to_baselines[pre].append((path_key, baseline))

    for spot in march_spots:
        # Check if in event window
        if spot["timestamp"] < event_start or spot["timestamp"] > event_end:
            continue

        # Find matching baselines via prefix
        call_pre = spot["call"][:4]
        rep_pre = spot["reporter"][:4]

        candidates = set()
        for pre in [call_pre, rep_pre]:
            for pk, bl in prefix_to_baselines.get(pre, []):
                candidates.add(pk)

        for path_key in candidates:
            baseline = baselines[path_key]
            path = baseline["path"]

            # Prefix match
            tx_pre = path["tx"][:4]
            rx_pre = path["rx"][:4]
            is_match = (
                (spot["call"].startswith(tx_pre) and spot["reporter"].startswith(rx_pre)) or
                (spot["call"].startswith(rx_pre) and spot["reporter"].startswith(tx_pre))
            )

            if not is_match:
                continue

            # Check for anomaly
            z_score = (spot["snr"] - baseline["mean"]) / baseline["std"]
            if abs(z_score) > 2.0:
                # Use reporter/call grid for position if path has no coords
                tx_lat = path.get("tx_lat", 0)
                tx_lon = path.get("tx_lon", 0)
                rx_lat = path.get("rx_lat", 0)
                rx_lon = path.get("rx_lon", 0)

                # Try to get coords from grid locator
                if tx_lat == 0 and spot.get("grid"):
                    coords = grid_locator_to_latlon(spot["grid"])
                    if coords:
                        tx_lat, tx_lon = coords
                if rx_lat == 0 and spot.get("reporter_grid"):
                    coords = grid_locator_to_latlon(spot["reporter_grid"])
                    if coords:
                        rx_lat, rx_lon = coords

                anomalies.append({
                    "timestamp": spot["timestamp"],
                    "path_key": path_key,
                    "snr": spot["snr"],
                    "baseline_mean": baseline["mean"],
                    "z_score": z_score,
                    "tx_lat": tx_lat,
                    "tx_lon": tx_lon,
                    "rx_lat": rx_lat,
                    "rx_lon": rx_lon,
                    "freq": spot.get("freq", 7.0),
                })

    return anomalies


def grid_locator_to_latlon(grid):
    """Convert Maidenhead grid locator to lat/lon (approximate center)."""
    if not grid or len(grid) < 4:
        return None
    try:
        lon = (ord(grid[0].upper()) - ord('A')) * 20 - 180
        lat = (ord(grid[1].upper()) - ord('A')) * 10 - 90
        lon += int(grid[2]) * 2
        lat += int(grid[3])
        if len(grid) >= 6:
            lon += (ord(grid[4].lower()) - ord('a')) * (2/24) + 1/24
            lat += (ord(grid[5].lower()) - ord('a')) * (1/24) + 1/48
        else:
            lon += 1
            lat += 0.5
        return lat, lon
    except (IndexError, ValueError):
        return None


def _load_seventh_arc_points():
    """Load 7th arc points for intersection calculations."""
    points = []
    try:
        with open(DATA_DIR / "seventh_arc.csv") as f:
            reader = csv.DictReader(f)
            for row in reader:
                points.append((float(row["latitude"]), float(row["longitude"])))
    except Exception:
        pass
    return points


def _min_distance_to_arc(lat, lon, arc_points):
    """Find minimum distance from a point to any 7th arc point (km)."""
    if not arc_points:
        return float('inf')
    return min(haversine_km(lat, lon, alat, alon) for alat, alon in arc_points)


def wspr_anomaly_probability(anomalies, sigma_km=150.0):
    """Convert WSPR anomalies to a probability grid using Fresnel zone
    intersection with the 7th arc.

    For each anomalous path:
    1. Compute great circle points along the TX-RX path
    2. Find where the path crosses the search area (20S-40S, 85E-100E)
    3. Weight by: z-score magnitude * inverse distance from 7th arc
    4. The scatter point should be near the intersection of the great circle
       with the 7th arc (or intermediate arcs)
    """
    prob = np.zeros((N_LAT, N_LON))
    arc_points = _load_seventh_arc_points()

    for anom in anomalies:
        tx_lat, tx_lon = anom["tx_lat"], anom["tx_lon"]
        rx_lat, rx_lon = anom["rx_lat"], anom["rx_lon"]

        # Skip if we don't have valid coordinates
        if tx_lat == 0 and tx_lon == 0:
            continue
        if rx_lat == 0 and rx_lon == 0:
            continue

        # Compute great circle points along the TX-RX path
        gc_lats, gc_lons = great_circle_points(tx_lat, tx_lon, rx_lat, rx_lon,
                                                n_points=200)

        # Find points that cross the search area (20S-40S, 85E-100E)
        search_points = []
        for glat, glon in zip(gc_lats, gc_lons):
            if -40 <= glat <= -20 and 85 <= glon <= 100:
                search_points.append((glat, glon))

        if not search_points:
            mid_lat = (tx_lat + rx_lat) / 2
            mid_lon = (tx_lon + rx_lon) / 2
            search_points = [(mid_lat, mid_lon)]
            local_sigma = sigma_km * 3
        else:
            local_sigma = sigma_km

        # Weight by z-score magnitude
        weight = abs(anom["z_score"])

        for sp_lat, sp_lon in search_points:
            # Weight by inverse distance from 7th arc
            arc_dist = _min_distance_to_arc(sp_lat, sp_lon, arc_points)
            arc_weight = np.exp(-0.5 * (arc_dist / 100.0)**2)

            for i in range(N_LAT):
                for j in range(N_LON):
                    lat, lon = grid_to_lat_lon(i, j)
                    dist = haversine_km(lat, lon, sp_lat, sp_lon)
                    prob[i, j] += (weight * arc_weight *
                                   np.exp(-0.5 * (dist / local_sigma)**2))

    total = prob.sum()
    if total > 0:
        prob /= total
    return prob


# =========================================================================
# Search Elimination Channel — method-dependent confidence
# =========================================================================

def load_search_areas():
    """Load areas already searched (to reduce probability there)."""
    data = json.loads((DATA_DIR / "search_area_polygons.json").read_text())
    return data.get("areas", [])


def apply_search_elimination(prob):
    """Reduce probability in already-searched areas with method-dependent
    confidence levels.

    Deep-tow sonar areas: >95% confident wreckage would be found.
    Bathymetric survey only: less certain (could miss small debris fields).

    Reduction factors by method:
    - Bluefin-21 AUV: 0.01 (99% confident it's not there)
    - Deep-tow side-scan: 0.02 (98% confident)
    - Fleet of AUVs (Ocean Infinity): 0.02 (98% confident)
    - Multibeam bathymetric: 0.50 (50% — could easily miss wreckage)
    - Proposed/not searched: no reduction
    """
    # Method to reduction factor mapping
    method_factors = {
        "Bluefin-21 AUV side-scan sonar": 0.01,
        "Deep-tow side-scan sonar, multibeam, AUV": 0.02,
        "Fleet of 8 Hugin AUVs with side-scan and multibeam": 0.02,
        "Multibeam bathymetric survey": 0.50,
        "Proposed": 1.0,  # no reduction for proposed areas
    }

    areas = load_search_areas()

    for area in areas:
        polygon = area.get("polygon", [])
        result = area.get("result", "")
        method = area.get("method", "")

        if not polygon or len(polygon) < 3:
            continue
        # Only eliminate areas that were actually searched with no find
        if "No wreckage" not in result and "Detailed seabed maps" not in result:
            continue

        # Get reduction factor based on search method
        reduction_factor = method_factors.get(method, 0.1)

        # For bathymetric-only results, use bathymetric factor
        if "Detailed seabed maps" in result and "No wreckage" not in result:
            reduction_factor = 0.50

        # Polygon coords are [lon, lat]
        lons_p = [c[0] for c in polygon]
        lats_p = [c[1] for c in polygon]
        min_lat, max_lat = min(lats_p), max(lats_p)
        min_lon, max_lon = min(lons_p), max(lons_p)

        for i in range(N_LAT):
            for j in range(N_LON):
                lat, lon = grid_to_lat_lon(i, j)
                if min_lat <= lat <= max_lat and min_lon <= lon <= max_lon:
                    prob[i, j] *= reduction_factor

    # Renormalize
    total = prob.sum()
    if total > 0:
        prob /= total
    return prob


# =========================================================================
# Bayesian Signal Fusion
# =========================================================================

def bayesian_fusion(inmarsat_prob, debris_prob, wspr_prob=None,
                    hydroacoustic_prob=None, monte_carlo_prob=None,
                    weights=None):
    """Bayesian fusion of independent probability channels.

    Each channel is a (N_LAT, N_LON) probability grid.
    Fusion is performed by weighted multiplication (power-weighting
    each channel's probability, then multiplying together).

    This is equivalent to log-linear pooling of expert opinions,
    a standard Bayesian multi-source fusion technique.
    """
    if weights is None:
        # Inmarsat is the most reliable signal by far
        weights = {"inmarsat": 0.8, "debris": 0.1, "wspr": 0.05,
                   "hydroacoustic": 0.05, "monte_carlo": 0.15}

    # Power-weight each channel (higher weight = more influence)
    fused = np.ones((N_LAT, N_LON))

    if inmarsat_prob is not None:
        fused *= np.power(inmarsat_prob + 1e-30, weights["inmarsat"])

    if debris_prob is not None:
        fused *= np.power(debris_prob + 1e-30, weights["debris"])

    if wspr_prob is not None:
        fused *= np.power(wspr_prob + 1e-30, weights["wspr"])

    if hydroacoustic_prob is not None:
        fused *= np.power(hydroacoustic_prob + 1e-30, weights["hydroacoustic"])

    if monte_carlo_prob is not None:
        fused *= np.power(monte_carlo_prob + 1e-30, weights.get("monte_carlo", 0.15))

    # Normalize
    total = fused.sum()
    if total > 0:
        fused /= total

    return fused


# =========================================================================
# Visualization
# =========================================================================

def visualize_heatmap(prob_grid, title="MH370 Crash Location Probability",
                      output_path=None, show_arcs=True, show_debris=True,
                      show_candidates=True, show_searched=True):
    """Plot the probability heatmap over the Indian Ocean."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(14, 10))

    # Plot probability heatmap
    extent = [LON_MIN, LON_MAX, LAT_MIN, LAT_MAX]
    im = ax.imshow(prob_grid, extent=extent, origin='lower', aspect='auto',
                   cmap='hot', interpolation='bilinear')
    plt.colorbar(im, ax=ax, label='Relative Probability', shrink=0.8)

    # Plot 7th arc
    if show_arcs:
        try:
            arc_lats, arc_lons = [], []
            with open(DATA_DIR / "seventh_arc.csv") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    arc_lats.append(float(row["latitude"]))
                    arc_lons.append(float(row["longitude"]))
            ax.plot(arc_lons, arc_lats, 'c-', linewidth=2, label='7th Arc', alpha=0.8)
        except Exception:
            pass

    # Plot debris locations
    if show_debris:
        try:
            debris = load_debris()
            for d in debris:
                marker = 'g^' if 'Confirmed' in d['status'] else 'g+'
                ax.plot(d['lon'], d['lat'], marker, markersize=8, alpha=0.7)
            ax.plot([], [], 'g^', label='Confirmed debris')
        except Exception:
            pass

    # Plot candidate locations
    if show_candidates:
        try:
            with open(DATA_DIR / "candidate_impact_locations.csv") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    lat = float(row["latitude"])
                    lon = float(row["longitude"])
                    searched = row.get("searched", "no")
                    color = 'white' if searched == 'yes' else 'yellow'
                    ax.plot(lon, lat, 'o', color=color, markersize=6,
                            markeredgecolor='black', markeredgewidth=0.5)
            ax.plot([], [], 'o', color='yellow', label='Candidate locations')
            ax.plot([], [], 'o', color='white', label='Searched (no find)')
        except Exception:
            pass

    # Plot searched areas
    if show_searched:
        try:
            polygons = load_search_areas()
            for name, poly in polygons.items():
                coords = poly.get("coordinates", [])
                if len(coords) >= 3:
                    lons = [c[1] for c in coords] + [coords[0][1]]
                    lats = [c[0] for c in coords] + [coords[0][0]]
                    ax.plot(lons, lats, 'w--', linewidth=1, alpha=0.5)
        except Exception:
            pass

    # Top 5 hotspots
    flat_idx = np.argsort(prob_grid.ravel())[::-1][:5]
    for rank, idx in enumerate(flat_idx):
        i, j = np.unravel_index(idx, prob_grid.shape)
        lat, lon = grid_to_lat_lon(i, j)
        ax.plot(lon, lat, 'r*', markersize=15 - rank * 2, markeredgecolor='white')
        ax.annotate(f'#{rank+1}\n{lat:.1f}S\n{lon:.1f}E',
                    (lon, lat), color='white', fontsize=7,
                    ha='left', va='bottom', fontweight='bold')

    ax.set_xlabel('Longitude (E)')
    ax.set_ylabel('Latitude (S)')
    ax.set_title(title)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {output_path}")
    plt.close(fig)

    return fig


# =========================================================================
# Channel 4: Hydroacoustic Analysis (Diego Garcia DGAR station)
# =========================================================================

# Diego Garcia hydroacoustic station location
DGAR_LAT = -7.412    # degrees (south)
DGAR_LON = 72.453    # degrees (east)
SOUND_SPEED_WATER = 1.48  # km/s (average deep-ocean SOFAR channel speed)

# MH370 expected impact time window (UTC March 8, 2014)
# Last satellite handshake: 00:19:29 UTC
# Expected impact: ~00:17-00:21 UTC
IMPACT_TIME_EARLIEST = datetime(2014, 3, 8, 0, 17, 0)
IMPACT_TIME_LATEST = datetime(2014, 3, 8, 0, 21, 0)


def analyze_hydroacoustic(mseed_path=None, output_dir=None):
    """Analyze Diego Garcia hydroacoustic data for MH370 crash signatures.

    Loads the miniSEED waveform, computes spectrogram, detects impulsive
    signals using STA/LTA triggering, and maps candidate events to a
    probability grid based on acoustic travel time constraints.

    The 2024 Nature paper (Kadri et al.) found aircraft crash signatures have:
      - Sudden onset (sharp rise time)
      - Broadband frequency content (1-100 Hz)
      - Duration 2-10 seconds
      - High SNR relative to background

    Parameters
    ----------
    mseed_path : str or Path, optional
        Path to miniSEED file. Defaults to DATA_DIR / hydroacoustic / ...
    output_dir : str or Path, optional
        Directory for spectrogram output. Defaults to output/

    Returns
    -------
    dict with keys:
        'probability_grid': (N_LAT, N_LON) array of crash probability
        'candidates': list of detected candidate events
        'spectrogram_path': path to saved spectrogram image
    """
    from obspy import read as obspy_read
    from obspy.signal.trigger import classic_sta_lta, trigger_onset

    if mseed_path is None:
        mseed_path = DATA_DIR / "hydroacoustic" / "II_DGAR_BHZ_2014-03-08.mseed"
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent.parent / "output"
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    mseed_path = Path(mseed_path)
    if not mseed_path.exists():
        print(f"        WARNING: miniSEED file not found at {mseed_path}")
        return {
            'probability_grid': np.zeros((N_LAT, N_LON)),
            'candidates': [],
            'spectrogram_path': None,
        }

    # ---- Load and preprocess ----
    st = obspy_read(str(mseed_path))
    tr = st[0]
    sampling_rate = tr.stats.sampling_rate
    start_time = tr.stats.starttime
    npts = tr.stats.npts
    data = tr.data.astype(np.float64)

    # Remove mean and linear trend
    data -= np.mean(data)
    x = np.arange(len(data), dtype=np.float64)
    coeffs = np.polyfit(x, data, 1)
    data -= np.polyval(coeffs, x)

    # Bandpass filter 1-10 Hz (crash signature frequency range for BHZ)
    tr_filtered = tr.copy()
    tr_filtered.data = data.copy()
    tr_filtered.filter('bandpass', freqmin=1.0, freqmax=9.0, corners=4,
                       zerophase=True)
    data_filtered = tr_filtered.data

    print(f"        Loaded: {tr.id}")
    print(f"        Time: {start_time} to {tr.stats.endtime}")
    print(f"        Sampling rate: {sampling_rate} Hz, {npts} samples")

    # ---- Spectrogram ----
    _save_spectrogram(data, sampling_rate, start_time, output_dir)

    # ---- STA/LTA Trigger Detection ----
    sta_len = int(2.0 * sampling_rate)
    lta_len = int(30.0 * sampling_rate)

    # Compute STA/LTA on filtered data
    cft = classic_sta_lta(data_filtered, sta_len, lta_len)

    # Trigger thresholds
    trigger_on = 4.0
    trigger_off = 1.5
    triggers = trigger_onset(cft, trigger_on, trigger_off)

    print(f"        STA/LTA triggers (on={trigger_on}, off={trigger_off}): "
          f"{len(triggers)} detected")

    # ---- Classify candidate events ----
    candidates = []
    for trig in triggers:
        on_sample, off_sample = trig[0], trig[1]
        on_time = start_time + on_sample / sampling_rate
        off_time = start_time + off_sample / sampling_rate
        duration = (off_sample - on_sample) / sampling_rate

        # Extract the signal segment
        seg = data_filtered[on_sample:off_sample]
        if len(seg) == 0:
            continue

        # Compute SNR
        bg_start = max(0, on_sample - int(60 * sampling_rate))
        bg_end = on_sample
        background = data_filtered[bg_start:bg_end]
        bg_rms = np.sqrt(np.mean(background**2)) if len(background) > 0 else 1.0
        sig_rms = np.sqrt(np.mean(seg**2))
        snr = sig_rms / bg_rms if bg_rms > 0 else 0.0
        snr_db = 20 * np.log10(snr) if snr > 0 else -np.inf

        # Peak STA/LTA ratio
        peak_ratio = np.max(cft[on_sample:off_sample]) if off_sample > on_sample else 0.0

        # Broadband check
        if len(seg) >= 8:
            freqs = np.fft.rfftfreq(len(seg), d=1.0/sampling_rate)
            spectrum = np.abs(np.fft.rfft(seg))**2
            spec_norm = spectrum / (spectrum.sum() + 1e-30)
            spectral_entropy = -np.sum(spec_norm * np.log(spec_norm + 1e-30))
            max_entropy = np.log(len(spec_norm))
            broadband_score = spectral_entropy / max_entropy if max_entropy > 0 else 0
        else:
            broadband_score = 0.0

        # Crash signature criteria
        is_crash_like = (
            2.0 <= duration <= 10.0 and
            broadband_score > 0.5 and
            snr_db > 6.0
        )

        is_impulsive = (
            0.5 <= duration <= 15.0 and
            snr_db > 3.0 and
            peak_ratio > trigger_on
        )

        candidate = {
            'on_time': str(on_time),
            'off_time': str(off_time),
            'on_sample': int(on_sample),
            'off_sample': int(off_sample),
            'duration_s': round(duration, 2),
            'snr_db': round(snr_db, 1),
            'peak_sta_lta': round(peak_ratio, 2),
            'broadband_score': round(broadband_score, 3),
            'is_crash_like': is_crash_like,
            'is_impulsive': is_impulsive,
        }
        candidates.append(candidate)

        label = "CRASH-LIKE" if is_crash_like else ("impulsive" if is_impulsive else "weak")
        print(f"          [{label}] {on_time} | dur={duration:.1f}s | "
              f"SNR={snr_db:.1f}dB | broadband={broadband_score:.2f} | "
              f"STA/LTA={peak_ratio:.1f}")

    # ---- Build probability grid from acoustic travel time ----
    prob_grid = _hydroacoustic_probability_grid(candidates, start_time)

    result = {
        'probability_grid': prob_grid,
        'candidates': candidates,
        'spectrogram_path': str(output_dir / "hydroacoustic_spectrogram.png"),
    }

    n_crash = sum(1 for c in candidates if c['is_crash_like'])
    n_impulsive = sum(1 for c in candidates if c['is_impulsive'])
    print(f"        Summary: {n_crash} crash-like, {n_impulsive} impulsive, "
          f"{len(candidates)} total triggers")

    return result


def _save_spectrogram(data, sampling_rate, start_time, output_dir):
    """Save a time-frequency spectrogram of the hydroacoustic data."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram as sp_spectrogram

    nperseg = 256
    noverlap = nperseg // 2

    freqs, times, Sxx = sp_spectrogram(
        data, fs=sampling_rate, nperseg=nperseg, noverlap=noverlap,
        window='hann'
    )

    Sxx_db = 10 * np.log10(Sxx + 1e-30)

    fig, axes = plt.subplots(3, 1, figsize=(16, 12), gridspec_kw={'height_ratios': [1, 2, 1]})

    # Panel 1: Raw waveform
    t_waveform = np.arange(len(data)) / sampling_rate
    axes[0].plot(t_waveform, data, 'b-', linewidth=0.3, alpha=0.7)
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title(f'Diego Garcia BHZ Waveform — {start_time.date} '
                      f'00:00-02:00 UTC (MH370 Impact Window)')
    axes[0].set_xlim(0, t_waveform[-1])

    # Mark impact window
    impact_start_s = 17 * 60
    impact_end_s = 21 * 60
    for ax in axes:
        ax.axvspan(impact_start_s, impact_end_s, alpha=0.15, color='red',
                   label='Expected impact window')

    travel_time_min = 3000 / SOUND_SPEED_WATER
    travel_time_max = 4500 / SOUND_SPEED_WATER
    arr_start = impact_start_s + travel_time_min
    arr_end = impact_end_s + travel_time_max
    for ax in axes[:2]:
        ax.axvspan(arr_start, arr_end, alpha=0.1, color='green',
                   label='Expected arrival window (3000-4500 km)')

    # Panel 2: Spectrogram
    im = axes[1].pcolormesh(times, freqs, Sxx_db, shading='gouraud',
                            cmap='viridis')
    axes[1].set_ylabel('Frequency (Hz)')
    axes[1].set_ylim(0, 10)
    plt.colorbar(im, ax=axes[1], label='Power (dB)', shrink=0.8)

    # Panel 3: STA/LTA characteristic function
    from obspy.signal.trigger import classic_sta_lta
    sta_len = int(2.0 * sampling_rate)
    lta_len = int(30.0 * sampling_rate)
    from scipy.signal import butter, filtfilt
    b, a = butter(4, [1.0, 9.0], btype='band', fs=sampling_rate)
    data_bp = filtfilt(b, a, data)
    cft = classic_sta_lta(data_bp, sta_len, lta_len)
    t_cft = np.arange(len(cft)) / sampling_rate
    axes[2].plot(t_cft, cft, 'k-', linewidth=0.5)
    axes[2].axhline(y=4.0, color='r', linestyle='--', alpha=0.7, label='Trigger ON (4.0)')
    axes[2].axhline(y=1.5, color='orange', linestyle='--', alpha=0.7, label='Trigger OFF (1.5)')
    axes[2].set_ylabel('STA/LTA Ratio')
    axes[2].set_xlabel('Time (seconds from 00:00 UTC)')
    axes[2].set_xlim(0, t_waveform[-1])
    axes[2].set_ylim(0, min(np.max(cft) * 1.1, 20))
    axes[2].legend(loc='upper right', fontsize=8)

    # Add UTC time labels on top axis
    ax_top = axes[0].twiny()
    tick_seconds = np.arange(0, 7201, 900)
    tick_labels = [f"{int(s//3600):02d}:{int((s%3600)//60):02d}" for s in tick_seconds]
    ax_top.set_xlim(axes[0].get_xlim())
    ax_top.set_xticks(tick_seconds)
    ax_top.set_xticklabels(tick_labels)
    ax_top.set_xlabel('UTC Time (March 8, 2014)')

    axes[0].legend(loc='upper right', fontsize=8)

    plt.tight_layout()
    spec_path = output_dir / "hydroacoustic_spectrogram.png"
    fig.savefig(spec_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"        Spectrogram saved: {spec_path}")


def _hydroacoustic_probability_grid(candidates, waveform_start_time):
    """Convert detected hydroacoustic events into a spatial probability grid."""
    prob_grid = np.zeros((N_LAT, N_LON))

    if not candidates:
        return prob_grid

    # Pre-compute distances from every grid cell to DGAR
    dist_grid = np.zeros((N_LAT, N_LON))
    for i in range(N_LAT):
        for j in range(N_LON):
            lat, lon = grid_to_lat_lon(i, j)
            dist_grid[i, j] = haversine_km(lat, lon, DGAR_LAT, DGAR_LON)

    # Expected travel time grid (seconds)
    travel_time_grid = dist_grid / SOUND_SPEED_WATER

    impact_start_s = (IMPACT_TIME_EARLIEST - datetime(2014, 3, 8, 0, 0, 0)).total_seconds()
    impact_end_s = (IMPACT_TIME_LATEST - datetime(2014, 3, 8, 0, 0, 0)).total_seconds()
    waveform_epoch = datetime(2014, 3, 8, 0, 0, 0)

    for cand in candidates:
        from obspy import UTCDateTime
        arrival = UTCDateTime(cand['on_time'])
        arrival_s = (arrival.datetime.replace(tzinfo=None) - waveform_epoch).total_seconds()

        if cand['is_crash_like']:
            weight = 1.0
        elif cand['is_impulsive']:
            weight = 0.3
        else:
            weight = 0.05

        snr_weight = min(cand['snr_db'] / 20.0, 1.0) if cand['snr_db'] > 0 else 0.0
        weight *= (0.5 + 0.5 * snr_weight)

        sigma_t = 60.0

        for impact_t in np.linspace(impact_start_s, impact_end_s, 5):
            expected_arrival = impact_t + travel_time_grid
            time_residual = np.abs(arrival_s - expected_arrival)
            consistency = np.exp(-0.5 * (time_residual / sigma_t)**2)
            prob_grid += weight * consistency

    valid = (dist_grid > 500) & (dist_grid < 6000)
    prob_grid *= valid

    total = prob_grid.sum()
    if total > 0:
        prob_grid /= total

    return prob_grid


# =========================================================================
# Monte Carlo Trajectory Simulation
# =========================================================================

BTO_ARC_TIMES = [
    datetime(2014, 3, 7, 19, 41, 0),
    datetime(2014, 3, 7, 20, 41, 0),
    datetime(2014, 3, 7, 21, 41, 0),
    datetime(2014, 3, 7, 22, 41, 0),
    datetime(2014, 3, 7, 23, 14, 0),
    datetime(2014, 3, 8, 0, 11, 0),
    datetime(2014, 3, 8, 0, 19, 29),
]


def _load_bto_arc_ranges():
    """Load BTO ranges for each arc. Returns [(time, range_km, sigma_km)]."""
    arcs = load_inmarsat_arcs()
    result = []
    for arc in arcs:
        if arc["bto"] is None:
            continue
        arc_time = datetime.fromisoformat(arc["time"].replace("Z", ""))
        target_range = bto_to_range(arc["bto"])
        result.append((arc_time, target_range, 25.0))
    return result


def _propagate_position(lat, lon, heading_deg, speed_kts, dt_hours):
    """Propagate position along heading at given speed. Returns (lat, lon)."""
    R = 6371.0
    dist_km = speed_kts * 1.852 * dt_hours
    heading_rad = np.radians(heading_deg)
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    d_over_R = dist_km / R

    new_lat_r = np.arcsin(
        np.sin(lat_r) * np.cos(d_over_R) +
        np.cos(lat_r) * np.sin(d_over_R) * np.cos(heading_rad)
    )
    new_lon_r = lon_r + np.arctan2(
        np.sin(heading_rad) * np.sin(d_over_R) * np.cos(lat_r),
        np.cos(d_over_R) - np.sin(lat_r) * np.sin(new_lat_r)
    )
    return np.degrees(new_lat_r), np.degrees(new_lon_r)


def monte_carlo_trajectories(n_trajectories=10000, seed=42):
    """Sample N possible flight paths from last radar to crash point.

    Each trajectory starts at last radar (6.583N, 96.333E, 18:22 UTC),
    flies southward with random heading (170-210 deg), random speed
    (Gaussian 420+/-30 kts, clipped 380-480), heading perturbations
    every 30 min (+/-5 deg), BTO arc range constraints, BFO southward
    constraint, and fuel exhaustion at 00:17 +/- 15 min UTC.

    Returns (endpoints, trajectories) where endpoints is (N_valid, 2)
    array and trajectories is list of (lats_array, lons_array).
    """
    rng = np.random.RandomState(seed)
    arc_constraints = _load_bto_arc_ranges()
    fuel_exhaust_center = datetime(2014, 3, 8, 0, 17, 0)
    fuel_exhaust_sigma_min = 15.0

    endpoints = []
    valid_trajectories = []
    dt_step_hours = 0.5

    for _ in range(n_trajectories):
        heading = rng.uniform(170.0, 210.0)
        speed = np.clip(rng.normal(420.0, 30.0), 380.0, 480.0)
        fuel_offset_min = rng.normal(0, fuel_exhaust_sigma_min)
        fuel_time = fuel_exhaust_center + timedelta(minutes=fuel_offset_min)
        total_flight_hours = (fuel_time - LAST_RADAR_TIME).total_seconds() / 3600.0

        lat, lon = LAST_RADAR_LAT, LAST_RADAR_LON
        elapsed = 0.0
        path_lats = [lat]
        path_lons = [lon]
        valid = True
        arc_idx = 0

        while elapsed < total_flight_hours:
            dt = min(dt_step_hours, total_flight_hours - elapsed)
            lat, lon = _propagate_position(lat, lon, heading, speed, dt)
            elapsed += dt
            path_lats.append(lat)
            path_lons.append(lon)

            heading += rng.normal(0, 2.5)
            heading = np.clip(heading, 140.0, 240.0)

            while arc_idx < len(arc_constraints):
                arc_time, target_range, sigma = arc_constraints[arc_idx]
                arc_dt_hours = (arc_time - LAST_RADAR_TIME).total_seconds() / 3600.0
                if elapsed >= arc_dt_hours - (2.0 / 60.0):
                    if elapsed >= arc_dt_hours:
                        actual_range = satellite_range(lat, lon)
                        if abs(actual_range - target_range) > sigma * 3:
                            valid = False
                            break
                        arc_idx += 1
                    else:
                        break
                else:
                    break
            if not valid:
                break

            if len(path_lats) > 2 and lat > path_lats[-3]:
                valid = False
                break

        if not valid:
            continue
        if lat > -20 or lat < -45 or lon < 80 or lon > 110:
            continue
        if haversine_km(LAST_RADAR_LAT, LAST_RADAR_LON, lat, lon) > MAX_FUEL_RANGE_KM:
            continue

        endpoints.append((lat, lon))
        valid_trajectories.append((np.array(path_lats), np.array(path_lons)))

    endpoints = np.array(endpoints) if endpoints else np.zeros((0, 2))
    return endpoints, valid_trajectories


def monte_carlo_probability(endpoints):
    """Convert trajectory endpoints to a probability grid via KDE."""
    if len(endpoints) == 0:
        return np.zeros((N_LAT, N_LON))

    prob = np.zeros((N_LAT, N_LON))
    sigma_deg = 0.5

    for lat_ep, lon_ep in endpoints:
        i_center = int((lat_ep - LAT_MIN) / GRID_RES)
        j_center = int((lon_ep - LON_MIN) / GRID_RES)
        radius = int(3 * sigma_deg / GRID_RES) + 1

        for i in range(max(0, i_center - radius), min(N_LAT, i_center + radius + 1)):
            for j in range(max(0, j_center - radius), min(N_LON, j_center + radius + 1)):
                lat, lon = grid_to_lat_lon(i, j)
                dlat = lat - lat_ep
                dlon = (lon - lon_ep) * np.cos(np.radians(lat_ep))
                prob[i, j] += np.exp(-0.5 * (dlat**2 + dlon**2) / sigma_deg**2)

    total = prob.sum()
    if total > 0:
        prob /= total
    return prob


def visualize_monte_carlo(endpoints, trajectories, output_path):
    """Visualize Monte Carlo trajectories and endpoint density."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(14, 10))

    max_plot = min(len(trajectories), 500)
    step = max(1, len(trajectories) // max_plot) if max_plot > 0 else 1
    for idx in range(0, len(trajectories), step):
        lats, lons = trajectories[idx]
        ax.plot(lons, lats, 'b-', alpha=0.03, linewidth=0.5)

    if len(endpoints) > 0:
        ep_lat_min = max(LAT_MIN, endpoints[:, 0].min() - 2)
        ep_lat_max = min(LAT_MAX, endpoints[:, 0].max() + 2)
        ep_lon_min = max(LON_MIN, endpoints[:, 1].min() - 2)
        ep_lon_max = min(LON_MAX, endpoints[:, 1].max() + 2)
        h_res = 0.2
        h_nlat = max(1, int((ep_lat_max - ep_lat_min) / h_res))
        h_nlon = max(1, int((ep_lon_max - ep_lon_min) / h_res))
        density = np.zeros((h_nlat, h_nlon))
        for lat_ep, lon_ep in endpoints:
            hi = int((lat_ep - ep_lat_min) / h_res)
            hj = int((lon_ep - ep_lon_min) / h_res)
            if 0 <= hi < h_nlat and 0 <= hj < h_nlon:
                density[hi, hj] += 1
        try:
            from scipy.ndimage import gaussian_filter
            density = gaussian_filter(density, sigma=1.5)
        except ImportError:
            pass
        extent_ep = [ep_lon_min, ep_lon_max, ep_lat_min, ep_lat_max]
        if density.max() > 0:
            im = ax.imshow(density, extent=extent_ep, origin='lower', aspect='auto',
                           cmap='YlOrRd', alpha=0.6, interpolation='bilinear')
            plt.colorbar(im, ax=ax, label='Endpoint Density', shrink=0.7)

    try:
        arc_lats, arc_lons = [], []
        with open(DATA_DIR / "seventh_arc.csv") as f:
            reader = csv.DictReader(f)
            for row in reader:
                arc_lats.append(float(row["latitude"]))
                arc_lons.append(float(row["longitude"]))
        ax.plot(arc_lons, arc_lats, 'c-', linewidth=2.5, label='7th Arc', alpha=0.9)
    except Exception:
        pass

    if len(endpoints) > 0:
        scores = np.zeros(len(endpoints))
        for i, (lat_i, lon_i) in enumerate(endpoints):
            dists = np.sqrt((endpoints[:, 0] - lat_i)**2 +
                            ((endpoints[:, 1] - lon_i) * np.cos(np.radians(lat_i)))**2)
            scores[i] = np.sum(np.exp(-0.5 * (dists / 0.5)**2))
        top5_idx = np.argsort(scores)[::-1][:5]
        for rank, tidx in enumerate(top5_idx):
            lat, lon = endpoints[tidx]
            ax.plot(lon, lat, 'r*', markersize=15 - rank * 2,
                    markeredgecolor='white', markeredgewidth=0.8)
            ax.annotate(f'#{rank+1}\n{lat:.1f}S\n{lon:.1f}E',
                        (lon, lat), color='red', fontsize=7,
                        ha='left', va='bottom', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

    ax.plot(LAST_RADAR_LON, LAST_RADAR_LAT, 'gD', markersize=10,
            markeredgecolor='white', label='Last radar')
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_xlabel('Longitude (E)')
    ax.set_ylabel('Latitude (S)')
    ax.set_title(f'MH370 — Monte Carlo Trajectories ({len(trajectories)} valid '
                 f'of 10000 simulated)')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close(fig)


# =========================================================================
# Fine Grid Resolution
# =========================================================================

FINE_GRID_RES = 0.1  # degrees (~11 km)


def run_fine_search(coarse_result):
    """Refine coarse grid with 0.1-degree resolution in peak region."""
    nonzero = coarse_result[coarse_result > 0]
    threshold = np.percentile(nonzero, 90) if len(nonzero) > 0 else 0
    hot_indices = np.argwhere(coarse_result >= threshold)

    if len(hot_indices) == 0:
        fine_lat_min, fine_lat_max = -36.0, -30.0
        fine_lon_min, fine_lon_max = 90.0, 98.0
    else:
        i_min, j_min = hot_indices.min(axis=0)
        i_max, j_max = hot_indices.max(axis=0)
        fine_lat_min = LAT_MIN + i_min * GRID_RES - 1.0
        fine_lat_max = LAT_MIN + (i_max + 1) * GRID_RES + 1.0
        fine_lon_min = LON_MIN + j_min * GRID_RES - 1.0
        fine_lon_max = LON_MIN + (j_max + 1) * GRID_RES + 1.0

    fine_lat_min = max(fine_lat_min, -36.0)
    fine_lat_max = min(fine_lat_max, -30.0)
    fine_lon_min = max(fine_lon_min, 90.0)
    fine_lon_max = min(fine_lon_max, 98.0)

    fine_nlat = int((fine_lat_max - fine_lat_min) / FINE_GRID_RES)
    fine_nlon = int((fine_lon_max - fine_lon_min) / FINE_GRID_RES)

    if fine_nlat <= 0 or fine_nlon <= 0:
        print("  Fine grid: peak outside convergence zone, using full zone")
        fine_lat_min, fine_lat_max = -36.0, -30.0
        fine_lon_min, fine_lon_max = 90.0, 98.0
        fine_nlat = int((fine_lat_max - fine_lat_min) / FINE_GRID_RES)
        fine_nlon = int((fine_lon_max - fine_lon_min) / FINE_GRID_RES)

    print(f"  Fine grid: {fine_lat_min:.1f}S to {fine_lat_max:.1f}S, "
          f"{fine_lon_min:.1f}E to {fine_lon_max:.1f}E")
    print(f"  Fine grid: {fine_nlat} x {fine_nlon} = {fine_nlat * fine_nlon} cells "
          f"at {FINE_GRID_RES}deg ({FINE_GRID_RES * 111:.0f} km)")

    def _fg(i, j):
        return (fine_lat_min + (i + 0.5) * FINE_GRID_RES,
                fine_lon_min + (j + 0.5) * FINE_GRID_RES)

    # Inmarsat (7th arc BTO)
    print("  Fine: Inmarsat arcs...")
    arcs = load_inmarsat_arcs()
    last_arc = [a for a in arcs if a["bto"] is not None][-1]
    tgt_range = bto_to_range(last_arc["bto"])
    inm = np.zeros((fine_nlat, fine_nlon))
    for i in range(fine_nlat):
        for j in range(fine_nlon):
            lat, lon = _fg(i, j)
            inm[i, j] = np.exp(-0.5 * ((satellite_range(lat, lon) - tgt_range) / 10.0)**2)
    t = inm.sum()
    if t > 0:
        inm /= t

    # Final descent (near 7th arc)
    print("  Fine: descent constraint...")
    arc_pts = _load_seventh_arc_points()
    desc = np.zeros((fine_nlat, fine_nlon))
    for i in range(fine_nlat):
        for j in range(fine_nlon):
            lat, lon = _fg(i, j)
            desc[i, j] = np.exp(-0.5 * (_min_distance_to_arc(lat, lon, arc_pts) / 25.0)**2)
    t = desc.sum()
    if t > 0:
        desc /= t

    # Fuel range
    print("  Fine: fuel constraint...")
    fuel = np.zeros((fine_nlat, fine_nlon))
    for i in range(fine_nlat):
        for j in range(fine_nlon):
            lat, lon = _fg(i, j)
            d = haversine_km(lat, lon, LAST_RADAR_LAT, LAST_RADAR_LON)
            if d <= MAX_FUEL_RANGE_KM:
                if d > MAX_FUEL_RANGE_KM * 0.9:
                    fuel[i, j] = (MAX_FUEL_RANGE_KM - d) / (MAX_FUEL_RANGE_KM * 0.1)
                else:
                    fuel[i, j] = 1.0

    # Debris drift
    print("  Fine: debris drift...")
    debris = load_debris()
    crash_date = datetime(2014, 3, 8)
    sw = {"Confirmed MH370": 3.0, "Almost certainly MH370": 2.0, "Probably MH370": 1.0}
    deb = np.zeros((fine_nlat, fine_nlon))
    for i in range(fine_nlat):
        for j in range(fine_nlon):
            lat, lon = _fg(i, j)
            if lat > -20 or lon < 80 or lon > 105:
                continue
            ts, tw = 0.0, 0.0
            for dd in debris:
                try:
                    fd = datetime.strptime(dd["date"], "%Y-%m-%d")
                except ValueError:
                    continue
                days = (fd - crash_date).days
                if days <= 0:
                    continue
                w = sw.get(dd["status"], 0.5)
                ts += w * _drift_time_consistency(lat, lon, dd["lat"], dd["lon"], days)
                tw += w
            if tw > 0:
                deb[i, j] = ts / tw
    t = deb.sum()
    if t > 0:
        deb /= t

    # Fuse
    print("  Fine: fusing...")
    fused = np.ones((fine_nlat, fine_nlon))
    fused *= np.power(inm + 1e-30, 0.8)
    fused *= np.power(deb + 1e-30, 0.1)
    fused *= desc
    fused *= fuel

    # Search elimination
    try:
        areas = load_search_areas()
        mf = {"Bluefin-21 AUV side-scan sonar": 0.01,
              "Deep-tow side-scan sonar, multibeam, AUV": 0.02,
              "Fleet of 8 Hugin AUVs with side-scan and multibeam": 0.02,
              "Multibeam bathymetric survey": 0.50, "Proposed": 1.0}
        for area in areas:
            poly = area.get("polygon", [])
            res = area.get("result", "")
            meth = area.get("method", "")
            if not poly or len(poly) < 3:
                continue
            if "No wreckage" not in res and "Detailed seabed maps" not in res:
                continue
            rf = mf.get(meth, 0.1)
            if "Detailed seabed maps" in res and "No wreckage" not in res:
                rf = 0.50
            lp = [c[0] for c in poly]
            ap = [c[1] for c in poly]
            pla, pla2 = min(ap), max(ap)
            plo, plo2 = min(lp), max(lp)
            for i in range(fine_nlat):
                for j in range(fine_nlon):
                    lat, lon = _fg(i, j)
                    if pla <= lat <= pla2 and plo <= lon <= plo2:
                        fused[i, j] *= rf
    except Exception:
        pass

    t = fused.sum()
    if t > 0:
        fused /= t

    return fused, (fine_lat_min, fine_lat_max, fine_lon_min, fine_lon_max)


def visualize_fine_grid(fine_grid, extent, output_path):
    """Visualize fine-resolution probability grid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fine_lat_min, fine_lat_max, fine_lon_min, fine_lon_max = extent
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    img_ext = [fine_lon_min, fine_lon_max, fine_lat_min, fine_lat_max]
    im = ax.imshow(fine_grid, extent=img_ext, origin='lower', aspect='auto',
                   cmap='hot', interpolation='bilinear')
    plt.colorbar(im, ax=ax, label='Relative Probability', shrink=0.8)

    try:
        al, ao = [], []
        with open(DATA_DIR / "seventh_arc.csv") as f:
            for row in csv.DictReader(f):
                la, lo = float(row["latitude"]), float(row["longitude"])
                if fine_lat_min <= la <= fine_lat_max and fine_lon_min <= lo <= fine_lon_max:
                    al.append(la)
                    ao.append(lo)
        if al:
            ax.plot(ao, al, 'c-', linewidth=2, label='7th Arc', alpha=0.8)
    except Exception:
        pass

    flat_idx = np.argsort(fine_grid.ravel())[::-1][:5]
    for rank, idx in enumerate(flat_idx):
        i, j = np.unravel_index(idx, fine_grid.shape)
        lat = fine_lat_min + (i + 0.5) * FINE_GRID_RES
        lon = fine_lon_min + (j + 0.5) * FINE_GRID_RES
        ax.plot(lon, lat, 'r*', markersize=15 - rank * 2, markeredgecolor='white')
        ax.annotate(f'#{rank+1}\n{lat:.2f}S\n{lon:.2f}E', (lon, lat),
                    color='white', fontsize=7, ha='left', va='bottom', fontweight='bold')

    ax.set_xlabel('Longitude (E)')
    ax.set_ylabel('Latitude (S)')
    ax.set_title(f'MH370 — Fine Grid ({FINE_GRID_RES}deg / {FINE_GRID_RES * 111:.0f} km)')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close(fig)


# =========================================================================
# Confidence Intervals
# =========================================================================

def compute_confidence_regions(prob_grid, grid_res=GRID_RES):
    """Compute 50/90/95% confidence region areas in km^2."""
    flat = prob_grid.ravel()
    sorted_vals = np.sort(flat)[::-1]
    cumulative = np.cumsum(sorted_vals)
    total = cumulative[-1] if len(cumulative) > 0 else 0
    if total <= 0:
        return {"50": 0.0, "90": 0.0, "95": 0.0}
    cumulative /= total

    avg_lat = -32.5
    cell_area_km2 = ((grid_res * 111.0) *
                     (grid_res * 111.0 * np.cos(np.radians(abs(avg_lat)))))

    results = {}
    for level in [0.50, 0.90, 0.95]:
        n_cells = min(np.searchsorted(cumulative, level) + 1, len(flat))
        results[f"{int(level * 100)}"] = n_cells * cell_area_km2
    return results


# =========================================================================
# Main Pipeline
# =========================================================================

def run_search(fine=False, monte_carlo=False):
    """Run the full MH370 multi-signal search pipeline."""
    print("=" * 70)
    print("MH370 MULTI-SIGNAL FUSION SEARCH ANALYSIS")
    print("=" * 70)

    # Channel 1: Inmarsat BTO/BFO with speed/fuel constraints
    print("\n  [1/5] Computing Inmarsat arc probabilities...")
    print(f"        Fuel constraint: max {MAX_FUEL_RANGE_KM:.0f} km from last radar")
    print(f"        Speed constraint: {MIN_SPEED_KTS:.0f}-{MAX_SPEED_KTS:.0f} kts between arcs")
    inmarsat_prob = build_inmarsat_probability()
    peak = np.unravel_index(np.argmax(inmarsat_prob), inmarsat_prob.shape)
    peak_lat, peak_lon = grid_to_lat_lon(*peak)
    print(f"        Inmarsat peak: {peak_lat:.1f}S, {peak_lon:.1f}E")

    # Channel 2: Debris drift reversal (CSIRO-based)
    print("\n  [2/5] Computing CSIRO-based debris drift reversal...")
    debris = load_debris()
    n_confirmed = sum(1 for d in debris if 'Confirmed' in d['status'])
    n_almost = sum(1 for d in debris if 'Almost' in d['status'])
    n_probably = sum(1 for d in debris if 'Probably' in d['status'])
    print(f"        {len(debris)} debris pieces: {n_confirmed} confirmed, "
          f"{n_almost} almost certain, {n_probably} probable")
    debris_prob = reverse_drift_probability(debris)
    peak = np.unravel_index(np.argmax(debris_prob), debris_prob.shape)
    peak_lat, peak_lon = grid_to_lat_lon(*peak)
    print(f"        Debris origin peak: {peak_lat:.1f}S, {peak_lon:.1f}E")

    # Channel 3: WSPR anomalies (Fresnel zone intersection)
    print("\n  [3/5] Analyzing WSPR signal anomalies (Fresnel zone method)...")
    wspr_prob = None
    wspr_dir = DATA_DIR / "wspr"
    feb_file = wspr_dir / "wspr_indian_ocean_201402.csv"
    mar_file = wspr_dir / "wspr_indian_ocean_201403.csv"

    if feb_file.exists() and mar_file.exists():
        key_paths = load_wspr_key_paths()
        print(f"        Loading February baseline ({feb_file.stat().st_size // 1024} KB)...")
        feb_spots = load_wspr_data(feb_file)
        print(f"        {len(feb_spots)} February spots loaded")

        baselines = compute_wspr_baseline(feb_spots, key_paths)
        print(f"        {len(baselines)} path baselines computed")

        print(f"        Loading March data...")
        mar_spots = load_wspr_data(mar_file)
        print(f"        {len(mar_spots)} March spots loaded")

        event_start = 1394222400
        event_end = 1394243969

        anomalies = detect_wspr_anomalies(mar_spots, baselines,
                                           event_start, event_end)
        print(f"        {len(anomalies)} WSPR anomalies detected in event window")

        if anomalies:
            wspr_prob = wspr_anomaly_probability(anomalies)
            peak = np.unravel_index(np.argmax(wspr_prob), wspr_prob.shape)
            peak_lat, peak_lon = grid_to_lat_lon(*peak)
            print(f"        WSPR scatter peak: {peak_lat:.1f}S, {peak_lon:.1f}E")
        else:
            print("        No WSPR anomalies found — skipping channel")
    else:
        print("        WSPR data not found — skipping channel")

    # Channel 4: Hydroacoustic analysis (Diego Garcia)
    print("\n  [4/5] Analyzing Diego Garcia hydroacoustic data...")
    hydro_result = analyze_hydroacoustic()
    hydro_prob = hydro_result['probability_grid']
    hydro_candidates = hydro_result['candidates']

    if hydro_result['spectrogram_path']:
        print(f"        Spectrogram: {hydro_result['spectrogram_path']}")

    has_hydro = hydro_prob.sum() > 0
    if has_hydro:
        peak = np.unravel_index(np.argmax(hydro_prob), hydro_prob.shape)
        peak_lat, peak_lon = grid_to_lat_lon(*peak)
        print(f"        Hydroacoustic peak: {peak_lat:.1f}S, {peak_lon:.1f}E")
    else:
        print("        No significant hydroacoustic candidates — channel weight zero")
        hydro_prob = None

    # Optional: Monte Carlo trajectory simulation
    mc_prob = None
    mc_endpoints = None
    mc_trajectories_list = None
    if monte_carlo:
        print("\n  [MC] Running Monte Carlo trajectory simulation (N=10000)...")
        mc_endpoints, mc_trajectories_list = monte_carlo_trajectories(n_trajectories=10000)
        print(f"        {len(mc_endpoints)} valid trajectories "
              f"({len(mc_endpoints)/10000*100:.1f}% acceptance rate)")
        if len(mc_endpoints) > 0:
            mc_prob = monte_carlo_probability(mc_endpoints)
            peak = np.unravel_index(np.argmax(mc_prob), mc_prob.shape)
            peak_lat, peak_lon = grid_to_lat_lon(*peak)
            print(f"        Monte Carlo peak: {peak_lat:.1f}S, {peak_lon:.1f}E")
        else:
            print("        No valid trajectories — skipping Monte Carlo channel")

    # Channel 5: Fusion
    n_channels = 4 + (1 if monte_carlo else 0)
    print(f"\n  [{n_channels}/{n_channels}] Fusing all channels (Bayesian signal fusion)...")

    # Bayesian fusion
    fused = bayesian_fusion(inmarsat_prob, debris_prob, wspr_prob,
                            hydroacoustic_prob=hydro_prob,
                            monte_carlo_prob=mc_prob)

    # Apply search elimination with method-dependent confidence
    fused = apply_search_elimination(fused)

    # Find peak
    peak = np.unravel_index(np.argmax(fused), fused.shape)
    peak_lat, peak_lon = grid_to_lat_lon(*peak)

    # Load 7th arc for distance reporting
    arc_points = _load_seventh_arc_points()

    # Top 5 locations
    print(f"\n  {'='*50}")
    print(f"  TOP 5 MOST PROBABLE CRASH LOCATIONS")
    print(f"  {'='*50}")

    flat_sorted = np.argsort(fused.ravel())[::-1]
    total_prob = fused.sum()

    for rank in range(5):
        idx = flat_sorted[rank]
        i, j = np.unravel_index(idx, fused.shape)
        lat, lon = grid_to_lat_lon(i, j)
        rel_prob = fused[i, j] / total_prob * 100 if total_prob > 0 else 0

        min_arc_dist = _min_distance_to_arc(lat, lon, arc_points)

        print(f"  #{rank+1}: {lat:.2f}S, {lon:.2f}E  "
              f"(prob: {rel_prob:.1f}%, "
              f"arc dist: {min_arc_dist:.0f} km)")

    # Visualize
    output_dir = Path(__file__).resolve().parent.parent / "output"
    output_dir.mkdir(exist_ok=True)

    visualize_heatmap(inmarsat_prob, "MH370 — Inmarsat BTO/BFO + Speed/Fuel Constraints",
                      output_dir / "inmarsat_only.png")
    visualize_heatmap(debris_prob, "MH370 — CSIRO Debris Drift Reversal",
                      output_dir / "debris_only.png")
    if wspr_prob is not None:
        visualize_heatmap(wspr_prob, "MH370 — WSPR Fresnel Zone Anomalies",
                          output_dir / "wspr_only.png")
    if hydro_prob is not None:
        visualize_heatmap(hydro_prob, "MH370 — Hydroacoustic Travel Time Consistency",
                          output_dir / "hydroacoustic_only.png")
    visualize_heatmap(fused, "MH370 — Multi-Signal Bayesian Fusion",
                      output_dir / "final_prediction.png")

    # Monte Carlo visualization
    if mc_endpoints is not None and len(mc_endpoints) > 0:
        visualize_monte_carlo(mc_endpoints, mc_trajectories_list,
                              output_dir / "monte_carlo_trajectories.png")
        visualize_heatmap(mc_prob, "MH370 — Monte Carlo Endpoint Probability",
                          output_dir / "monte_carlo_heatmap.png")

    # Confidence intervals
    print(f"\n  {'='*50}")
    print(f"  CONFIDENCE REGIONS")
    print(f"  {'='*50}")
    ci = compute_confidence_regions(fused)
    print(f"  50% confidence region: {ci['50']:,.0f} km^2")
    print(f"  90% confidence region: {ci['90']:,.0f} km^2")
    print(f"  95% confidence region: {ci['95']:,.0f} km^2")

    # Fine grid refinement
    if fine:
        print(f"\n  {'='*50}")
        print(f"  FINE GRID REFINEMENT (0.1 deg)")
        print(f"  {'='*50}")
        fine_grid, fine_extent = run_fine_search(fused)
        visualize_fine_grid(fine_grid, fine_extent,
                            output_dir / "fine_grid_prediction.png")

        # Fine grid top 5
        fine_lat_min, fine_lat_max, fine_lon_min, fine_lon_max = fine_extent
        flat_sorted = np.argsort(fine_grid.ravel())[::-1]
        print(f"\n  FINE GRID TOP 5:")
        for rank in range(5):
            idx = flat_sorted[rank]
            i, j = np.unravel_index(idx, fine_grid.shape)
            lat = fine_lat_min + (i + 0.5) * FINE_GRID_RES
            lon = fine_lon_min + (j + 0.5) * FINE_GRID_RES
            rel = fine_grid[i, j] / fine_grid.sum() * 100 if fine_grid.sum() > 0 else 0
            arc_dist = _min_distance_to_arc(lat, lon, arc_points)
            print(f"  #{rank+1}: {lat:.2f}S, {lon:.2f}E  "
                  f"(prob: {rel:.1f}%, arc dist: {arc_dist:.0f} km)")

        # Fine grid confidence regions
        fine_ci = compute_confidence_regions(fine_grid, grid_res=FINE_GRID_RES)
        print(f"\n  Fine grid confidence regions:")
        print(f"  50%: {fine_ci['50']:,.0f} km^2")
        print(f"  90%: {fine_ci['90']:,.0f} km^2")
        print(f"  95%: {fine_ci['95']:,.0f} km^2")

    print(f"\n  Visualizations saved to {output_dir}/")
    return fused


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="MH370 Multi-Signal Fusion Search Analysis")
    parser.add_argument("--fine", action="store_true",
                        help="Run fine grid (0.1 deg) refinement on convergence zone")
    parser.add_argument("--monte-carlo", action="store_true",
                        help="Run Monte Carlo trajectory simulation")
    args = parser.parse_args()

    final = run_search(
        fine=args.fine,
        monte_carlo=getattr(args, 'monte_carlo', False),
    )
