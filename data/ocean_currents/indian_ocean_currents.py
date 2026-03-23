"""
Indian Ocean Surface Current Fields for MH370 Debris Drift Analysis
====================================================================
Monthly-averaged surface current vectors (u_east, v_north in km/day)
on a 1-degree grid covering 10S-45S, 30E-120E.

Based on published oceanographic data:
  - South Equatorial Current (SEC): westward 10-20 km/day, strongest 8S-15S
  - South Indian Counter Current (SICC): eastward 5-10 km/day, 22S-28S
  - Agulhas Current: strong southwestward along SE Africa coast
  - Agulhas Return Current: eastward at 38-42S
  - Indonesian Throughflow (ITF): southwestward near 10S, 105-115E
  - Leeuwin Current: southward along western Australia coast (110-115E)
  - Seasonal monsoon modulation: ±30% amplitude variation
  - South Indian Ocean subtropical gyre: counterclockwise circulation

Grid specification:
  - Latitudes: -45 to -10 (36 values, 1-degree spacing, cell centers at -44.5 to -10.5)
  - Longitudes: 30 to 120 (91 values, 1-degree spacing, cell centers at 30.5 to 119.5)
  - Months: 1-12 (January-December)
  - Shape: (12, 36, 91) for u_field.npy and v_field.npy
  - Units: km/day (positive u = eastward, positive v = northward)

References:
  - Schott, Fischer & Stramma (2009): Indian Ocean circulation
  - CSIRO (2015-2017): MH370 debris drift analysis reports
  - Maximenko et al. (2015): debris drift from MH370
  - NOAA OSCAR climatology (Bonjean & Lagerloef, 2002)

Usage:
    from indian_ocean_currents import load_current_fields, get_current

    u, v, lats, lons = load_current_fields()
    u_val, v_val = get_current(-30.0, 85.0, 6)  # June at 30S, 85E
"""

import numpy as np
from pathlib import Path

# Grid definition
LAT_MIN, LAT_MAX = -45, -10  # degrees (negative = south)
LON_MIN, LON_MAX = 30, 120   # degrees east
N_LAT = LAT_MAX - LAT_MIN    # 35 cells (but we use 36 edges -> 36 centers at -44.5 .. -10.5)
N_LON = LON_MAX - LON_MIN    # 90 cells (91 centers at 30.5 .. 119.5)

# Cell centers
LATS = np.arange(LAT_MIN + 0.5, LAT_MAX + 0.5, 1.0)  # -44.5 to -10.5 => 35 values
LONS = np.arange(LON_MIN + 0.5, LON_MAX + 0.5, 1.0)   # 30.5 to 119.5 => 90 values

N_MONTHS = 12
DATA_DIR = Path(__file__).parent


def _sec_current(lat, lon, month):
    """South Equatorial Current: broad westward flow 8S-20S.

    Strongest in austral winter (Jun-Aug) due to SE trade wind intensification.
    Speed from OSCAR climatology: 10-25 km/day depending on latitude.
    """
    # Latitude envelope: peak at 12S, drops off north and south
    if lat > -8 or lat < -22:
        return 0.0, 0.0

    # Bell curve centered at -12S, width ~5 degrees
    lat_factor = np.exp(-0.5 * ((lat + 12) / 4.0) ** 2)

    # Longitude: SEC spans full basin but weakens east of 100E
    if lon > 100:
        lon_factor = max(0, 1.0 - (lon - 100) / 20.0)
    else:
        lon_factor = 1.0

    # Seasonal: stronger in Jun-Aug (SW monsoon drives SE trades)
    seasonal = 1.0 + 0.30 * np.cos(2 * np.pi * (month - 7) / 12)

    base_speed = 18.0  # km/day westward
    u = -base_speed * lat_factor * lon_factor * seasonal
    # Slight equatorward component (Ekman)
    v = 1.5 * lat_factor * lon_factor * seasonal
    return u, v


def _sicc_current(lat, lon, month):
    """South Indian Counter Current: eastward 22S-28S.

    A relatively weak eastward current between the SEC and the subtropical
    gyre's southern limb. Approximately 5-10 km/day eastward.
    """
    if lat > -22 or lat < -28:
        return 0.0, 0.0

    lat_factor = np.exp(-0.5 * ((lat + 25) / 2.0) ** 2)

    # SICC is strongest in the central basin (60-100E)
    if lon < 50 or lon > 110:
        lon_factor = 0.3
    else:
        lon_factor = 1.0

    # Weaker seasonal signal than SEC
    seasonal = 1.0 + 0.15 * np.cos(2 * np.pi * (month - 1) / 12)

    u = 7.0 * lat_factor * lon_factor * seasonal
    v = -0.5 * lat_factor * lon_factor  # slight poleward
    return u, v


def _subtropical_gyre(lat, lon, month):
    """South Indian Ocean subtropical gyre: counterclockwise circulation.

    The gyre drives:
    - Westward flow at 15-25S (SEC, handled separately)
    - Southward flow along east Africa (Agulhas, handled separately)
    - Eastward flow at 35-42S (broad West Wind Drift / Agulhas Return)
    - Northward flow along Australia (Leeuwin is anomalous, handled separately)

    This function handles the broad eastward return flow at 30-45S.
    """
    if lat > -28 or lat < -45:
        return 0.0, 0.0

    # Eastward return flow: strongest at 38-42S
    lat_factor = np.exp(-0.5 * ((lat + 40) / 4.0) ** 2)

    # Full longitude extent
    lon_factor = 1.0

    # Seasonal: West Wind Drift stronger in austral winter
    seasonal = 1.0 + 0.20 * np.cos(2 * np.pi * (month - 7) / 12)

    base_speed = 12.0  # km/day eastward
    u = base_speed * lat_factor * lon_factor * seasonal

    # Slight northward component at the western end (closing the gyre)
    if lon < 60:
        v = 3.0 * lat_factor * max(0, (60 - lon) / 30.0)
    else:
        v = -1.0 * lat_factor  # slight southward in the east
    return u, v


def _agulhas_current(lat, lon, month):
    """Agulhas Current: strong southwestward along SE Africa.

    One of the strongest western boundary currents. Speeds up to 80 km/day
    along the narrow shelf. We model the broader influence region.
    After retroflection at ~38S, returns eastward as Agulhas Return Current.
    """
    u, v = 0.0, 0.0

    # Agulhas proper: along east coast of Africa and Madagascar
    # Active from ~27S to ~40S, longitude 25-40E
    if 30 <= lon <= 45 and -42 <= lat <= -25:
        # Distance from coast (approx coast at lon=35 for simplicity)
        coast_dist = abs(lon - 35)
        if coast_dist < 8:
            intensity = np.exp(-0.5 * (coast_dist / 3.0) ** 2)
            # Southwestward
            speed = 40.0 * intensity  # km/day (reduced from actual ~80 for grid avg)
            seasonal = 1.0 + 0.15 * np.cos(2 * np.pi * (month - 2) / 12)
            u = -speed * 0.5 * seasonal   # westward component
            v = -speed * 0.866 * seasonal  # southward component (dominant)

    # Agulhas Return Current: eastward at ~38-42S after retroflection
    if -43 <= lat <= -36 and 20 <= lon <= 70:
        lat_factor = np.exp(-0.5 * ((lat + 39) / 2.0) ** 2)
        seasonal = 1.0 + 0.10 * np.cos(2 * np.pi * (month - 7) / 12)
        u += 20.0 * lat_factor * seasonal   # eastward
        v += 2.0 * lat_factor               # slight northward

    return u, v


def _indonesian_throughflow(lat, lon, month):
    """Indonesian Throughflow (ITF): southwestward flow near Indonesia.

    Warm Pacific water enters the Indian Ocean through the Indonesian
    archipelago, primarily between 8S-15S, 105-120E. The ITF feeds into
    the SEC. Stronger during austral winter (boreal summer monsoon).
    """
    if lat > -8 or lat < -18 or lon < 100 or lon > 120:
        return 0.0, 0.0

    # Concentrated near the exit straits (Lombok, Ombai, Timor)
    lat_factor = np.exp(-0.5 * ((lat + 12) / 3.0) ** 2)
    lon_factor = np.exp(-0.5 * ((lon - 112) / 5.0) ** 2)

    # Seasonal: stronger Jun-Oct (SE monsoon pulls water through)
    seasonal = 1.0 + 0.35 * np.cos(2 * np.pi * (month - 8) / 12)

    speed = 15.0 * lat_factor * lon_factor * seasonal
    # Southwestward direction
    u = -speed * 0.707  # westward component
    v = -speed * 0.707  # southward component
    return u, v


def _leeuwin_current(lat, lon, month):
    """Leeuwin Current: southward along western Australia coast.

    Anomalous poleward eastern boundary current (unlike most eastern
    boundary currents which flow equatorward). Driven by along-shore
    pressure gradient from the ITF. Strongest in austral autumn-winter
    (Apr-Aug). Approximately 5-15 km/day southward.
    """
    if lon < 108 or lon > 118 or lat > -15 or lat < -35:
        return 0.0, 0.0

    # Narrow coastal current: within ~3 degrees of coast (~112-115E)
    coast_lon = 114.0  # approximate west Australian coast
    coast_dist = abs(lon - coast_lon)
    if coast_dist > 5:
        return 0.0, 0.0

    intensity = np.exp(-0.5 * (coast_dist / 2.0) ** 2)

    # Latitude envelope: strongest 22-32S
    lat_factor = np.exp(-0.5 * ((lat + 27) / 5.0) ** 2)

    # Seasonal: strongest Apr-Jul
    seasonal = 1.0 + 0.30 * np.cos(2 * np.pi * (month - 5.5) / 12)

    speed = 10.0 * intensity * lat_factor * seasonal
    u = -1.0 * intensity * lat_factor  # slight westward (offshore Ekman)
    v = -speed  # southward
    return u, v


def _madagascar_current(lat, lon, month):
    """East Madagascar Current (EMC): southward along east coast.

    Part of the SEC that hits Madagascar and deflects southward.
    Feeds into the Agulhas system. About 15-30 km/day southward.
    """
    if lon < 47 or lon > 55 or lat > -12 or lat < -27:
        return 0.0, 0.0

    coast_dist = abs(lon - 50)
    if coast_dist > 4:
        return 0.0, 0.0

    intensity = np.exp(-0.5 * (coast_dist / 2.0) ** 2)
    lat_factor = np.exp(-0.5 * ((lat + 20) / 5.0) ** 2)
    seasonal = 1.0 + 0.20 * np.cos(2 * np.pi * (month - 7) / 12)

    speed = 20.0 * intensity * lat_factor * seasonal
    u = -2.0 * intensity * lat_factor  # slight westward
    v = -speed  # southward
    return u, v


def _monsoon_drift(lat, lon, month):
    """Monsoon-driven surface drift north of 15S.

    NE monsoon (Dec-Mar): westward surface drift
    SW monsoon (Jun-Sep): eastward Wyrtki Jet near equator,
    but at 10-15S the SEC just intensifies.
    """
    if lat < -15 or lat > -8:
        return 0.0, 0.0

    # Simple monsoon reversal signal
    # SW monsoon (Jun-Sep): adds to SEC (westward)
    # NE monsoon (Dec-Mar): weakens SEC slightly, adds northward component
    if 6 <= month <= 9:  # SW monsoon
        u = -3.0  # additional westward
        v = 1.0   # slightly equatorward
    elif month <= 3 or month >= 11:  # NE monsoon
        u = 2.0   # slightly eastward (weakening SEC)
        v = -1.0  # slightly poleward
    else:  # transition
        u = 0.0
        v = 0.0

    return u, v


def _compute_current_at_point(lat, lon, month):
    """Sum all current components at a single point.

    Returns (u_km_day, v_km_day): eastward and northward velocity in km/day.
    """
    components = [
        _sec_current(lat, lon, month),
        _sicc_current(lat, lon, month),
        _subtropical_gyre(lat, lon, month),
        _agulhas_current(lat, lon, month),
        _indonesian_throughflow(lat, lon, month),
        _leeuwin_current(lat, lon, month),
        _madagascar_current(lat, lon, month),
        _monsoon_drift(lat, lon, month),
    ]
    u_total = sum(c[0] for c in components)
    v_total = sum(c[1] for c in components)

    # Add small random-like spatial texture using smooth sin/cos perturbation
    # to break up unrealistic uniformity (mimics mesoscale eddies)
    texture_u = 1.5 * np.sin(lat * 2.3 + lon * 1.7 + month * 0.5)
    texture_v = 1.5 * np.cos(lat * 1.9 - lon * 2.1 + month * 0.7)
    u_total += texture_u
    v_total += texture_v

    return u_total, v_total


def generate_fields():
    """Generate the 12x35x90 current field arrays and save as .npy files."""
    lats = LATS
    lons = LONS
    n_lat = len(lats)
    n_lon = len(lons)

    u_field = np.zeros((N_MONTHS, n_lat, n_lon), dtype=np.float32)
    v_field = np.zeros((N_MONTHS, n_lat, n_lon), dtype=np.float32)

    for m in range(N_MONTHS):
        month = m + 1  # 1-12
        for i, lat in enumerate(lats):
            for j, lon in enumerate(lons):
                u, v = _compute_current_at_point(lat, lon, month)
                u_field[m, i, j] = u
                v_field[m, i, j] = v

    # Save
    np.save(DATA_DIR / "u_field.npy", u_field)
    np.save(DATA_DIR / "v_field.npy", v_field)
    np.save(DATA_DIR / "lats.npy", lats)
    np.save(DATA_DIR / "lons.npy", lons)

    print(f"Generated current fields:")
    print(f"  u_field.npy: {u_field.shape} (months x lats x lons)")
    print(f"  v_field.npy: {v_field.shape}")
    print(f"  lats.npy: {lats.shape} ({lats[0]} to {lats[-1]})")
    print(f"  lons.npy: {lons.shape} ({lons[0]} to {lons[-1]})")
    print(f"  U range: {u_field.min():.1f} to {u_field.max():.1f} km/day")
    print(f"  V range: {v_field.min():.1f} to {v_field.max():.1f} km/day")

    return u_field, v_field


def load_current_fields():
    """Load pre-generated current field arrays.

    Returns:
        u_field: (12, N_LAT, N_LON) eastward velocity in km/day
        v_field: (12, N_LAT, N_LON) northward velocity in km/day
        lats: (N_LAT,) latitude cell centers
        lons: (N_LON,) longitude cell centers
    """
    u_path = DATA_DIR / "u_field.npy"
    v_path = DATA_DIR / "v_field.npy"

    if not u_path.exists() or not v_path.exists():
        print("Current field files not found. Generating...")
        generate_fields()

    u_field = np.load(u_path)
    v_field = np.load(v_path)
    lats = np.load(DATA_DIR / "lats.npy")
    lons = np.load(DATA_DIR / "lons.npy")
    return u_field, v_field, lats, lons


def get_current(lat, lon, month):
    """Get interpolated ocean current at a specific location and month.

    Args:
        lat: latitude in degrees (negative = south)
        lon: longitude in degrees east
        month: 1-12

    Returns:
        (u_km_day, v_km_day): eastward and northward velocity in km/day
    """
    u_field, v_field, lats, lons = load_current_fields()

    # Clamp to grid bounds
    if lat < lats[0] or lat > lats[-1] or lon < lons[0] or lon > lons[-1]:
        # Outside grid: return zero
        return 0.0, 0.0

    month_idx = (month - 1) % 12

    # Bilinear interpolation
    # Find surrounding grid cells
    lat_idx_f = (lat - lats[0]) / (lats[1] - lats[0])
    lon_idx_f = (lon - lons[0]) / (lons[1] - lons[0])

    i0 = int(np.floor(lat_idx_f))
    j0 = int(np.floor(lon_idx_f))
    i1 = min(i0 + 1, len(lats) - 1)
    j1 = min(j0 + 1, len(lons) - 1)
    i0 = max(0, i0)
    j0 = max(0, j0)

    # Fractional parts
    di = lat_idx_f - i0
    dj = lon_idx_f - j0
    di = np.clip(di, 0, 1)
    dj = np.clip(dj, 0, 1)

    # Bilinear interpolation for u and v
    u = (u_field[month_idx, i0, j0] * (1 - di) * (1 - dj) +
         u_field[month_idx, i1, j0] * di * (1 - dj) +
         u_field[month_idx, i0, j1] * (1 - di) * dj +
         u_field[month_idx, i1, j1] * di * dj)

    v = (v_field[month_idx, i0, j0] * (1 - di) * (1 - dj) +
         v_field[month_idx, i1, j0] * di * (1 - dj) +
         v_field[month_idx, i0, j1] * (1 - di) * dj +
         v_field[month_idx, i1, j1] * di * dj)

    return float(u), float(v)


# Cached version that avoids reloading .npy files every call
_cached_fields = None

def get_current_fast(lat, lon, month):
    """Same as get_current() but caches the field arrays in memory.

    Use this when calling in a tight loop (e.g., drift simulation).
    """
    global _cached_fields
    if _cached_fields is None:
        _cached_fields = load_current_fields()

    u_field, v_field, lats, lons = _cached_fields

    if lat < lats[0] or lat > lats[-1] or lon < lons[0] or lon > lons[-1]:
        return 0.0, 0.0

    month_idx = (month - 1) % 12

    lat_idx_f = (lat - lats[0]) / (lats[1] - lats[0])
    lon_idx_f = (lon - lons[0]) / (lons[1] - lons[0])

    i0 = int(np.floor(lat_idx_f))
    j0 = int(np.floor(lon_idx_f))
    i1 = min(i0 + 1, len(lats) - 1)
    j1 = min(j0 + 1, len(lons) - 1)
    i0 = max(0, i0)
    j0 = max(0, j0)

    di = np.clip(lat_idx_f - i0, 0, 1)
    dj = np.clip(lon_idx_f - j0, 0, 1)

    u = (u_field[month_idx, i0, j0] * (1 - di) * (1 - dj) +
         u_field[month_idx, i1, j0] * di * (1 - dj) +
         u_field[month_idx, i0, j1] * (1 - di) * dj +
         u_field[month_idx, i1, j1] * di * dj)

    v = (v_field[month_idx, i0, j0] * (1 - di) * (1 - dj) +
         v_field[month_idx, i1, j0] * di * (1 - dj) +
         v_field[month_idx, i0, j1] * (1 - di) * dj +
         v_field[month_idx, i1, j1] * di * dj)

    return float(u), float(v)


def simulate_drift(start_lat, start_lon, start_month, start_year, n_days,
                   dt_days=1.0, windage_fraction=0.02, wind_u=0.0, wind_v=0.0,
                   diffusion_km=5.0):
    """Forward-simulate debris drift from a starting point.

    Args:
        start_lat, start_lon: initial position
        start_month, start_year: starting date (month 1-12, year)
        n_days: total days to simulate
        dt_days: time step in days (default 1.0)
        windage_fraction: fraction of wind speed added to drift (typical 0.01-0.03)
        wind_u, wind_v: average wind speed in km/day (default 0 = currents only)
        diffusion_km: random diffusion per day in km (stochastic turbulence)

    Returns:
        trajectory: list of (lat, lon, day) tuples
    """
    R_EARTH = 6371.0
    lat, lon = start_lat, start_lon
    trajectory = [(lat, lon, 0)]

    rng = np.random.RandomState(42)  # reproducible

    for step in range(int(n_days / dt_days)):
        day = step * dt_days
        # Current month (accounting for passing months)
        from datetime import datetime, timedelta
        current_date = datetime(start_year, start_month, 1) + timedelta(days=day)
        month = current_date.month

        # Get ocean current
        u_curr, v_curr = get_current_fast(lat, lon, month)

        # Add windage
        u_total = u_curr + windage_fraction * wind_u
        v_total = v_curr + windage_fraction * wind_v

        # Add stochastic diffusion
        u_total += rng.normal(0, diffusion_km) * np.sqrt(dt_days)
        v_total += rng.normal(0, diffusion_km) * np.sqrt(dt_days)

        # Advance position (simple Euler on sphere)
        dlat = (v_total * dt_days / R_EARTH) * (180.0 / np.pi)
        dlon = (u_total * dt_days / R_EARTH) * (180.0 / np.pi) / max(np.cos(np.radians(lat)), 0.01)

        lat += dlat
        lon += dlon

        # Clamp to reasonable bounds
        lat = np.clip(lat, -60, 10)
        lon = np.clip(lon, 10, 130)

        trajectory.append((lat, lon, day + dt_days))

    return trajectory


if __name__ == "__main__":
    print("Indian Ocean Current Field Generator")
    print("=" * 50)
    generate_fields()

    # Verification: check known current patterns
    print("\nVerification of known currents:")
    print("-" * 50)

    # SEC at 12S, 80E in July (should be ~18 km/day westward)
    u, v = get_current(-12, 80, 7)
    print(f"SEC at 12S, 80E (Jul): u={u:.1f}, v={v:.1f} km/day (expect u~-20)")

    # Agulhas at 32S, 35E (should be strong southward)
    u, v = get_current(-32, 35, 1)
    print(f"Agulhas at 32S, 35E (Jan): u={u:.1f}, v={v:.1f} km/day (expect v~-30)")

    # Agulhas Return at 40S, 50E (should be eastward)
    u, v = get_current(-40, 50, 7)
    print(f"Agulhas Return at 40S, 50E (Jul): u={u:.1f}, v={v:.1f} km/day (expect u~+15)")

    # ITF at 12S, 112E in August (should be southwestward)
    u, v = get_current(-12, 112, 8)
    print(f"ITF at 12S, 112E (Aug): u={u:.1f}, v={v:.1f} km/day (expect SW)")

    # Leeuwin at 28S, 114E (should be southward)
    u, v = get_current(-28, 114, 5)
    print(f"Leeuwin at 28S, 114E (May): u={u:.1f}, v={v:.1f} km/day (expect v~-10)")

    # SICC at 25S, 80E (should be eastward)
    u, v = get_current(-25, 80, 1)
    print(f"SICC at 25S, 80E (Jan): u={u:.1f}, v={v:.1f} km/day (expect u~+5)")

    # Test drift simulation from likely crash zone
    print("\nDrift simulation: 35S, 93E (March 2014, 500 days)")
    traj = simulate_drift(-35, 93, 3, 2014, 500, dt_days=1.0, diffusion_km=3.0)
    final = traj[-1]
    print(f"  Final position: {final[0]:.1f}S, {final[1]:.1f}E after {final[2]:.0f} days")
    # Should drift generally westward toward Africa/Reunion
    print(f"  (Reunion is at ~21S, 55.6E)")
