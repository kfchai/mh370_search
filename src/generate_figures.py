"""Generate all figures for MH370 analysis report."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import csv, json, shutil
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / 'data'
OUT = Path(__file__).resolve().parent.parent / 'report'
EXISTING = Path(__file__).resolve().parent.parent / 'output'


def load_arc():
    lats, lons = [], []
    with open(DATA / 'seventh_arc.csv') as f:
        for row in csv.DictReader(f):
            lats.append(float(row['latitude']))
            lons.append(float(row['longitude']))
    return lats, lons


def simple_coastline():
    """Approximate coastlines as polygons."""
    coasts = {
        'malaysia': [(100,1),(100,7),(104,7),(104.5,1.5),(103,1),(100,1)],
        'sumatra': [(95,-6),(98,-2),(104,0),(106,-6),(95,-6)],
        'india': [(68,8),(77,8),(80,13),(73,22),(68,8)],
        'australia': [(113,-12),(130,-12),(153,-27),(150,-38),(138,-35),(115,-34),(113,-22),(113,-12)],
        'africa': [(30,-35),(33,-28),(40,-15),(50,-12),(42,-2),(30,-35)],
        'madagascar': [(43.2,-12),(50.5,-15.5),(50,-25.5),(43.3,-25.5),(43.2,-12)],
        'sri_lanka': [(80,6),(82,7),(82,9),(80,10),(80,6)],
    }
    return coasts


def draw_coastlines(ax, coasts):
    for name, pts in coasts.items():
        xs = [c[0] for c in pts]
        ys = [c[1] for c in pts]
        ax.fill(xs, ys, color='#d4e6d4', edgecolor='#888888', linewidth=0.5)


# ============================================================
# Fig 1: Flight path with Inmarsat arcs
# ============================================================
def fig1_flight_path():
    fig, ax = plt.subplots(figsize=(12, 8))
    coasts = simple_coastline()
    draw_coastlines(ax, coasts)

    # Flight path segments
    adsb_x, adsb_y = [], []
    mil_x, mil_y = [], []
    with open(DATA / 'flight_path_radar.csv') as f:
        for row in csv.DictReader(f):
            try:
                lon = float(row['longitude'])
                lat = float(row['latitude'])
                if lon == 0 and lat == 0:
                    continue
                seg = row['segment']
                if seg == 'ADS-B':
                    adsb_x.append(lon); adsb_y.append(lat)
                elif seg.startswith('MILITARY') or seg.startswith('WAYPOINT'):
                    mil_x.append(lon); mil_y.append(lat)
            except (ValueError, KeyError):
                pass

    ax.plot(adsb_x, adsb_y, 'b-o', markersize=3, linewidth=2, label='ADS-B track')
    ax.plot(mil_x, mil_y, 'r-s', markersize=3, linewidth=2, label='Military radar')

    # Key points
    ax.plot(101.71, 2.75, 'g*', markersize=15, label='KLIA')
    ax.annotate('KLIA', (102, 2.75), fontsize=9)
    ax.plot(103.58, 6.93, 'b^', markersize=10)
    ax.annotate('IGARI\n(transponder off)', (104, 6.93), fontsize=7)
    ax.plot(96.33, 6.58, 'rs', markersize=10)
    ax.annotate('Last radar\ncontact', (93, 7), fontsize=7)
    ax.plot(64.5, 0, 'k*', markersize=20, label='Inmarsat 3F-1')
    ax.annotate('Inmarsat\n3F-1', (64.5, -2), fontsize=7, ha='center')

    # 7th arc
    arc_lats, arc_lons = load_arc()
    ax.plot(arc_lons, arc_lats, 'c-', linewidth=3, label='7th Arc')

    # Prediction
    ax.plot(91.45, -35.35, 'r*', markersize=20, markeredgecolor='white', zorder=10)
    ax.annotate('Predicted crash\n35.35S, 91.45E', (91.45, -37), fontsize=9,
                color='red', fontweight='bold', ha='center')

    # Searched areas
    polygons = json.loads((DATA / 'search_area_polygons.json').read_text())
    for area in polygons.get('areas', []):
        poly = area.get('polygon', [])
        if len(poly) >= 3 and 'No wreckage' in area.get('result', ''):
            xs = [c[0] for c in poly] + [poly[0][0]]
            ys = [c[1] for c in poly] + [poly[0][1]]
            ax.fill(xs, ys, alpha=0.15, color='gray')
            ax.plot(xs, ys, 'k--', linewidth=0.5, alpha=0.5)

    ax.set_xlim(55, 125)
    ax.set_ylim(-42, 12)
    ax.set_xlabel('Longitude (E)', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title('MH370 Flight Path and Search Overview', fontsize=14)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUT / 'fig1_flight_path.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('Fig 1: flight path')


# ============================================================
# Fig 2: Debris recovery map
# ============================================================
def fig2_debris():
    fig, ax = plt.subplots(figsize=(12, 8))
    draw_coastlines(ax, simple_coastline())

    confirmed, almost, probably = [], [], []
    with open(DATA / 'debris_recovery.csv') as f:
        for row in csv.DictReader(f):
            try:
                lat = float(row['latitude'])
                lon = float(row['longitude'])
                status = row['confirmation_status']
                if 'Confirmed' in status:
                    confirmed.append((lon, lat))
                elif 'Almost' in status:
                    almost.append((lon, lat))
                else:
                    probably.append((lon, lat))
            except (ValueError, KeyError):
                pass

    for pts, marker, color, label in [
        (confirmed, '^', 'red', 'Confirmed MH370'),
        (almost, 'o', 'orange', 'Almost certainly MH370'),
        (probably, 's', 'gold', 'Probably MH370'),
    ]:
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker,
                    color=color, markersize=10, markeredgecolor='black', label=label, zorder=5)

    # Crash site and drift arrows
    ax.plot(91.45, -35.35, 'r*', markersize=25, markeredgecolor='white', zorder=10)
    ax.annotate('Predicted\ncrash site', (91.45, -37), fontsize=9,
                color='red', fontweight='bold', ha='center')

    all_debris = confirmed + almost + probably
    for lon, lat in all_debris:
        ax.annotate('', xy=(lon, lat), xytext=(91.45, -35.35),
                    arrowprops=dict(arrowstyle='->', color='blue', alpha=0.2, lw=1))

    ax.set_xlim(15, 125)
    ax.set_ylim(-42, 5)
    ax.set_xlabel('Longitude (E)', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title('MH370 Debris Recovery Locations and Estimated Drift Paths', fontsize=14)
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUT / 'fig2_debris_map.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('Fig 2: debris map')


# ============================================================
# Fig 3: Channel comparison grid
# ============================================================
def fig3_channels():
    from PIL import Image
    channels = [
        ('inmarsat_only.png', 'a) Inmarsat BTO/BFO'),
        ('debris_only.png', 'b) Debris Drift Reversal'),
        ('wspr_only.png', 'c) WSPR Signal Anomalies'),
        ('hydroacoustic_only.png', 'd) Hydroacoustic Analysis'),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    for idx, (fname, title) in enumerate(channels):
        ax = axes[idx // 2][idx % 2]
        try:
            img = Image.open(EXISTING / fname)
            ax.imshow(img)
            ax.set_title(title, fontsize=13, fontweight='bold')
        except Exception as e:
            ax.text(0.5, 0.5, f'{title}\n(not available)', ha='center',
                    va='center', transform=ax.transAxes, fontsize=12)
        ax.axis('off')
    plt.suptitle('Individual Signal Channel Probability Maps', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    fig.savefig(OUT / 'fig3_channels.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('Fig 3: channel grid')


# ============================================================
# Fig 4: Fused + fine grid
# ============================================================
def fig4_fused():
    from PIL import Image
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    for idx, (fname, title) in enumerate([
        ('final_prediction.png', 'a) Fused Probability (0.5 deg grid)'),
        ('fine_grid_prediction.png', 'b) Fine Grid (0.1 deg, convergence zone)'),
    ]):
        try:
            img = Image.open(EXISTING / fname)
            axes[idx].imshow(img)
            axes[idx].set_title(title, fontsize=13, fontweight='bold')
        except:
            axes[idx].text(0.5, 0.5, 'Not available', ha='center',
                          va='center', transform=axes[idx].transAxes)
        axes[idx].axis('off')
    plt.suptitle('Multi-Signal Fusion Results', fontsize=16, fontweight='bold')
    plt.tight_layout()
    fig.savefig(OUT / 'fig4_fused_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('Fig 4: fused results')


# ============================================================
# Fig 5: Timeline
# ============================================================
def fig5_timeline():
    fig, ax = plt.subplots(figsize=(14, 3.5))
    events = [
        (16.68, 'Takeoff\nKLIA', 'green', 0.85),
        (17.35, 'Transponder\noff', 'red', 0.7),
        (17.37, 'Turnback', 'red', 0.55),
        (18.37, 'Last\nradar', 'red', 0.85),
        (18.42, 'Arc 1\n(log-on)', 'blue', 0.7),
        (19.68, 'Arc 2', 'blue', 0.55),
        (20.68, 'Arc 3', 'blue', 0.7),
        (21.68, 'Arc 4', 'blue', 0.55),
        (22.68, 'Arc 5', 'blue', 0.7),
        (24.18, 'Arc 6', 'blue', 0.55),
        (24.32, 'Arc 7\n(final)', 'darkred', 0.85),
    ]
    for x, label, color, y in events:
        ax.axvline(x, color=color, alpha=0.4, linewidth=2)
        ax.annotate(label, (x, y), fontsize=7, ha='center', fontweight='bold', color=color)

    ax.set_xlim(16, 25)
    ax.set_ylim(0, 1)
    ax.set_xticks(range(16, 26))
    ax.set_xticklabels(['16:00', '17:00', '18:00', '19:00', '20:00',
                        '21:00', '22:00', '23:00', '00:00', '01:00'])
    ax.set_xlabel('UTC Time (March 7-8, 2014)', fontsize=12)
    ax.set_title('MH370 Event Timeline', fontsize=14)
    ax.set_yticks([])
    ax.axvspan(17.35, 18.37, alpha=0.08, color='red', label='Radar tracking')
    ax.axvspan(18.42, 24.32, alpha=0.08, color='blue', label='Inmarsat handshakes only')
    ax.legend(loc='lower right', fontsize=8)
    plt.tight_layout()
    fig.savefig(OUT / 'fig5_timeline.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('Fig 5: timeline')


# ============================================================
# Fig 6: Comparison with published analyses
# ============================================================
def fig6_comparison():
    arc_lats, arc_lons = load_arc()

    analyses = [
        ('This analysis (2026)', -35.35, 91.45, 'red', '*', 20),
        ('CSIRO/Griffin (2017)', -35.6, 92.8, 'dodgerblue', 'o', 12),
        ('DSTG Bayesian (2016)', -35.8, 92.5, 'dodgerblue', 'o', 12),
        ('Boeing (2016)', -34.3, 93.5, 'gray', 'D', 10),
        ('ATSB final (2017)', -35.0, 93.0, 'dodgerblue', 'o', 12),
        ('IG Hot Spot (2020)', -34.23, 93.78, 'gray', 'D', 10),
        ('Godfrey WSPR (2021)', -33.177, 95.3, 'darkorange', 's', 11),
        ('Kadri hydro (2024)', -33.2, 95.3, 'darkorange', 's', 11),
        ('OI 2025-26 focus', -34.0, 93.5, 'gray', 'D', 10),
    ]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(arc_lons, arc_lats, 'c-', linewidth=3, label='7th Arc', zorder=1)

    # OI 2025-26 search box
    ax.fill([91.5, 95.5, 95.5, 91.5, 91.5], [-33, -33, -36, -36, -33],
            alpha=0.1, color='gray')
    ax.plot([91.5, 95.5, 95.5, 91.5, 91.5], [-33, -33, -36, -36, -33],
            'k--', linewidth=1, label='OI 2025-26 search area')

    for name, lat, lon, color, marker, size in analyses:
        edge = 'white' if 'This' in name else 'black'
        ax.plot(lon, lat, marker, color=color, markersize=size,
                markeredgecolor=edge, markeredgewidth=1.5, zorder=5)
        ha = 'left'
        xoff = 8
        if 'CSIRO' in name or 'DSTG' in name:
            ha = 'right'
            xoff = -8
        ax.annotate(name, (lon, lat), fontsize=7, ha=ha,
                    xytext=(xoff, 5), textcoords='offset points')

    ax.set_xlim(89, 98)
    ax.set_ylim(-37.5, -32)
    ax.set_xlabel('Longitude (E)', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title('Comparison of Published Crash Location Estimates', fontsize=14)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUT / 'fig6_comparison.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('Fig 6: comparison')


# ============================================================
# Fig 7: Hydroacoustic spectrogram (copy)
# ============================================================
def fig7_hydro():
    src = EXISTING / 'hydroacoustic_spectrogram.png'
    if src.exists():
        shutil.copy(src, OUT / 'fig7_hydroacoustic.png')
        print('Fig 7: hydroacoustic (copied)')
    else:
        print('Fig 7: SKIPPED (no spectrogram)')


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    fig1_flight_path()
    fig2_debris()
    fig3_channels()
    fig4_fused()
    fig5_timeline()
    fig6_comparison()
    fig7_hydro()
    print('\nAll figures generated!')
