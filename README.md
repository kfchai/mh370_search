# MH370 Multi-Signal Fusion Search Analysis

**An independent, open-source analysis combining six data sources to estimate the crash location of Malaysia Airlines Flight MH370.**

## Key Finding

**35.35S, 91.45E** -- approximately 36 km from the 7th Inmarsat arc, in a region that has never been searched.

| Confidence | Area |
|-----------|------|
| 50% | 3,221 km2 (~12 days AUV survey) |
| 90% | 12,470 km2 |
| 95% | 16,938 km2 |

This location aligns with CSIRO drift modeling (35.6S), DSTG Bayesian analysis (35.8S), and falls within the ATSB-recommended search extension zone. It accounts for the negative results of Ocean Infinity's 2025-2026 campaign (7,571 km2 searched without findings).

## Signal Channels

Six independent data sources are fused using Bayesian probability combination:

| Channel | Weight | Data Source |
|---------|--------|-------------|
| **Inmarsat BTO/BFO** | 0.80 | 7 satellite handshakes (timing + Doppler) |
| **Monte Carlo trajectories** | 0.15 | 10,000 simulated flight paths with physics constraints |
| **Debris drift reversal** | 0.10 | 20 debris pieces + Indian Ocean current model |
| **WSPR radio anomalies** | 0.10 | HF propagation disturbances from wsprnet.org |
| **Hydroacoustic** | 0.05 | Diego Garcia seismic station (IRIS) |
| **Search elimination** | N/A | 240,000+ km2 of negative search results |

### Physical Constraints Applied
- **Fuel range**: 7.5 hours remaining at last radar = max 7,223 km range
- **Speed**: 350-520 kts between consecutive arcs
- **Final descent**: BFO values indicate >15,000 ft/min descent, crash within ~25 km of 7th arc

## How to Run

```bash
# Install dependencies
pip install numpy matplotlib scipy Pillow obspy

# Run the full analysis
cd src
python search.py

# Run with fine grid (0.1 degree resolution)
python search.py --fine

# Run with Monte Carlo trajectory simulation
python search.py --monte-carlo

# Run everything
python search.py --fine --monte-carlo

# Generate report figures
python generate_figures.py
```

Output heatmaps are saved to `output/`.

## Data Sources

All data in this repository is from public sources:

| Source | Description | Files |
|--------|-------------|-------|
| [Inmarsat/ATSB](https://www.atsb.gov.au/) | BTO/BFO handshake logs, 7th arc coordinates | `data/inmarsat_*.csv`, `data/seventh_arc.csv` |
| [ATSB Reports](https://www.atsb.gov.au/) | Search areas, flight path, aircraft parameters | `data/search_areas.csv`, `data/flight_path_radar.csv` |
| Malaysian Government | Safety investigation report data | `data/timeline.csv`, `data/waypoints.csv` |
| [WSPRnet](https://wsprnet.org/) | Amateur radio propagation reports | `data/wspr/` (download separately) |
| [IRIS](https://www.iris.edu/) | Diego Garcia seismic waveform | `data/hydroacoustic/` |
| Published literature | Ocean current model, debris locations | `data/ocean_currents/`, `data/debris_recovery.csv` |

### WSPR Data
WSPR CSV files are too large for git (~1.2 GB). To download:
```bash
# February 2014 baseline
curl -o data/wspr/wsprspots-2014-02.csv.gz http://wsprnet.org/archive/wsprspots-2014-02.csv.gz
# March 2014 event month
curl -o data/wspr/wsprspots-2014-03.csv.gz http://wsprnet.org/archive/wsprspots-2014-03.csv.gz
```

## Methodology

### Inmarsat BTO/BFO Analysis
Each satellite handshake provides a distance arc (BTO) and velocity constraint (BFO). The aircraft must lie on the intersection of all 7 arcs, consistent with a southward flight path at 350-520 kts, with fuel exhaustion at ~00:17 UTC.

### Debris Drift Reversal
A comprehensive Indian Ocean surface current model (8 current components with seasonal variation) simulates forward drift from candidate crash sites. Origins are scored by how well simulated debris trajectories match the 20 actual recovery locations and their timing.

### WSPR Signal Anomalies
546 statistically significant signal anomalies (z-score > 2.0) were detected during the event window from 4,056 monitored HF radio paths. Paths crossing the search area whose great-circle route intersects the 7th arc region are weighted highest.

### Hydroacoustic Analysis
STA/LTA triggering on 1-9 Hz bandpass-filtered Diego Garcia seismic data detected 5 crash-like events. The strongest (01:09:01 UTC, SNR=10.9 dB) has an implied source distance consistent with the southern 7th arc.

### Monte Carlo Trajectories
10,000 randomized flight paths from last radar position, constrained by BTO arcs, BFO velocity, speed limits, and fuel, produce a probability density of crash endpoints.

### Signal Fusion
All channels are combined via weighted Bayesian multiplication on a geographic grid, then areas previously searched with sonar are eliminated (98% confidence for deep-tow/AUV areas).

## Comparison with Published Analyses

| Source | Method | Location | Distance from ours |
|--------|--------|----------|-------------------|
| **This analysis** | **Multi-signal fusion** | **35.35S, 91.45E** | -- |
| CSIRO/Griffin (2017) | Reverse drift | 35.6S, 92.8E | 130 km |
| DSTG Bayesian (2016) | Statistical BTO/BFO | 35.8S, 92.5E | 110 km |
| ATSB extension (2017) | BTO/BFO + drift | 33-36.5S, 91-96E | Inside |
| Boeing (2016) | End-of-flight sim | 34.3S, 93.5E | 220 km |
| Godfrey WSPR (2021) | WSPR anomalies | 33.2S, 95.3E | 420 km |
| Kadri (2024) | Hydroacoustic | 33.2S, 95.3E | 420 km |

## Report

A detailed technical report is available in [`report/mh370_analysis.pdf`](report/mh370_analysis.pdf) (13 pages, 7 figures).

## Repository Structure

```
mh370_search/
  src/
    search.py             # Main analysis (all 6 channels + fusion)
    generate_figures.py   # Publication-quality figure generation
  data/
    flight_path_radar.csv # ADS-B + military radar track
    inmarsat_arcs.csv     # 7 handshake BTO/BFO values
    seventh_arc.csv       # 7th arc coordinates
    debris_recovery.csv   # 20 debris pieces with locations
    search_areas.csv      # All search campaigns
    search_area_polygons.json  # Search boundaries
    ocean_currents/       # Indian Ocean current field model
    hydroacoustic/        # Diego Garcia seismic waveform
    wspr/                 # WSPR data (download separately)
  report/
    mh370_analysis.pdf    # Full technical report
    mh370_analysis.tex    # LaTeX source
    figures/              # Report figures
  output/                 # Generated heatmaps (after running)
  REPORT.md               # Summary report
```

## License

MIT License -- see [LICENSE](LICENSE).

## Dedication

This analysis is dedicated to the families of the 239 passengers and crew of Malaysia Airlines Flight MH370. After twelve years, they deserve closure. The data supports a focused, achievable search in a specific, previously uncovered area.

---

*Analysis conducted March 2026 by Chai Kit Fung, Cortexum AI Pte Ltd.*
