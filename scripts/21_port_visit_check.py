"""21: port-visit rise in 2025 (supervisor comment 40). Monthly visits, distinct vessels, visits per vessel,
median visit duration, vessel types and anchorages, from the study's raw port-visit events (GFW pipeline v4,
retrieved 28 Sep 2026); and 2026 months pulled under pipeline v4 (8 Oct 2026) and v5 (3 Dec 2026).
Run from the project root: python scripts\\21_port_visit_check.py ."""
import sys
from pathlib import Path
import pandas as pd
D = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
def load(p):
    d = pd.read_csv(p, usecols=["start", "end", "vessel", "port_visit"], low_memory=False)
    d["m"] = pd.to_datetime(d.start, utc=True, errors="coerce").dt.tz_localize(None).dt.to_period("M")
    v = d.vessel.astype(str)
    d["vid"] = v.str.extract(r"'id':\s*'([^']+)'")[0]; d["vtype"] = v.str.extract(r"'type':\s*'([^']+)'")[0]
    d["anch"] = d.port_visit.astype(str).str.extract(r"'start_anchorage':\s*\{[^}]*'name':\s*'([^']+)'")[0]
    d["hrs"] = (pd.to_datetime(d.end, utc=True, errors="coerce") - pd.to_datetime(d.start, utc=True, errors="coerce")).dt.total_seconds() / 3600
    return d
s = load(D / "data/raw/events_port_visits.csv"); s = s[s.m.dt.year.isin([2024, 2025])]
g = s.groupby("m").agg(visits=("vid", "size"), vessels=("vid", "nunique"), median_hours=("hrs", "median"))
g["visits_per_vessel"] = (g.visits / g.vessels).round(2); g["median_hours"] = g.median_hours.round(1)
print("STUDY DATA (pipeline v4, retrieved 28 Sep 2026)\n" + g.to_string())
for lab, a, b in (("Jan-Apr 2025", "2025-01", "2025-04"), ("Sep-Dec 2025", "2025-09", "2025-12")):
    x = s[s.m.between(a, b)]
    print(f"\n{lab}: visits {len(x)}, vessels {x.vid.nunique()}, types {x.vtype.value_counts().head(5).to_dict()}, anchorages {x.anch.value_counts().head(3).to_dict()}")
L = D / "live"
pa, pb = L / "2026-01-01_2026-10-08/data/raw/period_events_port_visits.csv", L / "2026-01-01_2026-11-30/data/raw/period_events_port_visits.csv"
if pa.exists() and pb.exists():
    a, b = load(pa), load(pb)
    c = pd.concat([a.groupby("m").size().rename("v4 (pulled 8 Oct 2026)"), b.groupby("m").size().rename("v5 (pulled 3 Dec 2026)")], axis=1)
    print("\n2026 PORT VISITS BY START MONTH, TWO PIPELINE VERSIONS\n" + c.loc[c.index >= pd.Period("2026-01", "M")].to_string())
