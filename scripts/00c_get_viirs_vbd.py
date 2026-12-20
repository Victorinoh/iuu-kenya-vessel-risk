"""
00c_get_viirs_vbd.py
Downloads nightly VIIRS Boat Detection (VBD) files from the Earth Observation Group
(EOG, Colorado School of Mines) for Kenya, 2021-2025.

Why EOG and not GFW: GFW shows VIIRS on its map only - it is not in the GFW API or the
data download portal. EOG is the original VBD producer; the reprocessed 'final' files
are free with an EOG account.

BEFORE RUNNING
  1. Register (free) at https://eogdata.mines.edu/products/register/
  2. In cmd:   set EOG_USER=your_email
               set EOG_PASS=your_password
     (or add EOG_USER=... and EOG_PASS=... lines to the .env file in the project root)

Run from project root:
    python scripts\\00c_get_viirs_vbd.py --list          (show what is available, download nothing)
    python scripts\\00c_get_viirs_vbd.py                 (download 2021-2025)
Re-running skips files already downloaded.

Files go to data/raw/viirs/. If the automatic download fails, download the nightly
CSV files for region 'ken' by hand from https://eogdata.mines.edu/products/vbd/
and put them in data/raw/viirs/ - 01c_viirs_detections.py reads either.
"""
import os
import re
import sys
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

import requests

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data" / "raw" / "viirs"
OUT.mkdir(parents=True, exist_ok=True)

YEARS = range(2021, 2026)
REGIONS = ["ken"]                     # Kenya EEZ product; add "global-saa" only if 'ken' is missing
ROOTS = ["https://eogdata.mines.edu/wwwdata/viirs_products/vbd/v23-pub/",
         "https://eogdata.mines.edu/wwwdata/viirs_products/vbd-pub/v23/"]
FINAL_DIRS = ("final", "fnl")
TOKEN_URL = os.environ.get("EOG_TOKEN_URL",
                           "https://eogauth.mines.edu/auth/realms/master/protocol/openid-connect/token")
CLIENT_ID = os.environ.get("EOG_CLIENT_ID", "eogdata_oidc")
CLIENT_SECRET = os.environ["EOG_CLIENT_SECRET"]   # set in .env (see EOG documentation)
LIST_ONLY = "--list" in sys.argv
DATE_RE = re.compile(r"_d(\d{8})")


def env(key):
    if os.environ.get(key):
        return os.environ[key].strip()
    p = BASE / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.match(rf"\s*{key}\s*=\s*['\"]?([^'\"\r\n]+)", line)
            if m:
                return m.group(1).strip()
    return None


def get_token():
    user, pw = env("EOG_USER"), env("EOG_PASS")
    if not (user and pw):
        print("No EOG_USER / EOG_PASS set - trying without login (works only if files are public).")
        return None
    r = requests.post(TOKEN_URL, data={"client_id": CLIENT_ID, "client_secret": CLIENT_SECRET,
                                       "username": user, "password": pw, "grant_type": "password"},
                      timeout=60)
    if r.status_code != 200:
        raise SystemExit(f"EOG login failed ({r.status_code}): {r.text[:300]}\n"
                         "Check EOG_USER / EOG_PASS, and that the account is activated (confirmation e-mail).")
    print("EOG login OK.")
    return r.json()["access_token"]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v and not v.startswith(("?", "#", "mailto:")):
                    self.links.append(v)


session = requests.Session()
TOKEN = get_token()
if TOKEN:
    session.headers["Authorization"] = f"Bearer {TOKEN}"


def listing(url):
    r = session.get(url, timeout=90)
    if r.status_code != 200:
        return None
    p = Links()
    p.feed(r.text)
    return [urljoin(url, h) for h in p.links if urljoin(url, h).startswith(url)]


def want(name):
    m = DATE_RE.search(name)
    return bool(m) and int(m.group(1)[:4]) in YEARS and name.lower().endswith((".csv", ".csv.gz"))


def crawl(url, depth=0):
    """Collect CSV files under url (handles flat or year/month sub-folders)."""
    items = listing(url) or []
    files = [u for u in items if want(u.rsplit("/", 1)[-1])]
    if depth < 3:
        for u in items:
            if u.endswith("/") and u != url:
                name = u.rstrip("/").rsplit("/", 1)[-1]
                if name.isdigit() and len(name) == 4 and int(name) not in YEARS:
                    continue
                files += crawl(u, depth + 1)
    return files


# ---- find the Kenya 'final' folder -----------------------------------------
found = []
for root in ROOTS:
    top = listing(root)
    if top is None:
        print(f"  {root} -> not accessible")
        continue
    print(f"  {root} -> {len(top)} entries")
    for region in REGIONS:
        reg = next((u for u in top if u.rstrip("/").rsplit("/", 1)[-1].lower() == region), None)
        if not reg:
            print(f"     region '{region}' not found here")
            continue
        sub = listing(reg) or []
        fin = next((u for u in sub if u.rstrip("/").rsplit("/", 1)[-1].lower() in FINAL_DIRS), None)
        print(f"     region '{region}': sub-folders {[u.rstrip('/').rsplit('/', 1)[-1] for u in sub][:10]}")
        if fin:
            found = crawl(fin)
            print(f"     using {fin} -> {len(found):,} nightly files for {YEARS.start}-{YEARS.stop - 1}")
            break
    if found:
        break

if not found:
    raise SystemExit("\nNo files found automatically. Download the 'ken' nightly CSVs by hand from "
                     "https://eogdata.mines.edu/products/vbd/ (Navigator or repository, 'final' state) "
                     "into data\\raw\\viirs\\ and run 01c_viirs_detections.py. Paste this log if stuck.")

by_year = {}
for u in found:
    y = DATE_RE.search(u).group(1)[:4]
    by_year[y] = by_year.get(y, 0) + 1
print("Files per year:", dict(sorted(by_year.items())))
sats = sorted({re.search(r"VBD_([a-z0-9]+)_", u.rsplit('/', 1)[-1]).group(1)
               for u in found if re.search(r"VBD_([a-z0-9]+)_", u.rsplit('/', 1)[-1])})
print("Satellites:", sats)
if LIST_ONLY:
    print("--list: nothing downloaded.")
    raise SystemExit

# ---- download ----------------------------------------------------------------
done = skipped = failed = 0
t0 = time.time()
for i, u in enumerate(sorted(found), 1):
    dest = OUT / u.rsplit("/", 1)[-1]
    if dest.exists() and dest.stat().st_size > 0:
        skipped += 1
        continue
    for attempt in range(3):
        try:
            r = session.get(u, timeout=180)
            if r.status_code == 401 and TOKEN:          # token expired (they last ~5 min)
                session.headers["Authorization"] = f"Bearer {get_token()}"
                continue
            r.raise_for_status()
            dest.write_bytes(r.content)
            done += 1
            break
        except Exception as e:
            if attempt == 2:
                failed += 1
                print(f"   FAILED {dest.name}: {e}")
            time.sleep(3)
    if i % 200 == 0:
        print(f"   {i:,}/{len(found):,} ({time.time() - t0:.0f}s)")
print(f"\nDownloaded {done:,} | already had {skipped:,} | failed {failed:,} -> {OUT}")
print("Next: python scripts\\01c_viirs_detections.py > outputs\\01c_log.txt")
