"""Easy-run scraper for Three Body Orbits Atlas invariant values.

Input:
  None. Orbit links are generated automatically from the Three Body Orbits Atlas catalogue.

Output (written beside this script):
  atlas_invariants_equal_mass_results.csv

Only equal-mass solutions (m1 = m2 = m3) are retained. Downloads are parallelized.

Uses the Atlas catalogue, orbit pages, and binary files. No manually maintained
Atlas-links.txt file is required.
"""
from pathlib import Path
from urllib.parse import urlparse
import csv
import re
from html.parser import HTMLParser
import json
import math
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# ----------------------- USER SETTINGS -----------------------
OUTPUT_CSV = "atlas_invariants_equal_mass_results.csv"
OUTPUT_COLUMNS = [
    "Atlas_ID",
    "Family",
    "Period_invariant_T_star",
    "Angular_momentum_invariant_L_star",
    "Free_group_word",
    "Discovery_year_source_cited",
    "Discovery_reference",
    "Atlas_or_source_URL",
]
DATA_BASE = "https://data.threebodyorbits.com"
USE_REFINED_IC = True   # True = refined ICs; False = published ICs
DEFAULT_WORKERS = 5
EQUAL_MASS_REL_TOL = 1e-12
EQUAL_MASS_ABS_TOL = 1e-12
# ------------------------------------------------------------

HERE = Path(__file__).resolve().parent


def fetch_bytes(url, timeout=40):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; AtlasInvariantResearch/1.0)"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def fetch_json(url):
    return json.loads(fetch_bytes(url).decode("utf-8"))


def parse_binary_header(data):
    if len(data) < 276 or data[:4] not in (b"TBO2", b"TBO3"):
        raise ValueError("Orbit binary has invalid magic/header")
    version = struct.unpack_from("<I", data, 4)[0]
    period = struct.unpack_from("<d", data, 8)[0]
    masses = struct.unpack_from("<3d", data, 16)
    ic_published = struct.unpack_from("<12d", data, 72)
    ic_refined = struct.unpack_from("<12d", data, 168)
    return version, period, masses, ic_published, ic_refined


def binary_ic_to_body_rows(raw_ic):
    # Binary IC order is grouped by coordinate:
    # x1,y1,x2,y2,x3,y3,vx1,vy1,vx2,vy2,vx3,vy3
    # Convert to body-row order: x1,y1,vx1,vy1, x2,y2,vx2,vy2, x3,y3,vx3,vy3
    return [
        raw_ic[0], raw_ic[1], raw_ic[6], raw_ic[7],
        raw_ic[2], raw_ic[3], raw_ic[8], raw_ic[9],
        raw_ic[4], raw_ic[5], raw_ic[10], raw_ic[11],
    ]


def compute_invariants(ic, masses, period, G=1.0):
    # Input here is converted to body-row order: x,y,vx,vy for each body.
    bodies = [ic[4*i:4*i+4] for i in range(3)]
    kinetic = 0.0
    angular_momentum = 0.0
    for m, (x, y, vx, vy) in zip(masses, bodies):
        kinetic += 0.5 * m * (vx*vx + vy*vy)
        angular_momentum += m * (x*vy - y*vx)
    potential = 0.0
    for i in range(3):
        xi, yi = bodies[i][0], bodies[i][1]
        for j in range(i+1, 3):
            xj, yj = bodies[j][0], bodies[j][1]
            r = math.hypot(xi-xj, yi-yj)
            if r == 0:
                raise ValueError("Collision singularity: two bodies have identical positions")
            potential -= G * masses[i] * masses[j] / r
    energy = kinetic + potential
    if energy >= 0:
        raise ValueError(f"Expected a bound orbit (E<0), got E={energy}")
    t_star = period * abs(energy)**1.5
    l_star = abs(angular_momentum) * math.sqrt(abs(energy))
    return energy, angular_momentum, t_star, l_star



class OrbitPageParser(HTMLParser):
    """Extract visible text, JSON-LD citation, and topology from an Atlas orbit page."""
    def __init__(self):
        super().__init__()
        self.text_parts = []
        self.in_script_jsonld = False
        self.script_parts = []
        self.capture_dd = False
        self.last_dt = ""
        self.topology = ""

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script" and attrs.get("type", "").lower() == "application/ld+json":
            self.in_script_jsonld = True
            self.script_parts = []
        if tag == "dt":
            self.last_dt = ""
        if tag == "dd" and self.last_dt.strip().lower() == "topology":
            self.capture_dd = True
            self.topology = ""

    def handle_endtag(self, tag):
        if tag == "script" and self.in_script_jsonld:
            self.in_script_jsonld = False
        if tag == "dt":
            pass
        if tag == "dd" and self.capture_dd:
            self.capture_dd = False

    def handle_data(self, data):
        text = " ".join(data.split())
        if not text:
            return
        if self.in_script_jsonld:
            self.script_parts.append(data)
        else:
            self.text_parts.append(text)
            # dt/dd content is rendered in document order; detect the topology label
            # by tracking a lightweight text sequence below.
            if self.capture_dd:
                self.topology += text + " "


def extract_page_metadata(html):
    parser = OrbitPageParser()
    parser.feed(html)
    # Robustly extract the topology <dd> following <dt>Topology</dt>.
    topology = ""
    m = re.search(r"<dt[^>]*>\s*Topology\s*</dt>\s*<dd[^>]*>(.*?)</dd>", html, re.I | re.S)
    if m:
        raw = re.sub(r"<[^>]+>", " ", m.group(1))
        raw = re.sub(r"\s+", " ", raw).strip()
        # Store the free-group class itself, not the explanatory parenthetical.
        topology = raw.split("(", 1)[0].strip()
    citation = {}
    for raw_json in parser.script_parts and ["".join(parser.script_parts)] or []:
        try:
            obj = json.loads(raw_json)
            citation = obj.get("citation", {}) if isinstance(obj, dict) else {}
        except Exception:
            pass
    # Parser stores the last JSON-LD script; fallback directly to regex if needed.
    if not citation:
        for block in re.findall(r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', html, re.I | re.S):
            try:
                obj = json.loads(block)
                if isinstance(obj, dict) and obj.get("citation"):
                    citation = obj["citation"]
                    break
            except Exception:
                continue
    year = str(citation.get("datePublished", "") or "")
    author = citation.get("author", "")
    if isinstance(author, dict):
        author = author.get("name", "")
    title = citation.get("name", "")
    doi_url = citation.get("url", "")
    journal = citation.get("isPartOf", "")
    if isinstance(journal, dict):
        journal = journal.get("name", "")
    reference = ""
    if title or author or year:
        author_year = f"{author} ({year})".strip() if author and year else f"{author} {year}".strip()
        parts = [author_year]
        if title:
            parts.append(title)
        if journal:
            parts.append(journal)
        if doi_url:
            parts.append(doi_url)
        reference = ", ".join(p for p in parts if p)
    return topology, year, reference


def is_equal_mass(masses):
    """Return True when all three masses are equal within floating-point tolerance."""
    m1, m2, m3 = masses
    return (
        math.isclose(m1, m2, rel_tol=EQUAL_MASS_REL_TOL, abs_tol=EQUAL_MASS_ABS_TOL)
        and math.isclose(m1, m3, rel_tol=EQUAL_MASS_REL_TOL, abs_tol=EQUAL_MASS_ABS_TOL)
    )


def process_orbit(item):
    """Download and process one catalogue orbit; return status and output row."""
    idx, key, meta = item
    url = f"https://www.threebodyorbits.com/orbit/{key}"
    row = {c: "" for c in OUTPUT_COLUMNS}
    row["Atlas_or_source_URL"] = url
    row["Atlas_ID"] = f"{meta.get('family', '')} {meta.get('code', key)}".strip()
    row["Family"] = meta.get("family", "")

    try:
        binary_url = f"{DATA_BASE}/orbits/{key}.bin"
        binary = fetch_bytes(binary_url)
        version, period, masses, ic_pub, ic_ref = parse_binary_header(binary)

        # Filter immediately after reading the binary header. Unequal-mass
        # solutions do not trigger a webpage request or invariant calculation.
        if not is_equal_mass(masses):
            return "skipped_unequal", None, key, masses, None

        raw_ic = ic_ref if USE_REFINED_IC else ic_pub
        ic = binary_ic_to_body_rows(raw_ic)
        E, L, Tstar, Lstar = compute_invariants(ic, masses, period)

        # Preserve the original v8 metadata extraction for equal-mass solutions.
        try:
            page_html = fetch_bytes(url).decode("utf-8", errors="replace")
            topology, year, reference = extract_page_metadata(page_html)
        except Exception as page_exc:
            print(f"    Metadata page warning for {key}: {page_exc}")
            topology, year, reference = "", "", ""

        if topology:
            row["Free_group_word"] = topology
        if year:
            row["Discovery_year_source_cited"] = year
        if reference:
            row["Discovery_reference"] = reference
        row["Period_invariant_T_star"] = f"{Tstar:.12g}"
        row["Angular_momentum_invariant_L_star"] = f"{Lstar:.12g}"
        return "ok", row, key, masses, (Tstar, Lstar)

    except Exception as exc:
        row["Period_invariant_T_star"] = "ERROR"
        row["Angular_momentum_invariant_L_star"] = "ERROR"
        row["Discovery_reference"] = f"ERROR: {exc}"
        return "error", row, key, None, str(exc)


def ask_worker_count():
    """Ask at launch how many parallel workers to use; Enter selects the default."""
    while True:
        answer = input(
            f"Number of download workers [default {DEFAULT_WORKERS}]: "
        ).strip()
        if not answer:
            return DEFAULT_WORKERS
        try:
            workers = int(answer)
        except ValueError:
            print("Please enter a whole number (for example, 5).")
            continue
        if workers < 1:
            print("Worker count must be at least 1.")
            continue
        return workers


def main():
    workers = ask_worker_count()
    output_path = HERE / OUTPUT_CSV

    print("Downloading Atlas catalogue...")
    catalogue = fetch_json(f"{DATA_BASE}/catalogue.json")
    catalogue_orbits = catalogue.get("orbits", [])
    orbit_by_key = {
        orbit["key"]: orbit
        for orbit in catalogue_orbits
        if isinstance(orbit, dict) and orbit.get("key")
    }
    items = [(i, key, meta) for i, (key, meta) in enumerate(orbit_by_key.items(), 1)]

    print(f"Atlas catalogue entries: {len(catalogue_orbits)}")
    print(f"Unique orbit keys to inspect: {len(items)}")
    print("Filtering for equal-mass solutions (m1 = m2 = m3)...")
    print(f"Parallel workers: {workers}")

    output_rows = []
    counts = {"ok": 0, "skipped_unequal": 0, "error": 0}
    errors = []

    # executor.map preserves catalogue order in the returned results.
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for completed, result in enumerate(executor.map(process_orbit, items), 1):
            status, row, key, masses, details = result
            counts[status] += 1
            if status == "ok":
                output_rows.append(row)
                tstar, lstar = details
                print(f"[{completed:04d}/{len(items)}] OK {key}: T*={tstar:.10g}, |L*|={lstar:.10g}")
            elif status == "skipped_unequal":
                print(f"[{completed:04d}/{len(items)}] SKIP {key}: unequal masses {masses}")
            else:
                output_rows.append(row)
                errors.append((key, details))
                print(f"[{completed:04d}/{len(items)}] ERROR {key}: {details}")

    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output_rows)

    print("\nFinished.")
    print(f"Equal-mass solutions written: {counts['ok']}")
    print(f"Unequal-mass solutions skipped: {counts['skipped_unequal']}")
    print(f"Failed downloads/processing: {counts['error']}")
    print(f"Output CSV: {output_path}")
    print("Note: failed rows are retained in the CSV for inspection.")
    if errors:
        print("Review ERROR rows in the output CSV.")


if __name__ == "__main__":
    main()
