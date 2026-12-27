"""The route of every flight number of one day, to use it as a home-made flight plan on another day.

Source and licence: the same as examples/import_adsblol.py. It writes data/adsblol/routes_<day>.csv.gz
with one position every 30 s or more, above 7500 m, of the aircraft that send a flight number.

Run from the project folder:
    python examples/import_routes.py <day, such as 20261210> <part 1> <part 2> ...
"""

import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from import_adsblol import LOWEST, ROOT, batches

from atc_advisor.units import FT

EVERY = 30.0  # s
NEW_FLIGHT = 1800.0  # s without data: the number may have changed


def routes(raws):
    rows = []
    for raw in raws:
        d = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
        number, last, kept = "", -1e9, -1e9
        for p in d["trace"]:
            if p[0] - last > NEW_FLIGHT:
                number = ""
            last = p[0]
            if p[8] and p[8].get("flight", "").strip():
                number = p[8]["flight"].strip()
            height = p[3]
            if not number or not isinstance(height, (int, float)) or height * FT < LOWEST or p[6] & 9:
                continue
            if str(p[9]).startswith("adsb") and p[0] - kept >= EVERY:
                kept = p[0]
                rows.append((number, d["icao"], round(d["timestamp"] + p[0], 1), p[1], p[2], round(height * FT)))
    return rows


def main(day, *files):
    found, waiting = [], []
    with ProcessPoolExecutor(8) as pool:
        for batch in batches(files):
            waiting.append(pool.submit(routes, batch))
            while len(waiting) > 24:  # do not fill the memory
                found += waiting.pop(0).result()
        for task in waiting:
            found += task.result()
    table = pd.DataFrame(found, columns=["flight", "id", "time", "lat", "lon", "alt"])
    table.to_csv(ROOT / "data" / "adsblol" / f"routes_{day}.csv.gz", index=False)
    print(f"{day}: {len(table)} positions, {table['flight'].nunique()} flight numbers, {table['id'].nunique()} aircraft")


if __name__ == "__main__":
    main(*sys.argv[1:])
