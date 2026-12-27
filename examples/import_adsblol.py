"""Turn one day of the open archive of adsb.lol into our own files (all ignored by git).

Source: https://github.com/adsblol/globe_history_2026, Open Database License (ODbL 1.0): it asks
to name the source, and to share databases made from it under the same licence.

It reads the downloaded parts without unpacking them and writes into data/adsblol/:
    traffic_<day>_<hour>.csv.gz   everybody above 7500 m during one hour, like collect_opensky.py, and
                                  the altitude that the pilot has selected
    fleet_<day>_<type>.csv.gz     whole flights of one type that the engine can fly, with the Mach
                                  number, airspeed and bank that the aircraft transmit

Run from the project folder:
    python examples/import_adsblol.py <day, such as 20261215> <part 1> <part 2> ...
"""

import gzip
import io
import json
import sys
import tarfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from atc_advisor.units import FPM, FT, KT

ROOT = Path(__file__).parents[1]
LOWEST = 7500.0  # m
HOURS = (4, 8, 12, 16, 20)  # UTC, one hour each
PER_TYPE = 400  # aircraft of each type in the fleet file
FLEET = (
    "A20N A21N A319 A320 A321 A332 A333 A343 A359 A388 B38M B39M B734 B737 B738 B739 B744 B748 B752 B763 "
    "B772 B77W B788 B789 E170 E75L E190 E195 CRJ9 "
    "A306 A339 A35K B77L B78X BCS3 CRJ7 E295 E75S"
).split()
COLUMNS = ["time", "lat", "lon", "alt", "speed", "track", "vz", "bank", "mach", "tas", "sel_alt"]
KEPT = 90.0  # s that a selected value is remembered: the archive writes them about every 65 s


class Parts(io.RawIOBase):
    """Several files read as one."""

    def __init__(self, files):
        self.files, self.now = list(files), None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.now is None:
                if not self.files:
                    return 0
                self.now = open(self.files.pop(0), "rb")
            n = self.now.readinto(buffer)
            if n:
                return n
            self.now.close()
            self.now = None


def read_trace(raw):
    """Return (id, type, rows) of one aircraft, only ADS-B positions above LOWEST, in SI and degrees."""
    d = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    rows, start, chosen = [], d["timestamp"], (-np.inf, np.nan)
    for p in d["trace"]:
        height = p[3]
        if p[8]:
            chosen = (p[0], p[8].get("nav_altitude_mcp", np.nan) * FT)
        # Not on the ground, not a geometric altitude, not a stale position, measured by ADS-B.
        if not isinstance(height, (int, float)) or height * FT < LOWEST or p[6] & 9 or not str(p[9]).startswith("adsb"):
            continue
        if None in (p[4], p[5], p[7]):
            continue
        more = p[8] or {}
        bank = p[13] if len(p) > 13 else None
        rows.append([
            start + p[0], p[1], p[2], height * FT, p[4] * KT, p[5], p[7] * FPM,
            np.nan if bank is None else bank, more.get("mach", np.nan), more.get("tas", np.nan) * KT,
            chosen[1] if p[0] - chosen[0] <= KEPT else np.nan,
        ])
    return d["icao"], d.get("t") or "", np.array(rows, dtype=float).reshape(-1, len(COLUMNS))


def read_many(raws):
    return [r for r in map(read_trace, raws) if len(r[2]) > 20]


def batches(files, size=200):
    batch = []
    with tarfile.open(fileobj=io.BufferedReader(Parts(files), 1 << 22), mode="r|") as archive:
        for member in archive:
            if "trace_full" in member.name:
                batch.append(archive.extractfile(member).read())
                if len(batch) == size:
                    yield batch
                    batch = []
    yield batch


def main(day, *files):
    folder, midnight = ROOT / "data" / "adsblol", pd.Timestamp(day, tz="UTC").timestamp()
    traffic, fleet, count = {h: [] for h in HOURS}, [], Counter()
    with ProcessPoolExecutor(10) as pool:
        waiting = []
        for batch in batches(files):
            waiting.append(pool.submit(read_many, batch))
            while len(waiting) > 30:  # do not fill the memory
                keep(waiting.pop(0).result(), midnight, traffic, fleet, count)
        for task in waiting:
            keep(task.result(), midnight, traffic, fleet, count)
    for hour, tables in traffic.items():
        table = pd.concat(tables)
        table.to_csv(folder / f"traffic_{day}_{hour:02d}.csv.gz", index=False)
        print(f"{hour:02d} UTC: {len(table)} positions of {table['id'].nunique()} aircraft", flush=True)
    for kind, tables in pd.concat(fleet).groupby("type"):
        tables.to_csv(folder / f"fleet_{day}_{kind}.csv.gz", index=False)
    print("Fleet:", dict(count.most_common()))
    (folder / f"{day}.txt").write_text(
        "Source: adsb.lol, https://github.com/adsblol/globe_history_2026\nLicence: ODbL 1.0\n", encoding="utf8"
    )


def keep(results, midnight, traffic, fleet, count):
    for name, kind, rows in results:
        table = pd.DataFrame(rows, columns=COLUMNS).round(6)
        table.insert(0, "id", name)
        table["type"] = kind
        for hour, tables in traffic.items():
            inside = (rows[:, 0] >= midnight + 3600 * hour) & (rows[:, 0] < midnight + 3600 * (hour + 1))
            if inside.sum() > 20:
                tables.append(table.loc[inside, ["id", "time", "lon", "lat", "alt", "speed", "track", "vz", "type", "sel_alt"]])
        if kind in FLEET and count[kind] < PER_TYPE:
            count[kind] += 1
            fleet.append(table)


if __name__ == "__main__":
    main(*sys.argv[1:])
