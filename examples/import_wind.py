"""The wind and the airspeed that the aircraft measure themselves, for half of the traffic.

The archive calculates the wind from what each aircraft sends: airspeed, heading, ground speed and track.
Source and licence: the same as examples/import_adsblol.py. It writes data/adsblol/wind_<day>.csv.gz, with one row a
minute for each aircraft above 7500 m: where the wind goes TO, east and north [m/s], true airspeed [m/s] and Mach.

Run from the project folder:
    python examples/import_wind.py <day, such as 20261210> <part 1> <part 2> ...
"""

import gzip
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from import_adsblol import LOWEST, ROOT, batches

from atc_advisor.prediction.wind import from_table
from atc_advisor.units import FT, KT

EVERY = 60.0  # s
BEFORE = 5400.0  # s
STRONGEST = 130.0  # m/s: more than this is an error of the data (assumed)
LARGEST_BANK = 5.0  # deg: in a turn the heading and the track are not from the same moment
COLUMNS = ["id", "time", "lat", "lon", "alt", "east", "north", "tas", "mach"]


def winds(raws):
    rows = []
    for raw in raws:
        d = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
        last = -EVERY
        for p in d["trace"]:
            more, height = p[8], p[3]
            if not more or "ws" not in more or p[0] - last < EVERY:
                continue
            if not isinstance(height, (int, float)) or height * FT < LOWEST or p[6] & 9 or abs(more.get("roll", 0.0)) > LARGEST_BANK:
                continue
            speed, origin = more["ws"] * KT, math.radians(more["wd"])  # `wd` is where it comes FROM
            if speed > STRONGEST or "tas" not in more:
                continue
            last = p[0]
            rows.append((d["icao"], round(d["timestamp"] + p[0], 1), p[1], p[2], round(height * FT, 1), round(-speed * math.sin(origin), 2),
                         round(-speed * math.cos(origin), 2), round(more["tas"] * KT, 1), more.get("mach")))  # fmt: skip
    return rows


def load_winds(days, hours):
    """`WindMemory` of the hours ("04"...) of these days, and of the hour and a half before each one."""
    parts = []
    for day in days:
        file = ROOT / "data" / "adsblol" / f"wind_{day}.csv.gz"
        if not file.exists():
            print(f"{day}: no winds")
            continue
        table = pd.read_csv(file, usecols=COLUMNS[1:7])
        midnight = pd.Timestamp(day, tz="UTC").timestamp()
        for hour in hours:
            start = midnight + 3600 * int(hour)
            parts.append(table[table["time"].between(start - BEFORE, start + 7200)])
    return from_table(pd.concat(parts).drop_duplicates())


def main(day, *files):
    rows = []
    with ProcessPoolExecutor(8) as pool:
        waiting = []
        for batch in batches(files):
            waiting.append(pool.submit(winds, batch))
            if len(waiting) > 24:
                rows += waiting.pop(0).result()
        for w in waiting:
            rows += w.result()
    table = pd.DataFrame(rows, columns=COLUMNS).sort_values("time")
    table.to_csv(ROOT / "data" / "adsblol" / f"wind_{day}.csv.gz", index=False)
    print(f"{day}: {len(table)} winds of {table['id'].nunique()} aircraft, median {((table.east**2 + table.north**2) ** 0.5).median():.0f} m/s")


if __name__ == "__main__":
    main(*sys.argv[1:])
