"""Record real en-route traffic from the OpenSky Network into data/opensky/ (ignored by git).

Anonymous access allows 400 credits per day, and one world snapshot costs 4. Free for research
and education; commercial use needs an agreement: https://opensky-network.org

Run from the project folder:  python examples/collect_opensky.py [snapshots] [sessions] [hours between]
Two sessions of 48 snapshots per day use almost all the anonymous credits.

With a free account there are 4000 credits per day. Create an API client in the OpenSky account
page and save its file as  <your user folder>/.opensky/credentials.json  (never in the project).
"""

import ctypes
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

URL = "https://opensky-network.org/api/states/all"
EVERY = 10  # s, the resolution of anonymous access
FIELDS = {0: "id", 3: "time", 5: "lon", 6: "lat", 7: "alt", 9: "speed", 10: "track", 11: "vz"}
LOWEST = 7500.0  # m


TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"
CREDENTIALS = Path.home() / ".opensky" / "credentials.json"
_token = {"value": None, "until": 0.0}


def headers():
    """An access token if there is an account. It expires, so it is renewed when needed."""
    if not CREDENTIALS.exists():
        return {}
    if time.time() > _token["until"]:
        secret = json.loads(CREDENTIALS.read_text(encoding="utf8"))
        form = {
            "grant_type": "client_credentials",
            "client_id": secret["clientId"],
            "client_secret": secret["clientSecret"],
        }
        with urllib.request.urlopen(TOKEN_URL, urllib.parse.urlencode(form).encode(), timeout=30) as answer:
            data = json.load(answer)
        _token.update(value=data["access_token"], until=time.time() + data["expires_in"] - 60)
    return {"Authorization": f"Bearer {_token['value']}"}


def keep_awake():
    """Ask Windows not to sleep while this program runs. Closing the lid can still do it."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def snapshot():
    with urllib.request.urlopen(urllib.request.Request(URL, headers=headers()), timeout=30) as answer:
        remaining = answer.headers.get("X-Rate-Limit-Remaining")
        states = json.load(answer)["states"] or []
    rows = []
    for s in states:
        values = [s[i] for i in FIELDS]
        # Airborne, high, with every value, and measured by ADS-B (source 0).
        if not s[8] and s[16] == 0 and None not in values and s[7] > LOWEST:
            rows.append(values)
    return rows, int(remaining or 0)


def record(snapshots):
    folder = Path(__file__).parents[1] / "data" / "opensky"
    folder.mkdir(parents=True, exist_ok=True)
    began, rows, failed = datetime.now(timezone.utc), [], 0
    for n in range(snapshots):
        start = time.monotonic()
        try:
            new, remaining = snapshot()
            rows += new
            if remaining < 8:
                print("Daily credits finished")
                break
        except urllib.error.HTTPError as error:
            print(f"snapshot {n}: {error}. Stopping this session.")  # do not insist when refused
            break
        except (OSError, ValueError) as error:
            failed += 1
            print(f"snapshot {n}: {error}")
        time.sleep(max(0.0, EVERY - (time.monotonic() - start)))
    if not rows:
        print("Nothing recorded")
        return
    # The same position can appear in two snapshots.
    table = pd.DataFrame(rows, columns=FIELDS.values()).drop_duplicates(["id", "time"])
    table = table.sort_values(["id", "time"])
    name = f"states_{began:%Y%m%d_%H%M}"
    table.to_csv(folder / f"{name}.csv.gz", index=False)
    (folder / f"{name}.txt").write_text(
        f"Source: OpenSky Network, {URL}\nStart: {began:%Y-%m-%d %H:%M} UTC\nArea: world, above {LOWEST:.0f} m\n"
        "Licence: OpenSky terms of use, research and education only\n",
        encoding="utf8",
    )
    print(f"{len(table)} positions of {table['id'].nunique()} aircraft, {failed} failed snapshots: {name}", flush=True)


def main(snapshots=72, sessions=1, hours=12):
    keep_awake()
    print("With account" if CREDENTIALS.exists() else "Anonymous", flush=True)
    for n in range(sessions):
        if n:
            time.sleep(hours * 3600)
        record(snapshots)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
