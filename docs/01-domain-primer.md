# Domain primer: air traffic control

## Who controls what

| Unit | Area | Typical problem |
|---|---|---|
| Ground / Tower | Airport surface, runway, immediate vicinity | Runway occupancy, take-off and landing order |
| Approach (TMA) | Climbs and descents around airports | Merging arrivals into one sequence |
| En route (ACC) | Cruise sectors | Crossing traffic, altitude changes |
| Flow management (ATFM) | A whole region, hours ahead | Demand greater than capacity |

**This project starts with one en-route sector.** Its traffic is smoother and its separation rules are simpler than at an airport. Arrival sequencing is an extension, since it adds wake turbulence and runway rules.

## Separation minima

A *loss of separation* happens only when the horizontal **and** the vertical distances are below their minima at the same time.

| Rule | Value used here | Status |
|---|---|---|
| Horizontal, with surveillance | 5 NM | Baseline in ICAO Doc 4444, according to SKYbrary. The local authority may set another value. |
| Vertical, below FL290 | 1000 ft | SKYbrary |
| Vertical, FL290 to FL410 with RVSM | 1000 ft | ICAO Doc 9574 |
| Vertical, above FL290 without RVSM | 2000 ft | SKYbrary |
| Horizontal, terminal area | 3 NM | Common reduced value. **To verify** in Doc 4444 chapter 8 and the Spanish AIP. |

### Wake turbulence (only for the sequencing extension)

A follower must stay further behind a heavier leader. These commonly quoted ICAO distances were written from general knowledge, so **verify them in Doc 4444 before using them in code**.

| Leader | Follower | Distance |
|---|---|---|
| Heavy | Heavy | 4 NM |
| Heavy | Medium | 5 NM |
| Heavy | Light | 6 NM |
| Medium | Light | 5 NM |

## What a controller can change

| Manoeuvre | Advantage | Cost |
|---|---|---|
| Altitude | Resolves quickly and is easy to monitor | Fuel, if moved away from the optimal level |
| Heading (vector) | Works at the same level | Extra distance, and needs a return to the route |
| Speed | Little disruption | Slow effect, and a narrow range in cruise |
| Sequence | Reduces total delay | Affects several aircraft |

## The geometry of a conflict

For two aircraft with relative position **r** and relative velocity **v** (both horizontal), the time of closest approach is

$$t_{CPA} = -\frac{\mathbf r\cdot\mathbf v}{\mathbf v\cdot\mathbf v}, \qquad d_{CPA} = \lVert \mathbf r + \mathbf v\,t_{CPA}\rVert$$

This assumes constant velocity. It is implemented in [`conflict.py`](../src/atc_advisor/conflict.py), which also checks the vertical dimension.

## Units

| Quantity | ATC unit | SI |
|---|---|---|
| Distance | 1 NM | 1852 m |
| Altitude | 1 ft | 0.3048 m |
| Speed | 1 kt | 0.514444 m/s |
| Vertical rate | 1 ft/min | 0.00508 m/s |

The code uses SI everywhere and converts only for input and display. Heading is measured clockwise from north, so `east = V sin(heading)` and `north = V cos(heading)`.

## Glossary

- **ADS-B**: aircraft broadcast their own position and velocity. OpenSky collects these messages.
- **FL350**: flight level 350, a pressure altitude of 35 000 ft.
- **CPA**: closest point of approach.
- **CD&R**: conflict detection and resolution.
- **RVSM**: reduced vertical separation minimum.
- **AMAN**: arrival manager, a tool that proposes an arrival sequence.
- **Clearance**: the instruction or permission a controller gives to a pilot.
- **Look-ahead time**: how far into the future the system predicts.

Sources are listed in [references](04-references.md).
