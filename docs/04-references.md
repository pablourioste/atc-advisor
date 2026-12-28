# References

Checked on 2026-12-19. "Not opened" means that the link came from a search result and its content still has to be read.

## Simulators and tools

| Resource | Use | Notes |
|---|---|---|
| [BlueSky](https://github.com/TUDelft-CNS-ATM/bluesky) | Open-source air traffic simulator in Python | MIT. `pip install "bluesky-simulator[full]"`. Optional from phase 3. |
| [bluesky-gym](https://github.com/TUDelft-CNS-ATM/bluesky-gym) | Reinforcement learning environments on BlueSky | MIT. `pip install bluesky-gym`. Optional. |
| [WebATM](https://github.com/amvlab/WebATM) | Web client for BlueSky | AGPL-3.0, so check the licence before reusing its code. |
| [PyTorch tutorials](https://pytorch.org/tutorials/) | Phase 2 | Not opened |
| [CasADi documentation](https://web.casadi.org/docs/) | Phase 4 | Not opened |
| [Streamlit documentation](https://docs.streamlit.io/) | Phase 5 | Not opened |

## Data

**[OpenSky REST API](https://openskynetwork.github.io/opensky-api/rest.html)**

- Login uses OAuth2 client credentials. Basic authentication is no longer accepted.
- Daily credits for `/states`: 400 anonymous, 4000 with a standard account.
- One call costs 1 to 4 credits depending on the area. A box of up to 25 square degrees costs 1.
- Time resolution is 10 s anonymous and 5 s with an account, which can also look back up to 1 hour.
- Select an area with `lamin`, `lomin`, `lamax`, `lomax`. Positions are in degrees, altitudes in metres, speeds in m/s.

**[OpenSky Trino](https://openskynetwork.github.io/opensky-api/trino.html)** gives access to historical data after an application form. [pyopensky](https://github.com/open-aviation/pyopensky) is a Python client. Not opened.

## Papers

| Paper | Why read it |
|---|---|
| Du, Wu, Leng, Wandelt (2025), *AI4ATM: A review on how Artificial Intelligence paves the way towards autonomous Air Traffic Management*, Journal of the Air Transport Research Society 5, 100077. [doi:10.1016/j.jatrs.2025.100077](https://doi.org/10.1016/j.jatrs.2025.100077) | Overview of the field. Read first. |
| Ribeiro, Ellerbroek, Hoekstra (2020), [review of conflict resolution methods](https://pure.tudelft.nl/ws/portalfiles/portal/80070511/aerospace_07_00079_v2.pdf) | Map of phase 4 methods. Not opened. |
| [Disjunctive linear separation conditions and mixed-integer formulations for aircraft conflict resolution](https://arxiv.org/abs/1911.12997) | Exact optimization of speed, heading and altitude. Not opened. |
| [Deep Learning in ATM: A Survey](https://mdpi.com/2226-4310/10/4/358/htm) | Background for phase 3. Not opened. |
| [FlightPatchNet](https://arxiv.org/abs/2405.16200) | Recent prediction model trained on OpenSky data. Not opened. |

## Rules and safety

- [SKYbrary: Separation Standards](https://skybrary.aero/articles/separation-standards). Read through a search summary, since the page could not be opened automatically.
- ICAO Doc 4444 (PANS-ATM), chapters 5 and 8. The authority for separation values.
- [EASA AI Concept Paper Issue 2](https://www.easa.europa.eu/en/document-library/general-publications/easa-artificial-intelligence-concept-paper-issue-2)
- [AVweb on the FAA SMART expansion](https://avweb.com/aviation-news/faa-expands-ai-assisted-traffic-management/) and [on lawmakers' questions](https://avweb.com/aviation-news/lawmakers-question-faa-nationwide-ai-use/)

## Judging conflict alerts

- Paglione (FAA), Oaks, Ryan (General Dynamics), [Methodology for Evaluating and Regression Testing a Conflict Probe](https://zenodo.org/record/1267231/files/article.pdf). Read. Source of the shifted traffic of `examples/shifted_traffic.py`. A possible false alert that ends because of a clearance is left out of the count (p. 7).
- Bilimoria (NASA), Paglione (FAA), Lee (UC Santa Cruz), [Performance Analysis of a Conflict Probe Utilizing Only State Vector Information](https://icas.org/ICAS_ARCHIVE/ICAS2004/PAPERS/216.PDF), ICAS 2004. Read. Also shifts the traffic in time, and only shows an alert after it is stable for 3 cycles. Tried here: it lost detections, so it is not used.

## Wake turbulence in cruise

- [EASA SIB 2017-10R1](https://ad.easa.europa.eu/ad/2017-10R1), 2 September 2021. Read. A wake typically lasts 2-3 min and sinks at about 400 ft/min; it can be met up to 25 NM behind, the most significant ones within 15 NM. PANS-ATM has no specific horizontal wake minima en route. The lower the crossing angle, the higher the effect.
- [Sensitivity Analysis of Maximum Circulation of Wake Vortex Encountered by En-Route Aircraft](https://mdpi.com/2226-4310/8/7/194), Aerospace 2021, 8(7), 194. Sections 1 and 2 read. The equations of `wake.py`, and the A380 used to test them. It warns that no decay model has been validated in cruise.

## Optional: speech

[atco2-corpus](https://github.com/idiap/atco2-corpus) and [WhisperATC](https://github.com/jlvdoorn/WhisperATC) cover radio transcription. They come from the project's initial notes and were not checked.
