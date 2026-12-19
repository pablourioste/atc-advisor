# Considerations

## Safety

- The system advises and never sends commands.
- Separation is checked by explicit geometry, independently of the network and the optimizer.
- Missing, old or impossible data must produce a visible warning, not a silent guess.
- When no safe manoeuvre is found, the UI must say so clearly.
- A missed conflict is much worse than a false alarm, but too many false alarms make people ignore the tool.

## Human in the loop

- Every suggestion can be accepted, rejected or ignored.
- Show few suggestions, ranked. Extra verification work is a cost for the controller (an "automation tax").
- Suggestions should be stable. A list that changes every second cannot be trusted.
- Record what was suggested and what the person decided.

## Explainability (XAI)

Each suggestion should answer four questions: which conflict, when, why this manoeuvre, and what it costs. For example:

> IBE123 and VLG456 will be 3.1 NM apart at the same level in 4 min. Climb IBE123 to FL360: minimum separation becomes 1000 ft vertical, with no new conflicts.

The optimizer makes this easy, since its cost and constraints are explicit. For the network, show the prediction error measured in similar situations.

## Machine learning pitfalls

- **Data leakage:** split train and test by *flight* (or by day), never by random rows. Neighbouring rows of one flight are almost identical.
- **Weak baselines:** always report constant velocity next to the network.
- **Average errors hide problems:** report turns, climbs and straight flight separately.
- **Distribution shift:** a model trained on one sector or on simulated data may fail elsewhere.
- **No uncertainty:** a single predicted point looks more certain than it is.

## Data

- OpenSky data has gaps, altitude jumps and limited coverage in some areas.
- Check the OpenSky terms of use and citation rules before publishing results.
- Never commit datasets or API credentials. `data/` and `.env` are in `.gitignore`.

## Regulation, for context

EASA's AI Concept Paper Issue 2 gives guidance for Level 1 (assistance to the human) and Level 2 (human-AI teaming) machine learning. This project resembles Level 1. Reading its sections on learning assurance and explainability is useful, but the project does not aim for certification.

## Current real systems

The FAA expanded SMART, an AI-assisted traffic management tool by Air Space Intelligence, to all 22 en-route centers in November 2026. Press reports describe questions from lawmakers, and the controllers' union said it was not involved in its design or testing. The lesson for this project is to involve the user early and to validate before deploying. The project's initial notes also mention a whistleblower warning, which was not confirmed in a quick search on 2026-12-19.

Sources are in [references](04-references.md).
