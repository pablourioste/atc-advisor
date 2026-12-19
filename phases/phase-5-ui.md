# Phase 5: user interface

**Goal:** a screen where a person sees the traffic, understands the problem and decides.

Start with Streamlit and Plotly, since everything stays in Python (`pip install -e ".[ui]"`). Move to a web frontend or WebATM only if Streamlit becomes a limit.

## Screen

- **Map:** aircraft with callsign, flight level and speed, the past track, the predicted track and the sector border
- **Conflict list:** the pair, the time left and the minimum distance, with the most urgent first
- **Suggestions:** up to 3 per conflict, each with its reason, its cost, and Accept and Reject buttons
- **Controls:** choose a scenario, play, pause, speed
- **Status:** age of the data, and a clear warning when something fails

Use colour together with text or shape, so that a conflict is not shown by colour alone.

## Tasks

- [ ] Static map of one scenario
- [ ] Time slider or play button
- [ ] Predicted tracks and conflicts
- [ ] Suggestions with Accept and Reject, and the effect visible on the map
- [ ] A log of decisions
- [ ] Ask someone else to use it without help, and write down what confused them

## Done when

- [ ] A full scenario works from detection to an accepted suggestion
- [ ] Another person understands a suggestion without an explanation

## Check yourself

1. What should the screen show when the data is 30 s old?
2. How many suggestions are too many?
