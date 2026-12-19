# Greenhouse Plant Growth Monitor

Visible crop-canopy change per bench zone from one fixed
greenhouse camera: green coverage, yellowing share and a
canopy-height proxy over time, with a growth-rate board and
STALLED / YELLOWING flags plus a timestamped event log.
Pure OpenCV/NumPy pixels, no model file.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)

## What it does

- **Bench zones** — configurable rectangles over each bench
  or hanging row (`--zones "A:x0,y0,x1,y1;B:..."` in the
  1280×720 working frame; the defaults suit the demo
  footage: two seedling benches and one hanging-pot row).
- **Per zone**, from the pixels inside it (HSV):
  **green %** (green-hue share — the canopy cover; the hue
  band starts at 30 because greenhouse foliage under warm
  light reads yellow-green, hue ~30–35, not pure green),
  **yellow %** (bright yellow share, kept distinct from
  red-brown pots and soil) and **height %**, a
  canopy-height proxy: the topmost row that is at least 3%
  foliage, measured up from the zone bottom as a % of zone
  height. A relative proxy in image space, never a
  measurement in cm.
- A **baseline** is learned over the first seconds, then
  each zone is judged against it: **GROWING** (cover up
  ≥ 3 points and rate ≥ +5 points/minute), **DECLINING**
  (the mirror image), **STALLED** (after `--stall-window`
  seconds the cover has moved < 1.5 points either way),
  **YELLOWING** (yellow share ≥ 8% of the zone, sustained)
  or **STEADY**. The board shows cover, yellowing, height
  proxy, growth rate and a cover sparkline per zone; flags
  raise a banner, and a timestamped event log plus
  end-of-run summary are written next to the output video.

Typical use: a fixed greenhouse camera (or daily timelapse
frames) that flags "bench B has not moved in a week, the
hanging row is turning yellow — go and look", instead of
relying on someone noticing during rounds. Set
`--stall-window` to your real check interval in deployment;
the 120 s real-mode default only suits short clips.

## Demo (honest note)

The demo video is this code running in **real mode** on
fresh free-licence stock footage (Pexels 6508915 — a
greenhouse with a hanging-pot row over seedling benches,
11.6 s looped to 30 s, downloaded for this build and never
used by any earlier project). Result: 900 frames, 300
analysis rounds, **all three zones STEADY the whole run,
no flags** — final green cover A bench-left 39.6%
(baseline 39.1%, change +0.6 points), B bench-right 56.6%
(+0.5), C hanging row 12.8% (+0.2); yellow share at most
1.9% in any zone; height proxy 83% / 94% / 50%. That is
the honest result: **real plants do not visibly grow in
30 seconds, so the growth rate is near zero** — the demo
proves stable measurement and no false alarms, not growth.
The clip also has a slow camera drift, which is exactly
why GROWING demands a ≥ 3-point cover change on top of the
rate: drift alone never tripped it. Baselines are relearned
at each loop wrap (logged). Frames were inspected at 6 s
and 20 s.

Growth and the flags were verified in **simulation mode
only** (rendered benches, same HSV pixel logic judged from
pixels, 90 s): bench A grows — GROWING from 14.0 s, cover
7.6% → 49.8%, height proxy 30% → 94%; bench B never moves
— STALLED at 45.0 s (40 s stall window); hanging row C
turns yellow — YELLOWING at 40.6 s, yellow share 27.2%.
The simulation is an internal logic check, never presented
as the demo.

## Honest limits

- This measures **visible green change** in a fixed view.
  It is not a yield estimate and not a health or disease
  diagnosis: yellowing-like colour can be light, variety,
  senescence or camera white balance, and a stalled bench
  needs a human to find out why.
- The camera must stay fixed and zones must sit on the
  benches for that camera. A slow drift brings more foliage
  into a zone and reads as growth; a moved camera
  invalidates the baseline.
- Real growth is slow — this is meant for timelapse or
  repeated checks over hours to days, with
  `--stall-window` set to match, not for watching a live
  feed for a minute.
- People, trolleys, watering and shadows inside a zone move
  the numbers; keep zones tight on the canopy. The height
  proxy is relative to the zone, so zones of different
  sizes are not directly comparable.

## Run it

```bat
pip install -r requirements.txt
python greenhouse_plant_growth_monitor.py --source pick
python greenhouse_plant_growth_monitor.py
python greenhouse_plant_growth_monitor.py --source 0
python greenhouse_plant_growth_monitor.py --source greenhouse.mp4 --loop --out demo.mp4
python greenhouse_plant_growth_monitor.py --simulate --out sim.mp4
```

Running with no arguments (or `--source pick`) opens a
file-picker dialog. Press **Q** to quit. Output video plus
`<output>_events.log` and `<output>_summary.txt` are written
next to the chosen output path.

## Author

Abdul Hanan — Computer Vision developer (Python, OpenCV, YOLO).
