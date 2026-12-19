#!/usr/bin/env python3
"""
Greenhouse plant growth monitor -- visible crop-canopy
change per bench zone from one fixed greenhouse camera:
green coverage, yellowing share and a canopy-height proxy
over time, with a growth-rate board and STALLED / YELLOWING
flags plus a timestamped event log.

What it does (pure OpenCV/NumPy pixels, no model file):
    * Bench zones -- configurable rectangles over each bench
      or hanging row (--zones "A:x0,y0,x1,y1;B:..." in the
      1280x720 working frame; the defaults suit the demo
      footage: two seedling benches and one hanging-pot row).
    * Per zone, from the pixels inside it (HSV):
          green %    share of green-hue pixels (hue 30-95,
                     saturation >= 40) -- the canopy cover.
                     The low hue bound matters: greenhouse
                     foliage under warm light reads yellow-
                     green (hue ~30-35), not pure green.
          yellow %   share of bright yellow pixels (hue
                     17-29, saturation >= 80, value >= 90) --
                     yellowing-like foliage, kept distinct
                     from red-brown pots and soil (darker,
                     lower hue).
          height %   canopy-height proxy: the topmost row
                     that is at least 3% green, measured up
                     from the zone bottom as a % of zone
                     height. A relative proxy in image
                     space, never a measurement in cm.
    * A baseline is learned over the first seconds, then
      each zone is judged against it:
          GROWING    green cover up >= 3 points and growth
                     rate >= +5 points/minute
          DECLINING  green cover down >= 3 points and rate
                     <= -5 points/minute
          STALLED    after --stall-window seconds (default
                     120 s real mode -- set it to the real
                     check interval, e.g. a day of timelapse,
                     in deployment) the cover has moved
                     less than 1.5 points either way
          YELLOWING  yellow share >= --yellow-pct (default
                     8% of the zone), sustained
          STEADY     none of the above yet
      The board shows cover, yellowing, height proxy,
      growth rate and a cover sparkline per zone; flags
      raise a banner. Timestamped event log and an
      end-of-run summary are written next to the output.

Honest limits -- read before trusting a flag:
    * This measures VISIBLE GREEN CHANGE in a fixed view.
      It is not a yield estimate and not a health or
      disease diagnosis: yellowing-like colour can be
      light, variety, senescence or camera white balance,
      and a stalled bench needs a human to find out why.
    * The camera must stay fixed and zones must sit on the
      benches for that camera. A slow camera drift brings
      more foliage into a zone and reads as growth; a moved
      camera invalidates the baseline.
    * Real growth is slow: in a 30 s clip a healthy bench
      correctly reads STEADY with a near-zero rate. The
      tool is meant for timelapse / repeated checks over
      hours to days, with --stall-window set to match.
    * People, trolleys, watering and shadows inside a zone
      move the numbers; keep zones on the canopy.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (rendered benches: bench A grows,
                bench B stays put, hanging row C turns
                yellow -- fed through the SAME HSV pixel
                logic, judged only from rendered pixels; it
                never reads the simulation's ground truth.
                Internal logic check only, never a demo.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python greenhouse_plant_growth_monitor.py --source pick
    python greenhouse_plant_growth_monitor.py
    python greenhouse_plant_growth_monitor.py --source 0
    python greenhouse_plant_growth_monitor.py --source greenhouse.mp4 --loop --out demo.mp4
    python greenhouse_plant_growth_monitor.py --simulate --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.

Author: Abdul Hanan
"""

import argparse
import os
import sys
from collections import deque

import cv2
import numpy as np

WORK_W, WORK_H = 1280, 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
CANVAS_H = VIDEO_H + STRIP_H
STATUS_COLOURS = {"TRACKING": (200, 200, 200),
                  "STEADY": (60, 200, 60),
                  "GROWING": (80, 230, 120),
                  "DECLINING": (0, 180, 255),
                  "STALLED": (0, 140, 255),
                  "YELLOWING": (40, 40, 230)}
# demo footage: left seedling bench, right seedling bench,
# far hanging-pot row
DEFAULT_ZONES = ("A:20,500,620,705;B:700,420,1270,705;"
                 "C:850,180,1270,400")
ZONE_LABELS = {"A": "BENCH-L", "B": "BENCH-R", "C": "HANGING"}


def parse_zones(text):
    zones = {}
    for part in text.split(";"):
        name, coords = part.split(":")
        zones[name.strip()] = tuple(int(v)
                                     for v in coords.split(","))
    return zones


def zone_signals(frame, zones):
    """Per-zone (green %, yellow %, canopy top row)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(int)
    s = hsv[:, :, 1].astype(int)
    v = hsv[:, :, 2].astype(int)
    green = (h >= 30) & (h <= 95) & (s >= 40) & (v >= 30)
    yellow = (h >= 17) & (h < 30) & (s >= 80) & (v >= 90)
    out = {}
    for name, (x0, y0, x1, y1) in zones.items():
        g = green[y0:y1, x0:x1]
        # canopy top from all foliage (green or yellow), so a
        # yellowing canopy does not read as height zero
        rows = (g | yellow[y0:y1, x0:x1]).mean(axis=1)
        idx = np.where(rows >= 0.03)[0]
        top = int(y0 + idx[0]) if len(idx) else y1
        out[name] = (100.0 * float(g.mean()),
                     100.0 * float(yellow[y0:y1, x0:x1].mean()),
                     top)
    return out


class ZoneState:
    def __init__(self, rect, baseline_secs, stall_window,
                 grow_rate, yellow_pct):
        self.rect = rect
        self.baseline_secs = baseline_secs
        self.stall_window = stall_window
        self.grow_rate = grow_rate
        self.yellow_pct = yellow_pct
        self.ema = None            # (green %, yellow %, top)
        self.status = "TRACKING"
        self.pending = None
        self.pending_since = 0.0
        self.time_in_status = {k: 0.0 for k in STATUS_COLOURS}
        self.history = deque(maxlen=900)   # (t, green %)
        self.max_yellow = 0.0
        self.flags = {"STALLED": 0, "YELLOWING": 0}
        self.reset_baseline(0.0)

    def reset_baseline(self, t):
        self.baseline_start = t
        self.baseline_samples = []
        self.baseline = None       # (green %, height %)
        self.baseline_end = None

    @property
    def height_pct(self):
        if self.ema is None:
            return 0.0
        _, y0, _, y1 = self.rect
        return 100.0 * (y1 - self.ema[2]) / max(1, y1 - y0)

    @property
    def change(self):
        if self.baseline is None or self.ema is None:
            return 0.0
        return self.ema[0] - self.baseline[0]

    def rate(self, t):
        """Growth rate, green-cover points per minute."""
        if self.baseline_end is None:
            return 0.0
        elapsed = t - self.baseline_end
        if elapsed < 5.0:
            return 0.0
        return self.change / (elapsed / 60.0)

    def raw_status(self, t):
        if self.baseline is None:
            return "TRACKING"
        green, yellow, _ = self.ema
        if yellow >= self.yellow_pct:
            return "YELLOWING"
        elapsed = t - self.baseline_end
        if (elapsed >= self.stall_window
                and abs(self.change) < 1.5):
            return "STALLED"
        r = self.rate(t)
        if self.change >= 3.0 and r >= self.grow_rate:
            return "GROWING"
        if self.change <= -3.0 and r <= -self.grow_rate:
            return "DECLINING"
        return "STEADY"

    def update(self, name, signals, t, dt, events):
        green, yellow, top = signals
        if self.ema is None:
            self.ema = (green, yellow, float(top))
        else:
            a = 0.15
            self.ema = tuple((1 - a) * e + a * x
                             for e, x in zip(self.ema,
                                             (green, yellow,
                                              float(top))))
        self.max_yellow = max(self.max_yellow, self.ema[1])
        self.history.append((t, self.ema[0]))
        if self.baseline is None:
            self.baseline_samples.append(
                (self.ema[0], self.height_pct))
            if t - self.baseline_start >= self.baseline_secs:
                arr = np.array(self.baseline_samples)
                self.baseline = (float(arr[:, 0].mean()),
                                 float(arr[:, 1].mean()))
                self.baseline_end = t
                events.append(
                    (t, f"zone {name} baseline learned: green "
                        f"{self.baseline[0]:.1f}%, height proxy "
                        f"{self.baseline[1]:.0f}%"))
        g = self.raw_status(t)
        if g != self.status:
            if self.pending != g:
                self.pending, self.pending_since = g, t
            elif t - self.pending_since >= 2.0:
                events.append(
                    (t, f"zone {name} {self.status} -> {g} "
                        f"(green {self.ema[0]:.1f}%, change "
                        f"{self.change:+.1f} pts, rate "
                        f"{self.rate(t):+.1f} pts/min, yellow "
                        f"{self.ema[1]:.1f}%, height "
                        f"{self.height_pct:.0f}%)"))
                if g in self.flags:
                    self.flags[g] += 1
                self.status, self.pending = g, None
        else:
            self.pending = None
        self.time_in_status[self.status] += dt


_rng = np.random.default_rng(7)
_SIM_LEAVES = (_rng.integers(-46, 47, size=(24, 14, 2)),
               _rng.integers(0, 3, size=(24, 14)))


def render_sim(t):
    """Rendered benches; A grows, B stalled, C yellows.
    Pixels only -- judged from the same image."""
    img = np.full((WORK_H, WORK_W, 3), (205, 215, 210), np.uint8)
    # greenhouse roof lines and back wall
    for x in range(0, WORK_W + 1, 160):
        cv2.line(img, (x, 0), (x + 220, 300), (170, 178, 175), 3)
    cv2.rectangle(img, (0, 640), (WORK_W, WORK_H),
                  (150, 145, 135), -1)
    offsets, shades = _SIM_LEAVES
    greens = [(45, 150, 55), (35, 175, 70), (60, 130, 45)]

    def ramp(t, t0, t1, a, b):
        if t <= t0:
            return a
        if t >= t1:
            return b
        return a + (b - a) * (t - t0) / (t1 - t0)

    def bench(x0, x1, table_y, height, first_cluster):
        cv2.rectangle(img, (x0, table_y), (x1, table_y + 16),
                      (95, 95, 100), -1)
        for lx in (x0 + 20, x1 - 30):
            cv2.rectangle(img, (lx, table_y + 16),
                          (lx + 10, WORK_H - 10), (80, 80, 85), -1)
        n = 7
        for i in range(n):
            cx = int(x0 + (i + 0.5) * (x1 - x0) / n)
            top = int(table_y - height)
            cv2.line(img, (cx, table_y), (cx, top + 18),
                     (40, 110, 45), 4)
            spread = 14 + height * 0.42
            for j in range(14):
                ox, oy = offsets[first_cluster + i, j]
                lx = int(cx + ox * spread / 46.0)
                ly = int(top + 22 + (oy + 46) * height / 130.0)
                r = max(5, int(6 + height * 0.13))
                cv2.ellipse(img, (lx, ly), (r, max(4, r * 2 // 3)),
                            float((i * 37 + j * 53) % 180), 0, 360,
                            greens[shades[first_cluster + i, j]], -1)

    # A: left bench grows from sprouts to a full canopy
    bench(30, 610, 655, ramp(t, 5, 70, 26, 145), 0)
    # B: right bench never grows
    bench(710, 1260, 655, 72, 7)
    # C: hanging pots, foliage turns yellow
    k = ramp(t, 18, 42, 0.0, 1.0)
    for i in range(5):
        cx = 905 + i * 82
        cv2.line(img, (cx, 180), (cx - 26, 338), (120, 90, 80), 2)
        cv2.line(img, (cx, 180), (cx + 26, 338), (120, 90, 80), 2)
        for j in range(14):
            ox, oy = offsets[14 + i, j]
            base = np.array(greens[shades[14 + i, j]], float)
            yellow = np.array((30, 200, 220), float)  # BGR
            col = tuple(int(c) for c in base * (1 - k)
                        + yellow * k)
            cv2.ellipse(img, (cx + int(ox * 0.8),
                              300 + int(oy * 0.75)),
                        (17, 12), float((i * 41 + j * 29) % 180),
                        0, 360, col, -1)
        cv2.rectangle(img, (cx - 34, 338), (cx + 34, 398),
                      (60, 70, 150), -1)
    cv2.putText(img, "SIMULATION - internal logic check only",
                (30, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (40, 40, 40), 2)
    cv2.putText(img, "bench A grows   bench B stalled   "
                     "hanging row C yellows",
                (30, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (60, 60, 60), 1)
    return img


def draw_canvas(frame, zones, states, t, title):
    canvas = np.full((CANVAS_H, WORK_W, 3), (28, 28, 28), np.uint8)
    small = cv2.resize(frame, (VIDEO_W, VIDEO_H))
    sx, sy = VIDEO_W / WORK_W, VIDEO_H / WORK_H
    for name, (x0, y0, x1, y1) in zones.items():
        st = states[name]
        col = STATUS_COLOURS.get(st.status, (200, 200, 200))
        cv2.rectangle(small, (int(x0 * sx), int(y0 * sy)),
                      (int(x1 * sx), int(y1 * sy)), col, 2)
        if st.ema is not None:   # canopy top line
            ty = int(st.ema[2] * sy)
            for dx in range(int(x0 * sx), int(x1 * sx), 18):
                cv2.line(small, (dx, ty), (min(dx + 10,
                                               int(x1 * sx)), ty),
                         (80, 255, 160), 2)
        label = f"{name} {ZONE_LABELS.get(name, '')} {st.status}"
        lx = int(min(max(x0 * sx - 6, 4), VIDEO_W - 330))
        ly = int(max(y0 * sy - 30, 4))
        cv2.rectangle(small, (lx, ly),
                      (lx + 16 + 9 * len(label), ly + 26),
                      (20, 20, 20), -1)
        cv2.putText(small, label, (lx + 6, ly + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    canvas[:VIDEO_H, :VIDEO_W] = small
    px = VIDEO_W + 14
    cv2.putText(canvas, "GREENHOUSE GROWTH", (px, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)
    cv2.putText(canvas, f"t = {t:5.1f} s", (px, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
    y = 92
    flagged = 0
    for name in zones:
        st = states[name]
        if st.status in ("STALLED", "YELLOWING"):
            flagged += 1
        col = STATUS_COLOURS.get(st.status, (200, 200, 200))
        cv2.putText(canvas,
                    f"{name} {ZONE_LABELS.get(name, '')}  "
                    f"{st.status}",
                    (px, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        green, yellow, _ = st.ema or (0.0, 0.0, 0.0)
        cv2.putText(canvas,
                    f"green {green:.1f}%  yellow {yellow:.1f}%",
                    (px, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (220, 220, 220), 1)
        cv2.putText(canvas,
                    f"height {st.height_pct:.0f}%  rate "
                    f"{st.rate(t):+.1f} pts/min",
                    (px, y + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (220, 220, 220), 1)
        w = int(260 * min(green, 80.0) / 80.0)
        cv2.rectangle(canvas, (px, y + 54), (px + 260, y + 64),
                      (70, 70, 70), -1)
        if w > 0:
            cv2.rectangle(canvas, (px, y + 54), (px + w, y + 64),
                          (60, 200, 80), -1)
        # green-cover sparkline
        hist = list(st.history)
        if len(hist) > 1:
            t0, t1 = hist[0][0], max(hist[-1][0], hist[0][0] + 1)
            pts = [(int(px + 260 * (ht - t0) / (t1 - t0)),
                    int(y + 104 - 32 * min(hg, 80.0) / 80.0))
                   for ht, hg in hist[::max(1, len(hist) // 120)]]
            for p1, p2 in zip(pts, pts[1:]):
                cv2.line(canvas, p1, p2, (120, 220, 140), 1)
        cv2.rectangle(canvas, (px, y + 70), (px + 260, y + 106),
                      (80, 80, 80), 1)
        y += 140
    cv2.putText(canvas, f"flagged zones {flagged}/{len(zones)}",
                (px, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (255, 255, 255), 2)
    by = VIDEO_H + 34
    cv2.putText(canvas, title[:95], (16, by),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(canvas, "Visible green change only - not a yield "
                        "estimate or health diagnosis. Fixed "
                        "camera required.",
                (16, by + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    cv2.putText(canvas, "GROWING +3 pts & +5/min | STALLED no "
                        "move in window | YELLOWING yellow >= 8%",
                (16, by + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    cv2.putText(canvas, "Dashed line = canopy top (height proxy). "
                        "Real growth over 30 s reads STEADY - "
                        "use timelapse.",
                (16, by + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    if flagged:
        cv2.rectangle(canvas, (0, 0), (VIDEO_W, 44), (30, 30, 200), -1)
        cv2.putText(canvas, f"CHECK BENCH - {flagged} ZONE(S) "
                            f"STALLED/YELLOWING",
                    (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2)
    return canvas


def pick_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Choose a video",
        filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"),
                   ("All", "*.*")])
    root.destroy()
    return path or None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--source", default=None,
                    help="video path, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--duration", type=float, default=None,
                    help="seconds (default 30 real, 90 simulate)")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--zones", default=DEFAULT_ZONES,
                    help="'A:x0,y0,x1,y1;B:...' in 1280x720 frame")
    ap.add_argument("--baseline-secs", type=float, default=3.0)
    ap.add_argument("--stall-window", type=float, default=None,
                    help="seconds with <1.5 pts move = STALLED "
                         "(default 120 real, 40 simulate; set to "
                         "your timelapse check interval)")
    ap.add_argument("--grow-rate", type=float, default=5.0,
                    help="green-cover points/minute for GROWING")
    ap.add_argument("--yellow-pct", type=float, default=8.0,
                    help="yellow %% of zone for YELLOWING")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()
    zones = parse_zones(args.zones)
    duration = args.duration or (90.0 if args.simulate else 30.0)
    stall_window = args.stall_window or (40.0 if args.simulate
                                         else 120.0)

    cap = None
    title = "Simulation (internal logic check only)"
    if not args.simulate:
        src = args.source
        if src is None or src == "pick":
            src = pick_file()
            if not src:
                print("No file chosen."); return 1
        cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
        if not cap.isOpened():
            print(f"Cannot open source: {src}"); return 1
        title = ("Greenhouse plant growth monitor - "
                 f"{os.path.basename(str(src))}")

    states = {name: ZoneState(rect, args.baseline_secs,
                              stall_window, args.grow_rate,
                              args.yellow_pct)
              for name, rect in zones.items()}
    events = []
    writer = cv2.VideoWriter(args.out,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (WORK_W, CANVAS_H))
    total_frames = int(duration * FPS)
    rounds = loops = 0
    i = -1
    for i in range(total_frames):
        t = i / FPS
        if args.simulate:
            frame = render_sim(t)
        else:
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loops += 1
                    events.append((t, f"video loop {loops} (source "
                                      f"restarted, baselines "
                                      f"relearned)"))
                    for st in states.values():
                        st.reset_baseline(t)
                    ok, frame = cap.read()
                if not ok:
                    break
            frame = cv2.resize(frame, (WORK_W, WORK_H))
        if i % 3 == 0:
            rounds += 1
            signals = zone_signals(frame, zones)
            for name in zones:
                states[name].update(name, signals[name], t,
                                    3.0 / FPS, events)
        canvas = draw_canvas(frame, zones, states, t, title)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Greenhouse Plant Growth Monitor", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    writer.release()
    if cap:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    base = os.path.splitext(args.out)[0]
    with open(base + "_events.log", "w") as f:
        for t, msg in events:
            f.write(f"[{t:7.2f}s] {msg}\n")
    lines = [f"frames written: {i + 1}",
             f"analysis rounds: {rounds}",
             f"video loops: {loops}",
             f"stall window: {stall_window:.0f}s"]
    for name in zones:
        st = states[name]
        green, yellow, _ = st.ema or (0.0, 0.0, 0.0)
        base_green = st.baseline[0] if st.baseline else 0.0
        lines.append(
            f"zone {name} {ZONE_LABELS.get(name, '')}: final "
            f"{st.status} green {green:.1f}% (baseline "
            f"{base_green:.1f}%, change {st.change:+.1f} pts, "
            f"rate {st.rate(i / FPS):+.1f} pts/min) yellow "
            f"{yellow:.1f}% (max {st.max_yellow:.1f}%) height "
            f"proxy {st.height_pct:.0f}%, flags " +
            ", ".join(f"{k} x{v}" for k, v in st.flags.items()) +
            ", time " + ", ".join(
                f"{k} {v:.1f}s"
                for k, v in st.time_in_status.items() if v > 0))
    summary = "\n".join(lines) + "\n"
    with open(base + "_summary.txt", "w") as f:
        f.write(summary)
    print(summary)
    print(f"events: {len(events)} -> {base}_events.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
