"""Interactive capture viewer for a notebook cell.

    ex = Explorer()             # opens the newest dump and follows new ones
    ex.view                     # the visible stretch, as a Capture
    ex.filtered                 # the whole capture after the effects panel, as an array
    ex.add_track("name", y)     # draw an array on the time axis
    ex.add_track("name", y, t, markers=True)  # or one marker per point
    Explorer(on_load=fn)        # fn(ex) runs after each capture loads, e.g. to add its tracks
"""
from __future__ import annotations

import asyncio
import pathlib
from dataclasses import dataclass

import anywidget
import ipywidgets as w
import numpy as np
import plotly.graph_objects as go
import traitlets
from plotly.basedatatypes import BaseFigure
from plotly.basewidget import BaseFigureWidget
from plotly.subplots import make_subplots

from . import dsp
from .capture import DATA_DIR, Capture, get_notes, list_captures, load, set_note
from .pulses import find_edges, fold

ANALYSES = ["Spectrum", "Autocorrelation", "Folded", "Histogram", "Filter response"]
SHOW_SAMPLES_BELOW = 400  # visible samples below which each one gets its own dot
MIN_SAMPLES = 32

# Chart colors. The background is transparent and the ink neutral, so plots read on light and dark
# notebook themes. The series order is colorblind-checked, so keep it in this order.
SERIES = ["#3280de", "#e4602c", "#19a674"]
INK = "#6f6e69"
GRID = "rgba(128,128,128,0.18)"
AXIS = "rgba(128,128,128,0.45)"
MUTED = "rgba(128,128,128,0.65)"
WARNING = "#d03b3b"
SEQUENTIAL = [[0.0, "rgba(50,128,222,0.0)"], [0.35, "rgba(50,128,222,0.18)"], [0.6, "rgba(50,128,222,0.5)"],
              [0.85, "rgba(40,106,191,0.85)"], [1.0, "rgba(24,79,149,1.0)"]]
PLOT_CONFIG = dict(scrollZoom=True, displaylogo=False, responsive=True,
                   modeBarButtonsToRemove=["select2d", "lasso2d", "autoScale2d"])

_active: "Explorer | None" = None


@dataclass
class _Track:
    t: np.ndarray
    y: np.ndarray
    lane: str
    top: bool
    markers: bool = False   # one marker per point instead of a line
    color: str | None = None
    dash: str | None = None
    width: float = 1.1
    exact: bool = False     # draw every point (NaN = gap) instead of a min/max-decimated line
    text: np.ndarray | None = None  # hover text per point


def _remove_overlapping_props(input_data, delta_data, prop_path=()):
    """plotly's BaseFigureWidget helper of the same name, fixed for NumPy arrays.

    When the browser sends a FigureWidget its computed defaults, plotly 7.1 checks `if not value`
    on each property it recursed into. On a property set from a NumPy array (x, y, z, customdata)
    that check raises "truth value of an array is ambiguous". Here only dicts and lists are
    tested for emptiness, and arrays are left in place.
    """
    removed = []
    if isinstance(input_data, dict) and isinstance(delta_data, dict):
        for p, delta_val in delta_data.items():
            if p not in input_data or p == "uid":
                continue
            if isinstance(delta_val, dict) or BaseFigure._is_dict_list(delta_val):
                input_val = input_data[p]
                if isinstance(input_val, (dict, list)):
                    removed.extend(_remove_overlapping_props(input_val, delta_val, prop_path + (p,)))
                    if not input_val:
                        input_data.pop(p)
                        removed.append(prop_path + (p,))
            else:
                input_data.pop(p)
                removed.append(prop_path + (p,))
    elif isinstance(input_data, list) and isinstance(delta_data, list):
        for i, (input_val, delta_val) in enumerate(zip(input_data, delta_data)):
            if isinstance(input_val, (dict, list)) and (isinstance(delta_val, dict) or BaseFigure._is_dict_list(delta_val)):
                removed.extend(_remove_overlapping_props(input_val, delta_val, prop_path + (i,)))
    return removed


BaseFigureWidget._remove_overlapping_props = staticmethod(_remove_overlapping_props)


def _layout(**extra) -> dict:
    layout = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", autosize=True, showlegend=False,
                  font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif", size=12, color=INK),
                  hovermode="closest", hoverlabel=dict(font_size=12))
    layout.update(extra)
    return layout


def _axis(**extra) -> dict:
    return dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", **extra)


def _line(x, y, name, color=SERIES[0], width=1.25, hover=None, customdata=None):
    return go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, width=width), hovertemplate=hover,
                      customdata=customdata)


class _ResizeNudge(anywidget.AnyWidget):
    """Tells Plotly to re-measure once the output cell has a size, otherwise it stays 700 px wide."""

    _esm = """
    export default {
      render({ model, el }) {
        el.style.display = "none";
        const fire = () => window.dispatchEvent(new Event("resize"));
        const burst = () => [50, 300, 900, 2000].forEach((ms) => setTimeout(fire, ms));
        model.on("change:tick", burst);
        burst();
        const host = el.closest(".jp-OutputArea-output, .cell-output-ipywidget-background") || document.body;
        if (window.ResizeObserver) {
          let last = 0;
          const observer = new ResizeObserver((entries) => {
            const width = entries[0].contentRect.width;
            if (Math.abs(width - last) > 2) {
              last = width;
              fire();
            }
          });
          observer.observe(host);
          return () => observer.disconnect();
        }
      },
    };
    """
    tick = traitlets.Int(0).tag(sync=True)


class Explorer:
    """Waveform, spectrogram and speed on one time axis, with panels that describe what is visible.

    Args:
        which: capture to open, as in capture.load().
        follow: load each new dump as soon as rse_dump saves it.
        ppr: pulses per revolution.
        min_swing: smallest swing in counts that counts as a pulse.
        on_load: function called as on_load(explorer) after each capture loads, from the dropdown
            or from following. Tracks it adds are drawn once, together with the new capture.
    """

    def __init__(self, which="latest", *, follow=True, ppr=1, min_swing=100.0, data_dir=None, on_load=None):
        global _active
        if _active is not None:
            _active.stop()
        _active = self
        self.data_dir = pathlib.Path(data_dir) if data_dir else DATA_DIR
        self.ppr = ppr
        self.min_swing = float(min_swing)
        self.cap: Capture | None = None
        self.tracks: dict[str, _Track] = {}
        self.lane_ranges: dict[str, tuple[float, float]] = {}  # lane -> fixed y range; kept across captures
        self._range = (0.0, 1.0)
        self._edges = None
        self._coarse = None
        self._filtered = None
        self._fig = None
        self._afig = None
        self._akey = None
        self._busy = False
        self._follow_task = None
        self._on_load = on_load
        self._in_hook = False  # while on_load runs, add_track defers drawing to the load
        self._lanes = None

        self._build_widgets()
        self._nudge = _ResizeNudge()
        self.root = w.VBox([self.w_header, self.w_status, self.w_transport, self.w_tracks_box, self.w_readout,
                            self.w_lower, self._nudge], layout=w.Layout(width="100%"))

        files = list_captures(self.data_dir)
        self._known = files[0].name if files else None
        self._fill_files(files)
        try:
            self._open_first(which, files)
        except FileNotFoundError as exc:
            self.w_status.value = f"<b>{exc}</b>"
        self.w_follow.value = bool(follow)

    def _open_first(self, which, files):
        """Open `which`. For "latest", skip newer dumps that are too short to show."""
        if which != "latest":
            self._load(load(which, self.data_dir))
            return
        skipped = []
        for f in files:
            cap = load(f, self.data_dir)
            if cap.n >= MIN_SAMPLES:
                self._load(cap)
                break
            skipped.append(cap.name)
        else:
            self.w_status.value = f"<b>No dump in {self.data_dir} has enough samples to show.</b>"
            return
        if skipped:
            self.w_status.value += (f" &nbsp;|&nbsp; <span style='color:{WARNING}'>skipped {len(skipped)} newer empty "
                                    f"dump(s): {', '.join(skipped)}</span>")

    def _ipython_display_(self):
        from IPython.display import display

        display(self.root)

    # ---- use from other cells ---------------------------------------------------------------
    @property
    def view(self) -> Capture:
        """The part of the capture currently visible."""
        return self.cap.slice(*self._range)

    @property
    def filtered(self):
        """The whole capture after the effects panel, or the plain signal if no effect is on."""
        return self._filtered if self._filtered is not None else self.cap.x

    def add_track(self, name, y, t=None, lane=None, top=False, *, markers=False, color=None, dash=None,
                  width=1.1, exact=False, text=None):
        """Draw an array on the time axis. Each track gets its own lane unless it names a `lane`;
        tracks that name the same lane share it, each in its own color. A lane with any `top`
        track sits directly under the waveform, above the spectrogram and rpm lanes. Tracks
        clear when a new capture loads.

        markers: draw each point as a marker (never decimated) instead of a line.
        color, dash, width: line or marker style; color defaults to the lane's next series color.
        exact: draw a line through every point, with NaN as a gap, instead of decimating it.
            For sparse lines such as one segment per result. t must not decrease.
        text: hover text, one string per point.
        """
        y = np.asarray(y, dtype=float)
        t = self.cap.t if t is None else np.asarray(t, dtype=float)
        if len(t) != len(y):
            raise ValueError(f"t has {len(t)} points and y has {len(y)}")
        if text is not None and len(text) != len(y):
            raise ValueError(f"text has {len(text)} entries and y has {len(y)}")
        self.tracks[name] = _Track(t, y, lane or name, top, markers, color, dash, width, exact,
                                   None if text is None else np.asarray(text, dtype=object))
        if not self._in_hook:
            self._rebuild()

    def set_lane_range(self, lane, lo, hi):
        """Fix a lane's y axis to lo..hi. It can be zoomed in, but not zoomed or panned past lo..hi.
        `lane` is the name given to add_track (its `lane`, or the track's name). Kept when a new
        capture loads; pass lo = hi = None to go back to automatic."""
        if lo is None:
            self.lane_ranges.pop(lane, None)
        else:
            self.lane_ranges[lane] = (float(lo), float(hi))
        self._lanes = None  # the axis limits are set when the figure is built
        if not self._in_hook:
            self._rebuild()

    def clear_tracks(self):
        self.tracks.clear()
        self._rebuild()

    def stop(self):
        """Stop watching for new dumps."""
        self.w_follow.value = False

    # ---- widgets ----------------------------------------------------------------------------
    def _build_widgets(self):
        label = dict(description_width="initial")

        self.w_file = w.Dropdown(description="Capture", layout=w.Layout(width="500px"), style=label)
        self.w_follow = w.ToggleButton(description="Follow new dumps", icon="refresh", layout=w.Layout(width="170px"),
                                       tooltip="Load each new dump as soon as rse_dump saves it")
        self.w_note = w.Text(placeholder="Note for this capture", continuous_update=False,
                             layout=w.Layout(flex="1 1 auto", min_width="200px"))
        self.w_header = w.HBox([self.w_file, self.w_follow, self.w_note], layout=w.Layout(flex_flow="row wrap"))
        self.w_status = w.HTML(layout=w.Layout(margin="4px 0 4px 2px"))

        check = lambda text, value, width: w.Checkbox(value=value, description=text, indent=False, layout=w.Layout(width=width))
        self.w_show_spec = check("Spectrogram", True, "110px")
        self.w_show_rpm = check("Speed", True, "76px")
        self.w_show_marks = check("Pulses", True, "76px")
        self.w_autoy = check("Fit Y to view", True, "110px")
        self.w_fmax = w.Dropdown(description="Frequency limit", value=200, style=label, layout=w.Layout(width="210px", margin="0 0 0 12px"),
                                 options=[("50 Hz", 50), ("200 Hz", 200), ("500 Hz", 500), ("1 kHz", 1000), ("Nyquist", 0)])
        self.w_transport = w.HBox([
            self._button("Fit", "Show the whole capture", self._zoom_fit, "54px"),
            self._button("Zoom in", "Zoom in", lambda: self._zoom(0.5), "76px"),
            self._button("Zoom out", "Zoom out", lambda: self._zoom(2.0), "80px"),
            self._button("Back", "Move earlier", lambda: self._pan(-0.5), "60px"),
            self._button("Forward", "Move later", lambda: self._pan(0.5), "76px"),
            self._button("3 revs", "Zoom to three revolutions", self._zoom_revs, "64px"),
            w.HBox([self.w_show_spec, self.w_show_rpm, self.w_show_marks, self.w_autoy], layout=w.Layout(margin="0 0 0 12px")),
            self.w_fmax,
        ], layout=w.Layout(flex_flow="row wrap", align_items="center"))
        self.w_tracks_box = w.VBox(layout=w.Layout(width="100%"))
        self.w_readout = w.HTML(layout=w.Layout(margin="0 0 4px 2px"))

        self.w_mode = w.ToggleButtons(options=ANALYSES, value="Spectrum", style={"button_width": "116px"})
        self.w_window = w.Dropdown(description="Window", options=list(dsp.WINDOWS), value="hann", style=label, layout=w.Layout(width="170px"))
        self.w_pad = w.Dropdown(description="Zero-pad to", options=[("off", 0), ("4k", 4096), ("16k", 16384), ("64k", 65536)], value=4096,
                                style=label, layout=w.Layout(width="170px"))
        self.w_avg = w.Dropdown(description="Average", options=[("off", 1), ("4", 4), ("16", 16), ("64", 64)], value=1, style=label,
                                layout=w.Layout(width="130px"))
        self.w_comb = check("Rotation harmonics", True, "160px")
        self.w_acontrols = w.HBox([self.w_window, self.w_pad, self.w_avg, self.w_comb],
                                  layout=w.Layout(flex_flow="row wrap", align_items="center"))
        self.w_afig_box = w.VBox(layout=w.Layout(width="100%"))
        self.w_ainfo = w.HTML(layout=w.Layout(margin="2px 0 0 4px"))
        analysis = w.VBox([self.w_mode, self.w_acontrols, self.w_afig_box, self.w_ainfo], layout=w.Layout(flex="2 1 520px", min_width="420px"))

        slider = lambda text, value, lo, hi: w.FloatLogSlider(value=value, base=10, min=np.log10(lo), max=np.log10(hi), step=0.01, description=text,
                                                              readout_format=".3g", continuous_update=False, style=label, layout=w.Layout(width="290px"))
        self.w_realtime = w.ToggleButtons(options=[("Real-time", True), ("Offline", False)], value=True, style={"button_width": "90px"},
                                          tooltips=["Causal filtering, as firmware would run it", "Zero-phase filtering, which needs the whole recording"])
        self.w_lp_on = check("Low-pass", False, "100px")
        self.w_lp_fc = slider("Cutoff (Hz)", 200.0, 1.0, 2400.0)
        self.w_lp_order = w.Dropdown(description="Order", options=[1, 2, 4, 8], value=2, layout=w.Layout(width="130px"), style=label)
        self.w_hp_on = check("High-pass", False, "100px")
        self.w_hp_fc = slider("Cutoff (Hz)", 1.0, 0.1, 500.0)
        self.w_notch_on = check("Notch", False, "100px")
        self.w_notch_f = slider("Center (Hz)", 1000.0, 1.0, 2400.0)
        self.w_ma_on = check("Moving average", False, "130px")
        self.w_ma_n = w.IntSlider(value=25, min=2, max=2000, description="Length (samples)", continuous_update=False, style=label,
                                  layout=w.Layout(width="290px"))
        self.w_finfo = w.HTML(layout=w.Layout(margin="6px 0 0 2px"))
        effects = w.VBox([w.HTML("<b>Effects</b>"), self.w_realtime, w.HBox([self.w_lp_on, self.w_lp_order]), self.w_lp_fc, self.w_hp_on, self.w_hp_fc,
                          self.w_notch_on, self.w_notch_f, self.w_ma_on, self.w_ma_n, self.w_finfo],
                         layout=w.Layout(flex="1 1 300px", min_width="300px", padding="0 0 0 16px"))
        self.w_lower = w.HBox([analysis, effects], layout=w.Layout(flex_flow="row wrap", width="100%"))

        self.w_file.observe(self._on_file, names="value")
        self.w_follow.observe(lambda c: self._set_follow(c["new"]), names="value")
        self.w_note.observe(self._on_note, names="value")
        for widget in (self.w_show_spec, self.w_show_rpm, self.w_show_marks):
            widget.observe(lambda c: self._rebuild(), names="value")
        self.w_autoy.observe(lambda c: self._render_view(), names="value")
        self.w_fmax.observe(lambda c: self._refresh(), names="value")
        for widget in (self.w_mode, self.w_window, self.w_pad, self.w_avg, self.w_comb):
            widget.observe(lambda c: self._render_analysis(), names="value")
        for widget in (self.w_realtime, self.w_lp_on, self.w_lp_fc, self.w_lp_order, self.w_hp_on, self.w_hp_fc,
                       self.w_notch_on, self.w_notch_f, self.w_ma_on, self.w_ma_n):
            widget.observe(lambda c: self._on_effects(), names="value")

    @staticmethod
    def _button(text, tip, fn, width):
        b = w.Button(description=text, tooltip=tip, layout=w.Layout(width=width))
        b.on_click(lambda _: fn())
        return b

    # ---- loading ----------------------------------------------------------------------------
    def _fill_files(self, files):
        """List each dump as "name - note" and keep the current capture selected."""
        notes = get_notes(self.data_dir)
        self._busy = True  # setting options selects the first entry, which must not trigger a load
        def label(f):
            text = f"{f.stem} - {notes[f.stem]}" if f.stem in notes else f.stem
            return text + " (empty)" if f.stat().st_size < 200 else text  # a CSV with only its header line

        self.w_file.options = [(label(f), f.stem) for f in files]
        if self.cap is not None and self.cap.name in (f.stem for f in files):
            self.w_file.value = self.cap.name
        self._busy = False

    def _load(self, cap: Capture):
        if cap.n < MIN_SAMPLES:
            msg = f"<b>{cap.name} has only {cap.n} samples, too few to show.</b>"
            if self.cap is not None:  # keep the dropdown on what is actually drawn
                self._busy = True
                self.w_file.value = self.cap.name
                self._busy = False
                msg += f" Still showing {self.cap.name}."
            self.w_status.value = msg
            return
        self.cap = cap
        self._range = (float(cap.t[0]), float(cap.t[-1]))
        self._edges = find_edges(cap, min_swing=self.min_swing)
        self._coarse = dsp.minmax_decimate(cap.t, cap.x, 300)
        self.tracks.clear()
        self._busy = True
        if cap.name in (name for _, name in self.w_file.options):
            self.w_file.value = cap.name
        self.w_note.value = get_notes(self.data_dir).get(cap.name, "")
        self._busy = False
        self._apply_effects()
        self._update_status()
        if self._on_load is not None:
            self._in_hook = True
            try:
                self._on_load(self)
            except Exception as exc:  # a broken hook must not leave the capture undrawn
                self.w_status.value += f" &nbsp;|&nbsp; <span style='color:{WARNING}'><b>on_load failed:</b> {exc}</span>"
            finally:
                self._in_hook = False
        self._rebuild()

    def _on_file(self, change):
        if not self._busy and change["new"]:
            self._load(load(change["new"], self.data_dir))

    def _on_note(self, change):
        if self.cap is not None and not self._busy:
            set_note(self.cap.name, change["new"], self.data_dir)
            self._fill_files(list_captures(self.data_dir))

    def _set_follow(self, on):
        if on and self._follow_task is None:
            try:
                self._follow_task = asyncio.ensure_future(self._follow_loop())
            except RuntimeError:  # no event loop, as in a plain script
                pass
        elif not on and self._follow_task is not None:
            self._follow_task.cancel()
            self._follow_task = None

    async def _follow_loop(self):
        while True:
            await asyncio.sleep(1.0)
            try:
                self._check_for_new()
            except Exception as exc:  # one bad file must not kill the watcher
                self.w_status.value = f"<b>Could not load the newest dump:</b> {exc}"

    def _check_for_new(self):
        files = list_captures(self.data_dir)
        if not files or files[0].name == self._known:
            return
        self._known = files[0].name
        self._fill_files(files)
        self._load(load(files[0], self.data_dir))

    def _update_status(self):
        cap, edges, meta = self.cap, self._edges, self.cap.meta
        chips = [f"<b>{cap.duration:.2f} s</b> at {cap.fs:.1f} Hz", f"{cap.n:,} samples", f"{cap.x.min():.0f} to {cap.x.max():.0f} counts"]
        if len(edges.times) >= 2:
            rpm = 60 / np.median(edges.periods) / self.ppr
            spread = 100 * edges.periods.std() / edges.periods.mean()
            chips.append(f"<b>{rpm:.1f} rpm</b> median, {len(edges.times)} pulses, period spread {spread:.2f}%")
        else:
            chips.append(f"no pulses (swing {edges.swing:.0f} counts, minimum {self.min_swing:.0f})")
        for key, text in (("overflows", "overflows: data was lost"), ("invalid", "invalid samples")):
            if meta.get(key):
                chips.append(f"<span style='color:{WARNING}'><b>&#9888; {meta[key]} {text}</b></span>")
        self.w_status.value = " &nbsp;|&nbsp; ".join(chips)

    # ---- effects ----------------------------------------------------------------------------
    def _make_filter(self):
        fs = self.cap.fs
        nyquist = fs / 2 * 0.98
        stages = []
        if self.w_hp_on.value:
            stages.append(dsp.highpass(min(self.w_hp_fc.value, nyquist), fs))
        if self.w_lp_on.value:
            stages.append(dsp.lowpass(min(self.w_lp_fc.value, nyquist), fs, order=self.w_lp_order.value))
        if self.w_notch_on.value:
            stages.append(dsp.notch(min(self.w_notch_f.value, nyquist), fs))
        if self.w_ma_on.value:
            stages.append(dsp.moving_average(min(self.w_ma_n.value, self.cap.n // 4), fs))
        if not stages:
            return None
        chain = stages[0]
        for stage in stages[1:]:
            chain = chain * stage
        return chain

    def _apply_effects(self):
        flt = self._make_filter()
        if flt is None:
            self._filtered = None
            self.w_finfo.value = ""
        elif self.w_realtime.value:
            self._filtered = flt.apply(self.cap.x)
            self.w_finfo.value = self._delay_text(flt)
        else:
            self._filtered = flt.apply_zero_phase(self.cap.x)
            self.w_finfo.value = "Delay: none (zero-phase)"

    def _delay_text(self, flt):
        if len(self._edges.times) < 2:
            return f"Delay at 1 Hz: <b>{flt.lag_deg_at(1.0) / 360 * 1e3:.2f} ms</b>"
        f0 = 1 / np.median(self._edges.periods)
        lag = flt.lag_deg_at(f0)
        return f"Delay at {f0:.3g} Hz: <b>{lag / 360 / f0 * 1e3:.2f} ms = {lag:.1f}&deg;</b> at {60 * f0 / self.ppr:.0f} rpm"

    def _on_effects(self):
        if self.cap is not None:
            self._apply_effects()
            self._refresh()

    def _refresh(self):
        self._render_view()
        self._render_analysis()

    # ---- the tracks figure ------------------------------------------------------------------
    def _rebuild(self):
        """Redraw the tracks figure. A new figure is built only when the set of lanes changes;
        otherwise the open one gets the new data, which is much faster to switch captures."""
        if self.cap is None:
            return
        members = {}  # lane -> names of the tracks drawn in it, in the order they were added
        top_lanes = set()
        for name, tr in self.tracks.items():
            members.setdefault(tr.lane, []).append(name)
            if tr.top:
                top_lanes.add(tr.lane)
        lanes = ["wave"] + [f"track:{lane}" for lane in members if lane in top_lanes]
        if self.w_show_spec.value:
            lanes.append("spec")
        if self.w_show_rpm.value and len(self._edges.times) >= 2:
            lanes.append("rpm")
        lanes += [f"track:{lane}" for lane in members if lane not in top_lanes]
        key = (lanes, [(n, tr.markers, tr.color, tr.dash, tr.width) for n, tr in self.tracks.items()])
        if key == self._lanes and isinstance(self._fig, BaseFigureWidget):
            self._reuse_figure(lanes)
            return
        # A lane shared by several tracks gets more room for its title and its overlapping traces.
        heights = [{"wave": 3.0, "spec": 2.2}.get(lane, 1.1 + 0.35 * max(0, len(members.get(lane.removeprefix("track:"), [])) - 2))
                   for lane in lanes]
        row_of = {lane: i + 1 for i, lane in enumerate(lanes)}
        titles = {"wave": "counts", "spec": "Hz", "rpm": "rpm"}
        color_of = {}
        for lane, names in members.items():
            k = 0
            for name in names:
                if self.tracks[name].color:
                    color_of[name] = self.tracks[name].color
                else:
                    color_of[name] = SERIES[k % len(SERIES)]
                    k += 1
            if len(names) > 1:  # a shared lane's title names each track in its color
                titles[f"track:{lane}"] = "<br>".join(f"<span style='color:{color_of[n]}'>{n}</span>" for n in names)

        fig = make_subplots(rows=len(lanes), cols=1, shared_xaxes=True, vertical_spacing=0.022, row_heights=heights)
        self._trace = {}
        self._n_lanes = len(lanes)
        self._lanes = key

        def add(key, trace, lane):
            fig.add_trace(trace, row=row_of[lane], col=1)
            self._trace[key] = len(fig.data) - 1

        add("wave", go.Scatter(x=[], y=[], mode="lines", line=dict(color=SERIES[0], width=1),
                               hovertemplate="%{x:.4f} s<br>%{y:.0f} counts<extra></extra>"), "wave")
        add("filtered", go.Scatter(x=[], y=[], mode="lines", line=dict(color=SERIES[1], width=1.25), visible=False,
                                   hovertemplate="%{x:.4f} s<br>%{y:.1f}<extra>after effects</extra>"), "wave")
        add("pulses", go.Scatter(x=[], y=[], mode="markers", visible=False, hovertemplate="pulse at %{x:.4f} s<extra></extra>",
                                 marker=dict(color=SERIES[2], size=8, symbol="triangle-down", line=dict(width=1, color="white"))), "wave")
        if "spec" in lanes:
            add("spec", go.Heatmap(x=[], y=[], z=[], colorscale=SEQUENTIAL, showscale=False,
                                   hovertemplate="%{x:.3f} s, %{y:.1f} Hz<br>%{z:.0f} dB<extra></extra>"), "spec")
        if "rpm" in lanes:
            ts, rpm = self._edges.rpm(self.ppr)
            add("rpm", go.Scatter(x=ts, y=rpm, mode="lines+markers", line=dict(color=SERIES[0], width=1.25), marker=dict(size=4),
                                  hovertemplate="%{x:.3f} s<br>%{y:.1f} rpm<extra></extra>"), "rpm")
        for name, tr in self.tracks.items():
            hover = f"{name}<br>%{{x:.4f}} s<br>%{{y:.3f}}" + ("<br>%{text}" if tr.text is not None else "") + "<extra></extra>"
            if tr.markers:
                trace = go.Scatter(x=[], y=[], mode="markers", hovertemplate=hover,
                                   marker=dict(color=color_of[name], size=7, line=dict(width=1, color="white")))
            else:
                trace = go.Scatter(x=[], y=[], mode="lines", hovertemplate=hover, connectgaps=False,
                                   line=dict(color=color_of[name], width=tr.width, dash=tr.dash))
            add(f"track:{name}", trace, f"track:{tr.lane}")

        fig.update_layout(_layout(height=int(sum(heights) * 96) + 50, dragmode="zoom", margin=dict(l=66, r=18, t=8, b=34)))
        fig.update_xaxes(_axis(showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1, spikecolor=AXIS,
                               spikedash="solid", range=list(self._range)))
        fig.update_yaxes(_axis())
        for lane, row in row_of.items():
            fig.update_yaxes(title_text=titles.get(lane, lane.removeprefix("track:")), title_font_size=11, row=row, col=1)
        fig.update_xaxes(title_text="time (s)", title_font_size=11, row=len(lanes), col=1)
        for lane, row in row_of.items():
            fixed = self.lane_ranges.get(lane.removeprefix("track:"))
            if fixed and lane.startswith("track:"):
                fig.update_yaxes(range=list(fixed), autorange=False, minallowed=fixed[0], maxallowed=fixed[1], row=row, col=1)

        # Fill the plain figure first and only then wrap it. A FigureWidget that receives updates
        # before its browser view exists fails to draw.
        self._fig = fig
        self._render_view()
        widget = go.FigureWidget(fig)
        widget._config = dict(PLOT_CONFIG, doubleClick="reset")
        self._fig = widget
        for i in range(len(lanes)):
            widget.layout["xaxis" if i == 0 else f"xaxis{i + 1}"].on_change(self._on_xrange, "range")
        self.w_tracks_box.children = (widget,)
        self._render_analysis()
        self._nudge.tick += 1

    def _reuse_figure(self, lanes):
        fig = self._fig
        with fig.batch_update():
            if "rpm" in lanes:
                ts, rpm = self._edges.rpm(self.ppr)
                fig.data[self._trace["rpm"]].x, fig.data[self._trace["rpm"]].y = ts, rpm
            for i in range(1, len(lanes)):  # undo any y zoom from the previous capture
                fixed = self.lane_ranges.get(lanes[i].removeprefix("track:")) if lanes[i].startswith("track:") else None
                if fixed:
                    fig.layout[f"yaxis{i + 1}"].range = list(fixed)
                else:
                    fig.layout[f"yaxis{i + 1}"].autorange = True
        self._render_view()
        self._render_analysis()

    def _on_xrange(self, layout, new_range):
        if self._busy or new_range is None or self.cap is None:
            return
        t0, t1 = float(new_range[0]), float(new_range[1])
        if abs(t0 - self._range[0]) < 1e-6 and abs(t1 - self._range[1]) < 1e-6:
            return
        self._range = self._clamp(t0, t1)
        self._render_view(set_axis=False)
        self._render_analysis()

    def _clamp(self, t0, t1):
        lo, hi = float(self.cap.t[0]), float(self.cap.t[-1])
        min_span = 20 / self.cap.fs
        if t1 - t0 < min_span:
            mid = (t0 + t1) / 2
            t0, t1 = mid - min_span / 2, mid + min_span / 2
        return max(lo, t0), min(hi, t1)

    # ---- moving around ----------------------------------------------------------------------
    def _goto(self, t0, t1):
        if self.cap is not None:
            self._range = self._clamp(t0, t1)
            self._refresh()

    def _zoom_fit(self):
        if self.cap is not None:
            self._goto(self.cap.t[0], self.cap.t[-1])

    def _zoom(self, factor):
        mid, half = sum(self._range) / 2, (self._range[1] - self._range[0]) / 2 * factor
        self._goto(mid - half, mid + half)

    def _pan(self, fraction):
        if self.cap is None:
            return
        t0, t1 = self._range
        shift = (t1 - t0) * fraction
        shift = max(shift, float(self.cap.t[0]) - t0)
        shift = min(shift, float(self.cap.t[-1]) - t1)
        self._goto(t0 + shift, t1 + shift)

    def _zoom_revs(self):
        if self.cap is not None and len(self._edges.times) >= 2:
            mid = sum(self._range) / 2
            half = 1.5 * np.median(self._edges.periods)
            self._goto(mid - half, mid + half)

    # ---- drawing the current view -----------------------------------------------------------
    def _render_view(self, set_axis=True):
        if self._fig is None or self.cap is None:
            return
        cap, fig = self.cap, self._fig
        t0, t1 = self._range
        i0, i1 = np.searchsorted(cap.t, t0), np.searchsorted(cap.t, t1, side="right")
        i1 = max(i1, i0 + 2)
        t_in, x_in = dsp.minmax_decimate(cap.t[i0:i1], cap.x[i0:i1], 1100)
        # Coarse points outside the view keep something on screen during a drag.
        ct, cx = self._coarse
        left, right = ct < t0, ct > t1
        lo, hi = float(x_in.min()), float(x_in.max())
        with fig.batch_update():
            wave = fig.data[self._trace["wave"]]
            wave.x = np.concatenate([ct[left], t_in, ct[right]])
            wave.y = np.concatenate([cx[left], x_in, cx[right]])
            wave.mode = "lines+markers" if i1 - i0 <= SHOW_SAMPLES_BELOW else "lines"
            wave.marker = dict(size=5, color=MUTED if self._filtered is not None else SERIES[0])
            wave.line.color = MUTED if self._filtered is not None else SERIES[0]

            # Values set inside batch_update read back as the old ones, so keep them in locals.
            filtered = fig.data[self._trace["filtered"]]
            filtered.visible = self._filtered is not None
            if self._filtered is not None:
                ft, fx = dsp.minmax_decimate(cap.t[i0:i1], self._filtered[i0:i1], 1100)
                filtered.x, filtered.y = ft, fx
                lo, hi = min(lo, float(fx.min())), max(hi, float(fx.max()))

            pulses = fig.data[self._trace["pulses"]]
            times = self._edges.times[(self._edges.times >= t0) & (self._edges.times <= t1)]
            show_pulses = bool(self.w_show_marks.value and len(times))
            pulses.visible = show_pulses
            if show_pulses:
                pulses.x, pulses.y = times, np.full(len(times), hi + 0.04 * max(hi - lo, 1))

            if self.w_autoy.value:
                pad = 0.1 * max(hi - lo, 2.0)
                fig.layout.yaxis.update(range=[lo - pad, hi + pad], autorange=False)
            else:
                fig.layout.yaxis.autorange = True

            if "spec" in self._trace:
                self._render_spectrogram(i0, i1)

            for name, tr in self.tracks.items():
                j0, j1 = np.searchsorted(tr.t, [t0, t1])
                track = fig.data[self._trace[f"track:{name}"]]
                if tr.markers or tr.exact:
                    # One point before and after the view, so a segment crossing the edge still shows.
                    j0, j1 = max(j0 - 1, 0), min(j1 + 1, len(tr.t))
                    tx, ty = tr.t[j0:j1], tr.y[j0:j1]
                else:
                    tx, ty = dsp.minmax_decimate(tr.t[j0:j1], tr.y[j0:j1], 800)
                # Plain lists with None for gaps: FigureWidget raises on NumPy arrays that hold NaN
                track.x, track.y = tx.tolist(), np.where(np.isnan(ty), None, ty).tolist()
                if tr.text is not None and (tr.markers or tr.exact):
                    track.text = tr.text[j0:j1].tolist()

            if set_axis:
                self._busy = True
                for i in range(self._n_lanes):
                    fig.layout["xaxis" if i == 0 else f"xaxis{i + 1}"].range = [t0, t1]
                self._busy = False
        self.w_readout.value = f"View {t0:.3f} to {t1:.3f} s, {i1 - i0:,} samples"

    def _render_spectrogram(self, i0, i1):
        x = self.cap.x[i0:i1]
        if len(x) < MIN_SAMPLES:
            return
        # About 40 windows across the view, at any zoom.
        nfft = int(np.clip(2 ** np.round(np.log2(max(len(x) / 40, 64))), 64, 4096))
        ts, f, s = dsp.spectrogram(x, self.cap.fs, nfft=nfft, max_cols=420)
        keep = f <= (self.w_fmax.value or self.cap.fs / 2)
        top = float(np.percentile(s[keep], 99.7)) if keep.any() else 0.0
        spec = self._fig.data[self._trace["spec"]]
        spec.x, spec.y, spec.z = ts + self.cap.t[i0], f[keep], s[keep].astype(np.float32)
        spec.zmin, spec.zmax = top - 50, top

    # ---- the analysis panel -----------------------------------------------------------------
    def _render_analysis(self):
        if self.cap is None:
            return
        i0, i1 = np.searchsorted(self.cap.t, self._range[0]), np.searchsorted(self.cap.t, self._range[1], side="right")
        i1 = max(i1, i0 + 8)
        mode = self.w_mode.value
        self.w_acontrols.layout.display = "flex" if mode == "Spectrum" else "none"
        build = {"Spectrum": self._a_spectrum, "Autocorrelation": self._a_autocorr, "Folded": self._a_fold,
                 "Histogram": self._a_hist, "Filter response": self._a_filter}[mode]
        traces, layout, info, rows = build(i0, i1)
        self.w_ainfo.value = info

        base = _layout(height=300, margin=dict(l=62, r=18, t=10, b=40), legend=dict(orientation="h", y=1.08, x=0, yanchor="bottom"))
        base.update(layout)
        key = (mode, len(traces))
        if key == self._akey:
            with self._afig.batch_update():
                for old, new in zip(self._afig.data, traces):
                    old.x, old.y, old.name = new.x, new.y, new.name
                    if new.customdata is not None:
                        old.customdata = new.customdata
                self._afig.layout.update(base)
            return
        if rows:
            fig = make_subplots(rows=max(rows), cols=1, shared_xaxes=True, vertical_spacing=0.08)
            for trace, row in zip(traces, rows):
                fig.add_trace(trace, row=row, col=1)
        else:
            fig = go.Figure(data=traces)
        fig.update_layout(base)
        fig.update_xaxes(_axis())
        fig.update_yaxes(_axis())
        widget = go.FigureWidget(fig)
        widget._config = PLOT_CONFIG
        self._afig, self._akey = widget, key
        self.w_afig_box.children = (widget,)
        self._nudge.tick += 1

    def _a_spectrum(self, i0, i1):
        cap = self.cap
        x = cap.x[i0:i1]
        avg = self.w_avg.value
        window = self.w_window.value
        nfft = max(self.w_pad.value, len(x)) if avg == 1 else None
        f, a = dsp.spectrum(x, cap.fs, window=window, nfft=nfft, segments=avg)
        fmax = self.w_fmax.value or cap.fs / 2
        keep = f <= fmax
        hover = "%{x:.2f} Hz (%{customdata:.0f} rpm)<br>%{y:.1f} dB<extra></extra>"
        traces = [_line(f[keep], dsp.db(a[keep]), "signal", hover=hover, customdata=f[keep] * 60)]
        if self._filtered is not None:
            _, b = dsp.spectrum(self._filtered[i0:i1], cap.fs, window=window, nfft=nfft, segments=avg)
            traces.append(_line(f[keep], dsp.db(b[keep]), "after effects", SERIES[1], hover=hover, customdata=f[keep] * 60))
        floor, peak = float(np.percentile(dsp.db(a[keep]), 5)) - 6, float(dsp.db(a[keep]).max()) + 6

        seconds = len(x) / cap.fs if avg == 1 else 2 * len(x) / (avg + 1) / cap.fs
        info = [f"Resolution {1 / seconds:.3g} Hz"]
        comb_x, comb_y = [], []
        f0 = self._view_f0(i0, i1)
        if f0:
            info.append(f"Rotation {f0:.3f} Hz = {f0 * 60 / self.ppr:.1f} rpm")
            if self.w_comb.value:
                for k in range(1, min(int(fmax / f0), 200) + 1):
                    comb_x += [k * f0, k * f0, None]
                    comb_y += [floor, peak, None]
        traces.append(go.Scatter(x=comb_x, y=comb_y, mode="lines", name="rotation harmonics", hoverinfo="skip",
                                 line=dict(color=MUTED, width=0.8, dash="dot"), showlegend=bool(comb_x)))
        layout = dict(showlegend=True, xaxis=dict(title_text="frequency (Hz)", range=[0, fmax]),
                      yaxis=dict(title_text="dB re 1 count", range=[floor, peak]))
        return traces, layout, " &nbsp;|&nbsp; ".join(info), None

    def _view_f0(self, i0, i1):
        times = self._edges.times
        inside = times[(times >= self.cap.t[i0]) & (times <= self.cap.t[min(i1, self.cap.n - 1)])]
        if len(inside) >= 2:
            return 1.0 / np.median(np.diff(inside))
        return 1.0 / np.median(np.diff(times)) if len(times) >= 2 else None

    def _a_autocorr(self, i0, i1):
        x = self.cap.x[i0:i1]
        lags, r = dsp.autocorr(x, self.cap.fs, min(len(x) / self.cap.fs / 2, 2.5))
        traces = [_line(lags * 1e3, r, "autocorrelation", hover="lag %{x:.1f} ms<br>r = %{y:.3f}<extra></extra>")]
        period = dsp.strongest_period(lags, r)
        info = f"Strongest repeat: <b>{period * 1e3:.1f} ms</b>, {60 / period:.1f} per minute" if period else "No clear repeat"
        layout = dict(xaxis=dict(title_text="lag (ms)", autorange=True), yaxis=dict(title_text="r", autorange=True))
        return traces, layout, info, None

    def _a_fold(self, i0, i1):
        t0, t1 = self._range
        times = self._edges.times[(self._edges.times >= t0) & (self._edges.times <= t1)]
        angle, cycles = fold(self.cap, times)
        xs, ys = [], []
        for row in cycles[:: max(1, len(cycles) // 60)]:
            xs += list(angle) + [None]
            ys += list(row) + [None]
        mean = cycles.mean(axis=0) if len(cycles) else np.array([])
        traces = [go.Scatter(x=xs, y=ys, mode="lines", name="each revolution", hoverinfo="skip", line=dict(color=MUTED, width=0.6)),
                  _line(angle if len(cycles) else [], mean, f"average of {len(cycles)}", width=2,
                        hover="%{x:.1f}&deg;<br>%{y:.1f} counts<extra></extra>")]
        layout = dict(showlegend=True, xaxis=dict(title_text="angle since pulse (deg)", range=[0, 360]),
                      yaxis=dict(title_text="counts", autorange=True))
        info = f"{len(cycles)} revolutions in view" if len(cycles) else "No complete revolution in view"
        return traces, layout, info, None

    def _a_hist(self, i0, i1):
        x = self.cap.x[i0:i1]
        counts, edges = np.histogram(x, bins=int(min(max(x.max() - x.min() + 1, 8), 400)))
        traces = [go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts, name="samples", marker=dict(color=SERIES[0], line=dict(width=0)),
                         hovertemplate="%{x:.0f} counts<br>%{y} samples<extra></extra>")]
        layout = dict(bargap=0.02, xaxis=dict(title_text="ADC counts", autorange=True),
                      yaxis=dict(title_text="samples", type="log", autorange=True))
        return traces, layout, f"Mean {x.mean():.1f}, standard deviation {x.std():.1f} counts", None

    def _a_filter(self, i0, i1):
        flt = self._make_filter()
        if flt is None:
            f, gain, delay, info = [], [], [], "No effect on"
        else:
            f, gain, delay = flt.response()
            info = flt.label
            if not self.w_realtime.value:  # forward and backward doubles the gain in dB and cancels the delay
                gain, delay = 2 * gain, 0 * delay
                info += ", zero-phase"
        traces = [_line(f, gain, "gain (dB)", hover="%{x:.1f} Hz<br>%{y:.1f} dB<extra></extra>"),
                  _line(f, delay, "delay (ms)", SERIES[1], hover="%{x:.1f} Hz<br>%{y:.2f} ms<extra></extra>")]
        layout = dict(height=340, showlegend=True, xaxis=dict(type="log", autorange=True),
                      xaxis2=dict(type="log", autorange=True, title_text="frequency (Hz)"),
                      yaxis=dict(title_text="gain (dB)", range=[-70, 5]), yaxis2=dict(title_text="delay (ms)", autorange=True))
        return traces, layout, info, [1, 2]
