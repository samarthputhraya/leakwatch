"""Shaping for the control-room screen (D-052): runner state and lake rows -> what the page shows.

Pure functions, no I/O. ``api.py`` reads ``state.json`` and the lake and passes plain values in;
the page renders the result as it is, so the unit tests of this module cover every string and
number on screen. Inputs are UTC; times are shown in ``project.display_timezone``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

STATUS_CODES = {
    "starting": "starting",
    "warming up": "warming",
    "running": "running",
    "finishing": "finishing",
    "finished": "finished",
}
STATUS_TEXT = {
    "starting": ("Starting", "Loading the work-order tools, then starting the replay and Spark."),
    "warming": ("Warming up", "The first micro-batches are being scored."),
    "running": ("Running", ""),
    "finishing": ("Finishing", "The replay has ended; the stream is analysing its last readings."),
    "finished": ("Replay finished", "The replayed week is over. Restart the replay to run again."),
    "unknown": ("Status unknown", "The runner reported a status this screen does not know."),
}


def to_utc(value: Any) -> datetime | None:
    """A timestamp (ISO string, ``datetime`` or pandas ``Timestamp``) as an aware UTC datetime."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().removesuffix(" UTC").replace(" ", "T", 1)  # also "... 08:15 UTC"
        if not text:
            return None
        try:
            value = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime) or value != value:  # NaT is a datetime unequal to itself
        return None
    convert = getattr(value, "to_pydatetime", None)  # pandas Timestamp -> datetime
    if callable(convert):
        value = convert()
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def fmt_time(ts: datetime, tz: str, *, date: bool = True, year: bool = False) -> str:
    """``Thu 22 Nov, 12:15 IST``, ``Thu 22 Nov 2018, 12:15 IST`` or ``12:15 IST`` (display zone)."""
    local = ts.astimezone(ZoneInfo(tz))
    clock = f"{local:%H:%M} {local.tzname()}"
    day = f"{local:%a} {local.day} {local:%b}" + (f" {local.year}" if year else "")
    return f"{day}, {clock}" if date else clock


def fmt_duration(seconds: float) -> str:
    """``45 s``, ``1 min 05 s`` or ``2 h 10 min``."""
    total = max(0, round(seconds))
    if total < 60:
        return f"{total} s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes} min {secs:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


def runner_view(
    state: Mapping[str, Any],
    now: datetime,
    stale_after_s: float,
    starting_stale_after_s: float | None = None,
    busy: bool = False,
) -> dict[str, Any]:
    """Status of the demo runner: ``code`` drives the page, ``label`` and ``detail`` are shown.

    The runner rewrites its state file several times a second while it replays, but not while
    it starts Spark, so "starting" is allowed a longer silence (``starting_stale_after_s``).
    The same holds while it simulates a requested leak (``busy``): EPANET can hold it up.
    """
    if not state:
        return {
            "code": "offline",
            "label": "Demo runner is not running",
            "detail": "Start it with `make demo`.",
            "live": False,
        }
    code = STATUS_CODES.get(str(state.get("status", "")), "unknown")
    updated = to_utc(state.get("updated_at"))
    age = None if updated is None else (now - updated).total_seconds()
    limit = stale_after_s
    if (code == "starting" or busy) and starting_stale_after_s is not None:
        limit = starting_stale_after_s
    if code != "finished" and age is not None and age > limit:
        return {
            "code": "stale",
            "label": "Runner not responding",
            "detail": f"Last update {fmt_duration(age)} ago. Check the `make demo` terminal.",
            "live": False,
        }
    label, detail = STATUS_TEXT[code]
    return {"code": code, "label": label, "detail": detail, "live": code == "running"}


def clock_view(
    state: Mapping[str, Any], demo_cfg: Mapping[str, Any], tz: str
) -> dict[str, Any] | None:
    """Simulated time, replay speed and position in the replay.

    Before the replay starts only the speed is known (None if not even that): the header and
    the speed control show it while the runner starts.
    """
    sim = to_utc(state.get("sim_ts"))
    speed = float(state.get("speed") or 0.0)
    shown = f"{speed:,.0f}×" if speed > 0 else None
    if sim is None:
        if shown is None:
            return None
        return {
            "sim_ts": None,
            "sim_time": None,
            "speed": shown,
            "replay_fraction": None,
            "replay_left": None,
        }
    start = to_utc(str(state.get("background_start") or demo_cfg["background_start"]))
    total = timedelta(hours=float(demo_cfg["background_hours"]))
    out: dict[str, Any] = {
        "sim_ts": sim.isoformat(),
        "sim_time": fmt_time(sim, tz),
        "speed": shown,
        "replay_fraction": None,
        "replay_left": None,
    }
    if start is not None and total.total_seconds() > 0:
        done = (sim - start) / total
        out["replay_fraction"] = round(min(1.0, max(0.0, done)), 4)
        if speed > 0:
            left_s = max(0.0, (start + total - sim).total_seconds()) / speed
            out["replay_left"] = fmt_duration(left_s)
    return out


def score_ratio(alert: Mapping[str, Any]) -> int | None:
    """How many times the alert threshold the peak score reached (whole number, for prose)."""
    score, threshold = alert.get("kmeans_score_max"), alert.get("threshold")
    if not isinstance(score, int | float) or not isinstance(threshold, int | float):
        return None
    if math.isnan(score) or math.isnan(threshold) or threshold <= 0:
        return None
    return round(score / threshold)


def banner_view(
    runner: Mapping[str, Any],
    open_alerts: Sequence[Mapping[str, Any]],
    n_pressure: int | None,
    lake_error: str | None,
    tz: str,
) -> dict[str, str]:
    """The one-line state over the map. Never says "no alerts" when the screen cannot know."""
    code = runner["code"]
    if code in ("offline", "stale"):
        return {"kind": "unknown", "title": runner["label"], "sub": runner["detail"]}
    if lake_error:
        return {"kind": "unknown", "title": "Alerts cannot be read", "sub": lake_error}
    if open_alerts:
        areas = sorted({str(a["area"]) for a in open_alerts if a.get("area")})
        first = min(
            open_alerts, key=lambda a: to_utc(a.get("start_ts")) or datetime.max.replace(tzinfo=UTC)
        )
        since = to_utc(first.get("start_ts"))
        ratio = score_ratio(first)
        parts = [] if since is None else [f"since {fmt_time(since, tz)}"]
        if ratio is not None:
            parts.append(f"score {ratio} times the threshold")
        title = (
            f"Alert in Area {areas[0]}"
            if len(open_alerts) == 1 and areas
            else f"{len(open_alerts)} open alerts"
            + (f" in Area {', '.join(areas)}" if areas else "")
        )
        return {"kind": "alert", "title": title, "sub": ", ".join(parts)}
    if code in ("starting", "warming"):
        return {"kind": "waiting", "title": runner["label"], "sub": runner["detail"]}
    if code in ("finishing", "finished"):
        return {"kind": "waiting", "title": runner["label"], "sub": runner["detail"]}
    if code == "unknown":
        return {"kind": "unknown", "title": runner["label"], "sub": runner["detail"]}
    watching = "" if n_pressure is None else f"Watching {n_pressure} pressure sensors"
    return {"kind": "normal", "title": "No open alerts", "sub": watching}


def leak_view(leak: Mapping[str, Any], tz: str) -> dict[str, Any]:
    """One requested leak: where, how large, when it began (simulated) and when it was asked for."""
    start = to_utc(leak.get("start_ts"))
    asked = to_utc(leak.get("requested_at"))
    diameter, flow = leak.get("diameter_m"), leak.get("est_flow_m3h")
    return {
        "leak_id": leak.get("leak_id"),
        "node_id": str(leak.get("node_id")),
        "diameter_mm": round(float(diameter) * 1000) if isinstance(diameter, int | float) else None,
        "start_ts": None if start is None else start.isoformat(),
        "started": None if start is None else fmt_time(start, tz, date=False),
        "requested_at": None if asked is None else asked.isoformat(),
        "flow_m3h": round(float(flow), 1) if isinstance(flow, int | float) else None,
    }


def leaks_view(
    state: Mapping[str, Any],
    failed: Sequence[Mapping[str, Any]],
    tz: str,
    alerts: Sequence[Mapping[str, Any]] = (),
) -> dict[str, list[dict[str, Any]]]:
    """Requested leaks: being simulated, running, and those that could not be simulated.

    A running leak carries its newest alert (``alert``: status, area, start and end), or None
    while none has been raised: step 1 then says whether it waits for one or why it closed.
    """
    failed_ids = {str(f.get("leak_id")) for f in failed}
    pending = [
        p for p in state.get("pending_leaks") or [] if str(p.get("leak_id")) not in failed_ids
    ]
    running = list(state.get("leaks") or [])
    owner = {}  # alert id -> the leak it belongs to
    for a in alerts:
        leak = match_leak(a, running)
        if leak is not None:
            owner[str(a.get("alert_id"))] = leak.get("leak_id")
    active = []
    for lk in running:
        out = leak_view(lk, tz)
        theirs = [a for a in alerts if owner.get(str(a.get("alert_id"))) == lk.get("leak_id")]
        last = newest(theirs, "start_ts")
        out["alert"] = None
        if last is not None:
            start, end = to_utc(last.get("start_ts")), to_utc(last.get("end_ts"))
            began = to_utc(lk.get("start_ts"))
            out["alert"] = {
                "status": last.get("status"),
                "area": last.get("area"),
                "started": None if start is None else fmt_time(start, tz),
                "ended": None if end is None else fmt_time(end, tz),
                # how long the leak had run when its alert ended (days)
                "leak_days": None
                if end is None or began is None
                else round((end - began).total_seconds() / 86400, 1),
            }
        active.append(out)
    return {
        "pending": [leak_view(p, tz) for p in pending],
        "active": active,
        "failed": [leak_view(f, tz) for f in failed],
    }


def number(value: Any) -> float | None:
    """A finite float, or None for anything else (None, NaN, text, booleans)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def sensor_id(name: Any) -> str:
    """``pressure__n469`` or ``pressure__n469__residual`` -> ``n469``; a plain id stays as it is."""
    parts = str(name).split("__")
    return parts[1] if len(parts) > 1 else parts[0]


#: How a sensor kind is named next to its id (pressure sensors are named by id alone).
SENSOR_KINDS = {"pressure": "", "flow": "flow", "level": "tank level", "amr": "household meters"}
#: Default of ``dashboard.led_by_share_pct``: a flow or level sensor with this share of the
#: score carried the alert (the step 3 note).
LED_BY_SHARE_PCT = 50.0


def sensor_kind(name: Any) -> str:
    """``flow__p227`` -> ``flow``; a bare id is a pressure sensor."""
    parts = str(name).split("__")
    return parts[0] if len(parts) > 1 else "pressure"


def seconds_between(later: Any, earlier: Any) -> int | None:
    """Whole seconds from ``earlier`` to ``later``; None if one is missing or the order is wrong."""
    a, b = to_utc(later), to_utc(earlier)
    if a is None or b is None or a < b:
        return None
    return round((a - b).total_seconds())


def drops_view(
    window_end: Any,
    residuals: Mapping[str, Any],
    floor_m: float,
    tz: str,
    label_sensors: Sequence[str] = (),
) -> dict[str, Any] | None:
    """Pressure drop per sensor in one window: metres below the usual level, 0 under the floor.

    ``residuals`` maps sensor id -> window mean minus the hour-of-week baseline (negative = below
    the usual level). A missing value draws no ring. ``label_sensors`` (the alert's top sensors)
    get a text label on the map while their drop is shown.
    """
    end = to_utc(window_end)
    if end is None:
        return None
    values: dict[str, float] = {}
    for sensor, residual in residuals.items():
        r = number(residual)
        drop = 0.0 if r is None else max(0.0, -r)
        values[str(sensor)] = round(drop, 2) if drop >= floor_m else 0.0
    labels = [
        {"sensor": s, "text": f"{s}  −{values[s]:.1f} m"}
        for s in label_sensors
        if values.get(s, 0.0) > 0
    ]
    return {
        "window_end": end.isoformat(),
        "time": fmt_time(end, tz, date=False),
        "floor_m": floor_m,
        "values": values,
        "shown": sum(1 for v in values.values() if v > 0),
        "labels": labels,
    }


def match_leak(
    alert: Mapping[str, Any], leaks: Sequence[Mapping[str, Any]]
) -> Mapping[str, Any] | None:
    """The leak an alert belongs to: the newest leak that began at or before the alert did."""
    start = to_utc(alert.get("start_ts"))
    if start is None:
        return None
    before = [
        (began, leak)
        for leak in leaks
        if (began := to_utc(leak.get("start_ts"))) is not None and began <= start
    ]
    return max(before, key=lambda pair: pair[0])[1] if before else None


def incident_view(
    alert: Mapping[str, Any],
    leaks: Sequence[Mapping[str, Any]],
    versions: Sequence[Mapping[str, Any]],
    tz: str,
    led_by_pct: float = LED_BY_SHARE_PCT,
) -> dict[str, Any]:
    """The open alert, shaped for rail steps 2 (alert) and 3 (located) and for the map.

    ``versions`` are this alert's rows in ``alert_events`` (``updated_at``, ``located``: whether
    that version had localizer candidates). Seconds "after the click" are measured from the
    matching leak's ``requested_at``; candidates are given by rank only. ``led_by`` is the top
    sensor when it is not a pressure sensor and holds at least ``led_by_pct`` of the score: the
    localizer reads only the pressure sensors, and step 3 says so (D-061).
    """
    leak = match_leak(alert, leaks)
    start = to_utc(alert.get("start_ts"))
    began = None if leak is None else to_utc(leak.get("start_ts"))
    asked = None if leak is None else leak.get("requested_at")
    sensors = []
    for item in alert.get("top_sensors") or []:
        if isinstance(item, Mapping) and item.get("sensor_id"):
            share = number(item.get("contribution"))
            kind = sensor_kind(item["sensor_id"])
            ident = sensor_id(item["sensor_id"])
            word = SENSOR_KINDS.get(kind, kind)
            sensors.append(
                {
                    "id": ident,
                    "kind": kind,
                    "label": f"{ident} ({word})" if word else ident,
                    "share_pct": None if share is None else round(share * 100),
                }
            )
    sensors = sensors[:3]
    # The localizer reads only the pressure sensors: say so when another sensor carried the alert.
    lead = sensors[0] if sensors else None
    led_by = (
        lead
        if lead and lead["kind"] != "pressure" and (lead["share_pct"] or 0) >= led_by_pct
        else None
    )
    candidates = [
        str(c["node_id"])
        for c in alert.get("gnn_top5") or []
        if isinstance(c, Mapping) and c.get("node_id")
    ][:5]
    located = [t for v in versions if v.get("located") and (t := to_utc(v.get("updated_at")))]
    located_at = min(located) if located else (alert.get("updated_at") if candidates else None)
    loss = number(alert.get("est_loss_m3h"))
    return {
        "alert_id": str(alert.get("alert_id")),
        "area": alert.get("area"),
        "status": alert.get("status"),
        "start_ts": None if start is None else start.isoformat(),
        "started": None if start is None else fmt_time(start, tz, date=False),
        "leak_id": None if leak is None else leak.get("leak_id"),
        "after_click_s": seconds_between(alert.get("created_at"), asked),
        "after_leak_min": None
        if start is None or began is None
        else round((start - began).total_seconds() / 60),
        "ratio": score_ratio(alert),
        "sensors": sensors,
        "led_by": led_by,
        "candidates": candidates,
        "located_after_s": seconds_between(located_at, asked) if candidates else None,
        "loss_now_m3h": None if loss is None else round(loss, 1),
        "focus": list(candidates),  # the camera frames these (the sensors may be far away)
    }


def loss_time(
    loss: float | None, made: Any, versions: Sequence[Mapping[str, Any]]
) -> datetime | None:
    """Simulated time of the alert version an order's loss figure came from.

    The order copies the alert's ``est_loss_m3h`` at the moment it was written: the version with
    the same value (to the 3 decimals the lake keeps), else the newest version before the order.
    """
    made_at = to_utc(made)
    same = [
        v
        for v in versions
        if loss is not None
        and (x := number(v.get("est_loss_m3h"))) is not None
        and round(x, 3) == round(loss, 3)
    ]
    before = [
        v for v in versions if made_at and (t := to_utc(v.get("updated_at"))) and t <= made_at
    ]
    pick = newest(same, "updated_at") or newest(before, "updated_at")
    return None if pick is None else to_utc(pick.get("last_window_end"))


def sources_view(citations: Any) -> list[str]:
    """Manual citations as plain lines: duplicates merged, no "p. n/a"."""
    out: list[str] = []
    for c in citations if isinstance(citations, list) else []:
        if not isinstance(c, Mapping) or not c.get("doc"):
            continue
        line = str(c["doc"])
        if c.get("chapter"):
            line += f", section {c['chapter']}"
        page = str(c.get("page") or "").strip()
        if page and page.lower() not in ("n/a", "na", "none", "-"):
            line += f", p. {page}"
        if line not in out:
            out.append(line)
    return out


def order_view(
    orders: Sequence[Mapping[str, Any]],
    versions: Sequence[Mapping[str, Any]],
    leak: Mapping[str, Any] | None,
    tz: str,
) -> dict[str, Any]:
    """The work order card: the newest readable order of one alert.

    ``orders`` are its ``work_orders`` rows (``generator``: ``template`` or ``llm``). The template
    version arrives within seconds and the model version replaces it. States: ``writing`` (no
    order yet), ``unreadable`` (no row parses), ``template``, ``model``.
    """
    if not orders:
        return {"state": "writing"}
    dated = sorted(
        orders, key=lambda o: to_utc(o.get("generated_at")) or datetime.min.replace(tzinfo=UTC)
    )
    readable = []
    for o in dated:
        try:
            doc = json.loads(str(o.get("work_order_json") or ""))
        except ValueError:
            continue
        if isinstance(doc, dict):
            readable.append((o, doc))
    if not readable:
        return {"state": "unreadable"}
    row, doc = readable[-1]
    asked = None if leak is None else leak.get("requested_at")
    arrived: dict[str, int | None] = {}
    for o in dated:
        kind = "template" if o.get("generator") == "template" else "model"
        arrived.setdefault(kind, seconds_between(o.get("generated_at"), asked))
    state = "template" if row.get("generator") == "template" else "model"
    loss = number(doc.get("estimated_loss_m3_per_hour"))
    at = loss_time(loss, row.get("generated_at"), versions)
    actions = [str(a) for a in doc.get("recommended_actions") or [] if a]
    after = arrived.get(state)
    if state == "model":
        line = "Model version" + ("" if after is None else f", {after} s after the click")
        if arrived.get("template") is not None:
            line += f"; template version at {arrived['template']} s"
    else:
        line = "Template version" + ("" if after is None else f", {after} s after the click")
        line += ". The model's version replaces it when it arrives."
    priority = str(doc.get("priority") or "") or None
    loss_at = None if at is None else fmt_time(at, tz, date=False)
    pipes = [str(p) for p in doc.get("pipes_to_inspect") or []]
    # The folded line says when the order's loss figure was estimated: the alert's own estimate
    # keeps changing after the order is written (the copilot and the reveal show the newer one).
    parts = [
        priority,
        None if loss is None else f"{loss:.1f} m³/h" + (f" at {loss_at}" if loss_at else ""),
        f"{len(pipes)} pipe{'' if len(pipes) == 1 else 's'}" if pipes else None,
    ]
    return {
        "state": state,
        "priority": priority,
        "loss_m3h": None if loss is None else round(loss, 1),
        "loss_at": loss_at,
        "pipes": pipes,
        "actions": actions,
        "sources": sources_view(doc.get("manual_citations")),
        "summary": str(doc.get("summary") or ""),
        "version": line,
        "short": ", ".join(p for p in parts if p),
    }


def localizer_benchmark(metrics: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """How often the live localizer's five candidates hold the leak, from ``dl_localizer.json``.

    The held-out simulated medium and large leaks (diameter ≥ 10 mm) of the chosen method: the
    candidates are a list to inspect, not one answer, and this says how good that list is.
    """
    try:
        test = metrics["simulated_test"][metrics["chosen"]]["medium_large"]  # type: ignore[index]
        out: dict[str, Any] = {
            "n": int(test["n"]),
            "in_top5_pct": round(100 * float(test["top5"])),
            "first_exact_pct": round(100 * float(test["top1"])),
            "first_median_m": round(float(test["median_distance_top1_m"])),
        }
    except (KeyError, TypeError, ValueError):
        return None
    out["sentence"] = (
        f"A list to inspect, not one answer: on {out['n']:,} simulated leaks of 10 mm or more, the "
        f"leak junction was among the five {out['in_top5_pct']}% of the time, candidate 1 itself "
        f"{out['first_exact_pct']}%, and candidate 1 lay a median {out['first_median_m']} m "
        "from it."
    )
    return out


def detector_benchmark(metrics: Mapping[str, Any] | None, live_model: str) -> dict[str, Any] | None:
    """How often the live detector caught simulated leaks of each size (``bdt_synthetic_leaks``).

    Leaks added to normal 2018 background (D-030); the variant whose ``model`` is the live one.
    A small leak may never raise an alert, and the screen says so while it waits for one.
    """
    if not metrics:
        return None
    try:
        variant = next(v for v in metrics["variants"].values() if v.get("model") == live_model)
        sizes = sorted((int(mm), float(rate)) for mm, rate in variant["by_diameter_mm"].items())
        n = int(metrics["scenarios"])
    except (KeyError, TypeError, ValueError, StopIteration, AttributeError):
        return None
    if not sizes:
        return None
    by_mm = [{"mm": mm, "pct": round(100 * rate)} for mm, rate in sizes]
    parts = [f"{s['pct']}% of {s['mm']} mm" for s in by_mm]
    listed = parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"
    return {
        "n": n,
        "by_mm": by_mm,
        "sentence": f"On {n:,} simulated leaks the live detector caught {listed} leaks.",
    }


def truth_view(
    leak: Mapping[str, Any],
    candidates: Sequence[str],
    loss_now: float | None,
    distance: Callable[[str, str], float | None],
    order_pipes: Sequence[str] = (),
    pipe_ends: Callable[[str], tuple[str, str] | None] | None = None,
) -> dict[str, Any]:
    """The true leak against the localizer's candidates (shown after "Reveal the true leak").

    Distances are along the pipes (``distance(a, b)``, metres). ``flow_m3h`` is the leak flow
    EPANET simulated; ``loss_now_m3h`` the system's current estimate of the lost water.
    ``order_pipe`` is the first pipe of the work order that ends at the leak junction (its rank
    in the order), so the check also says whether the crew's list reaches the leak.
    """
    node = str(leak.get("node_id"))
    rank = candidates.index(node) + 1 if node in candidates else None
    found = [(d, i + 1) for i, c in enumerate(candidates) if (d := distance(node, c)) is not None]
    first = next((d for d, r in found if r == 1), None)
    near = min(found) if found else None
    flow = number(leak.get("est_flow_m3h"))
    # The folded line keeps the check visible: the simulated leak flow next to the estimate.
    short = f"{node}, " + (f"candidate {rank}" if rank is not None else "not a candidate")
    if flow is not None:
        short += f"; leak {flow:.1f} m³/h"
        if loss_now is not None:
            short += f", estimate {loss_now:.1f} m³/h"
    checked = bool(order_pipes) and pipe_ends is not None
    order_pipe = None
    for k, pipe in enumerate(order_pipes if checked else ()):
        ends = pipe_ends(pipe) if pipe_ends is not None else None
        if ends is not None and node in ends:
            order_pipe = {"rank": k + 1, "name": str(pipe)}
            break
    return {
        "node_id": node,
        "rank": rank,
        "of": len(candidates),
        "to_first_m": None if first is None else round(first),
        "nearest_m": None if near is None else round(near[0]),
        "nearest_rank": None if near is None else near[1],
        "flow_m3h": None if flow is None else round(flow, 1),
        "loss_now_m3h": loss_now,
        "short": short,
        "order_checked": checked,
        "order_pipe": order_pipe,
    }


def newest(rows: Sequence[Mapping[str, Any]], key: str) -> Mapping[str, Any] | None:
    """The row with the latest timestamp in ``key`` (rows without one are skipped)."""
    dated = [(t, r) for r in rows if (t := to_utc(r.get(key))) is not None]
    return max(dated, key=lambda pair: pair[0])[1] if dated else None


def epoch_ms(ts: datetime) -> int:
    """Milliseconds since 1970 (what the charts' time axis takes)."""
    return round(ts.timestamp() * 1000)


def signed_m(value: float) -> str:
    """``−1.99`` with a real minus sign (pressure against its usual level, metres)."""
    return f"{value:.2f}".replace("-", "−")


def charts_view(
    scores: Sequence[Mapping[str, Any]],
    residuals: Sequence[Mapping[str, Any]],
    incident: Mapping[str, Any] | None,
    leaks: Sequence[Mapping[str, Any]],
    tz: str,
    axis_min: float,
) -> dict[str, Any] | None:
    """Score and pressure charts over the recent windows, with a table view of each.

    Score: one line on a log axis (values below ``axis_min`` are drawn at it; the tooltip and
    the table keep the real value), the alert threshold, the leak start and the alert time.
    Pressure: the alert's top sensors (or, without an alert, the three largest drops of the
    shown hours) against their usual level, in metres.
    """
    score_pts = [
        (t, v, number(r.get("threshold")))
        for r in scores
        if (t := to_utc(r.get("window_end"))) is not None
        and (v := number(r.get("score"))) is not None
    ]
    rows = [(t, r) for r in residuals if (t := to_utc(r.get("window_end"))) is not None]
    times = [p[0] for p in score_pts] + [t for t, _ in rows]
    if not times:
        return None
    start, end = min(times), max(times)
    threshold = next((thr for _, _, thr in reversed(score_pts) if thr is not None), None)

    marks = []
    leak = None
    if incident and incident.get("leak_id"):
        leak = next((lk for lk in leaks if lk.get("leak_id") == incident["leak_id"]), None)
    leak = leak or newest(leaks, "start_ts")
    began = None if leak is None else to_utc(leak.get("start_ts"))
    if began is not None and start <= began <= end:
        marks.append({"at": epoch_ms(began), "text": "Leak starts", "kind": "leak"})
    alerted = None if incident is None else to_utc(incident.get("start_ts"))
    if alerted is not None and start <= alerted <= end:
        marks.append({"at": epoch_ms(alerted), "text": "Alert", "kind": "alert"})

    columns = [k for k in rows[-1][1] if k != "window_end"] if rows else []
    mine = [
        s["id"]
        for s in (incident or {}).get("sensors", [])
        if s.get("kind", "pressure") == "pressure" and s["id"] in columns
    ][:3]
    deepest = {
        c: max((max(0.0, -(number(r.get(c)) or 0.0)) for _, r in rows), default=0.0)
        for c in columns
    }
    rest = [c for c in sorted(columns, key=lambda c: (-deepest[c], c)) if c not in mine]
    chosen = mine + rest[: 3 - len(mine)]
    if len(mine) == len(chosen) and mine:
        why = "the alert's sensors"
    elif mine:
        why = "the alert's, then the deepest"
    else:
        why = "the deepest drops"
    series = [
        {
            "sensor": c,
            "points": [
                [epoch_ms(t), None if (v := number(r.get(c))) is None else round(v, 2)]
                for t, r in rows
            ],
        }
        for c in chosen
    ]
    score_rows = [
        [
            fmt_time(t, tz),
            f"{v:.2f}",
            "" if threshold is None else ("above" if v > threshold else "below"),
        ]
        for t, v, _ in reversed(score_pts)
    ]
    pressure_rows = [
        [fmt_time(t, tz)] + ["" if (v := number(r.get(c))) is None else signed_m(v) for c in chosen]
        for t, r in reversed(rows)
    ]
    key = f"{epoch_ms(end)}|{','.join(m['kind'] for m in marks)}|{','.join(chosen)}"
    return {
        "key": key,
        "start": epoch_ms(start),
        "end": epoch_ms(end),
        "tz": tz,
        "tz_name": end.astimezone(ZoneInfo(tz)).tzname(),
        "marks": marks,
        "score": {
            "points": [[epoch_ms(t), max(v, axis_min), round(v, 3)] for t, v, _ in score_pts],
            "threshold": None if threshold is None else round(threshold, 3),
            "threshold_text": None if threshold is None else f"Alert threshold {threshold:.2f}",
            "axis_min": axis_min,
            "table": {"columns": ["Time", "Score", "Against the threshold"], "rows": score_rows},
        },
        "pressure": {
            "why": why,
            "series": series,
            "table": {"columns": ["Time", *(f"{c} (m)" for c in chosen)], "rows": pressure_rows},
        },
    }


#: The question of PRD §16 step 6, offered as a chip; answered by ``estimate_loss`` directly.
LOSS_QUESTION = "How much water have we lost since this alert started?"


def _zone(tz: str, at: datetime | None = None) -> tuple[str, str]:
    """The display zone's name and UTC offset at ``at``: ``("IST", "+05:30")``."""
    local = (at or datetime(2018, 1, 1, tzinfo=UTC)).astimezone(ZoneInfo(tz))
    minutes = round(local.utcoffset().total_seconds() / 60)  # type: ignore[union-attr]
    sign, minutes = ("-" if minutes < 0 else "+"), abs(minutes)
    return str(local.tzname()), f"{sign}{minutes // 60:02d}:{minutes % 60:02d}"


def copilot_context(incident: Mapping[str, Any] | None, tz: str = "UTC") -> str:
    """The line sent to the model before every operator question.

    The copilot works in UTC (its tools and prompt write UTC, and its guardrail checks the times
    it writes against them); the line gives the alert on screen in both zones and says that a
    time the operator types is in the display zone. The page shows :func:`ask_about` instead,
    and this exact line under "How this was answered".
    """
    name, offset = _zone(tz)
    zone = f"Times in the question are {name} (UTC{offset}) unless marked UTC; the lake is in UTC."
    if not incident:
        return f"Context: {zone[0].lower()}{zone[1:]}"
    start = to_utc(incident.get("start_ts"))
    when = ""
    if start is not None:
        local = start.astimezone(ZoneInfo(tz))
        when = f", which fired at {start:%Y-%m-%d %H:%M} UTC ({local:%Y-%m-%d %H:%M} {name})"
    return (
        f"Context: the alert on screen is {incident['alert_id']} in Area {incident['area']}{when}. "
        f"{zone}"
    )


def ask_about(incident: Mapping[str, Any] | None, tz: str = "UTC") -> str:
    """The copilot window's subtitle: what questions are about, in the operator's words.

    ``About the alert in Area A since Mon 19 Nov, 22:00 IST · times in IST``
    """
    name, _ = _zone(tz)
    times = f"times in {name}"
    if not incident:
        return f"Ask about the network, its data or a procedure · {times}"
    start = to_utc(incident.get("start_ts"))
    since = "" if start is None else f" since {fmt_time(start, tz)}"
    return f"About the alert in Area {incident.get('area')}{since} · {times}"


# A date-time the copilot wrote: ISO date, time, optional seconds, optional UTC mark; not one
# that already names another zone.
_ANSWER_TS = re.compile(
    r"(?<![\d-])(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?"
    r"(?:\s?(?:UTC|Z|\+00:?00)\b|Z)?(?!\s?(?:[A-Z]{3,4}\b|[+-]\d))"
)
# A clock time marked UTC, or a range of two ("06:45–06:55 UTC", "06:45 to 06:55 UTC").
_ANSWER_CLOCK = re.compile(
    r"(?<![\d:-])(\d{2}):(\d{2})(?:(\s?(?:–|—|-|to|and)\s?)(\d{2}):(\d{2}))?\s?UTC\b"
)
_CODE = re.compile(r"(`[^`]*`)")
# The same time again in brackets, as some answers add it: "(which is 2018-11-20 11:15 IST)".
_AGAIN = r"\((?:which is |that is |i\.e\.,? |or |= )?"


def display_times(text: str, tz: str) -> str:
    """Times in a copilot answer, shown in the display zone (``2018-11-23 03:00 IST``).

    The copilot writes UTC (its rule 1: times as the tools write them), with or without the
    ``UTC`` mark; each date-time and each ``HH:MM UTC`` is converted. Times that name a zone
    already, and anything inside backticks (SQL), stay as written. A converted time followed by
    its own display-zone equivalent in brackets (the context line's form) is written once.
    """
    name, _ = _zone(tz)
    zone = ZoneInfo(tz)
    # (the first time may be in bold: "**2018-11-20 16:45 IST** (which is ...)")
    twice = re.compile(
        rf"(\d{{4}}-\d{{2}}-\d{{2}} (\d{{2}}:\d{{2}}(?::\d{{2}})?) {name})(\*{{0,2}}) "
        rf"{_AGAIN}(?:\1|\2 {name}|\d{{4}}-\d{{2}}-\d{{2}} \2 {name})\)"
    )
    # "10:00 IST (04:30 UTC)", once converted, says the same time twice
    twice_clock = re.compile(
        rf"(?<![\d:])((\d{{2}}:\d{{2}}(?::\d{{2}})?) {name})(\*{{0,2}}) {_AGAIN}\2 {name}\)"
    )

    def stamp(m: re.Match[str]) -> str:
        y, mo, d, h, mi, sec = (int(g) if g else 0 for g in m.groups())
        try:
            local = datetime(y, mo, d, h, mi, sec, tzinfo=UTC).astimezone(zone)
        except ValueError:  # not a real date or time: leave it as written
            return m.group(0)
        clock = f"{local:%H:%M:%S}" if m.group(6) else f"{local:%H:%M}"
        return f"{local:%Y-%m-%d} {clock} {local.tzname()}"

    def hhmm(h: str, mi: str) -> str | None:
        if int(h) > 23 or int(mi) > 59:
            return None
        return f"{datetime(2018, 1, 1, int(h), int(mi), tzinfo=UTC).astimezone(zone):%H:%M}"

    def clock(m: re.Match[str]) -> str:
        first = hhmm(m.group(1), m.group(2))
        second = hhmm(m.group(4), m.group(5)) if m.group(4) else ""
        if first is None or second is None:  # not a real time: leave it as written
            return m.group(0)
        return f"{first}{m.group(3) or ''}{second} {name}"

    def convert(part: str) -> str:
        part = twice.sub(r"\1\3", _ANSWER_CLOCK.sub(clock, _ANSWER_TS.sub(stamp, part)))
        return twice_clock.sub(r"\1\3", part)

    return "".join(p if p.startswith("`") else convert(p) for p in _CODE.split(text or ""))


def _ms(value: Any) -> int | None:
    t = to_utc(value)
    return None if t is None else epoch_ms(t)


def answer_chart_view(chart: Mapping[str, Any]) -> dict[str, Any] | None:
    """A tool chart (``kind`` line, ``series`` of ``x`` ISO times and ``y``) for the page."""
    series = []
    for item in chart.get("series") or []:
        xs, ys = item.get("x") or [], item.get("y") or []
        points = [[t, number(y)] for x, y in zip(xs, ys, strict=False) if (t := _ms(x)) is not None]
        if points:
            series.append({"name": str(item.get("name") or ""), "points": points})
    if not series:
        return None
    markers = [
        {"at": t, "text": str(m.get("label") or "")}
        for m in chart.get("markers") or []
        if isinstance(m, Mapping) and (t := _ms(m.get("x"))) is not None
    ]
    return {
        "title": str(chart.get("title") or ""),
        "unit": str(chart.get("unit") or ""),
        "series": series,
        "markers": markers,
    }


def loss_answer_view(result: Mapping[str, Any], seconds: float, tz: str) -> dict[str, Any]:
    """The chip's answer from ``estimate_loss`` (no model involved), with how it was found."""
    how = {
        "tools": ["estimate_loss"],
        "sql": [],
        "checked": [],
        "model": None,
        "seconds": round(seconds, 1),
    }
    if result.get("error"):
        return {
            "state": "answer",
            "text": f"The loss could not be estimated: {str(result['error']).rstrip('.')}.",
            "charts": [],
            "how": how,
        }
    if not result.get("available"):
        note = str(result.get("note") or "the alert has no loss estimate")
        return {
            "state": "answer",
            "text": f"There is no loss estimate for this alert yet: {note}.",
            "charts": [],
            "how": how,
        }
    rate, hours = number(result.get("est_loss_m3h")), number(result.get("duration_h"))
    volume = number(result.get("est_volume_m3"))
    start = to_utc(result.get("start_ts"))
    since = "" if start is None else f" since the alert fired at {fmt_time(start, tz)}"
    parts = []
    if hours is not None:
        parts.append(f"{hours:.1f} h")
    if rate is not None:
        parts.append(f"at {rate:.1f} m³/h")
    detail = f" ({' '.join(parts)})" if parts else ""
    text = (
        f"About {volume:,.0f} m³{since}{detail}. This is an estimate."
        if volume is not None
        else f"No volume could be computed{since}."
    )
    how["checked"] = [str(result.get("method") or "")] if result.get("method") else []
    return {"state": "answer", "text": text, "charts": [], "how": how, "volume_m3": volume}


def copilot_view(answer: Any, tz: str = "UTC") -> dict[str, Any]:
    """The agent's ``CopilotAnswer`` for the page: text, charts, and how it was answered.

    Times in the text and in the checked values are shown in the display zone (the copilot
    writes UTC). An answer that failed inside the agent becomes a sentence, never the error text.
    """
    if getattr(answer, "error", None):
        return {
            "state": "error",
            "text": "The model did not answer this time. The loss question works without it.",
        }
    report = getattr(answer, "guardrail", None)
    calls = list(getattr(answer, "tool_calls", None) or [])
    charts = [
        c for c in (answer_chart_view(ch) for ch in getattr(answer, "charts", None) or []) if c
    ]
    # refused by the scope pre-filter: no model was asked, whatever model is configured
    prefilter = bool(getattr(report, "scope_prefilter", False))
    return {
        "state": "refused" if getattr(answer, "refused", False) else "answer",
        "text": display_times(str(getattr(answer, "answer", "") or ""), tz),
        "charts": charts,
        "how": {
            "tools": [c.name + ("" if c.ok else " (failed)") for c in calls],
            "sql": [c.sql for c in calls if getattr(c, "sql", None)],
            "checked": [
                display_times(str(c), tz) for c in getattr(report, "numbers_checked", None) or []
            ],
            "model": None if prefilter else getattr(answer, "model", None),
            "prefilter": prefilter,
            "seconds": round(float(getattr(answer, "latency_s", 0.0) or 0.0), 1),
        },
    }


def _pct(value: Any) -> float | None:
    x = number(value)
    return None if x is None else round(x * 100, 1)


def _source(name: str, load: Callable[[str], Mapping[str, Any] | None]) -> dict[str, Any]:
    meta = (load(name) or {}).get("meta") or {}
    return {"file": f"reports/metrics/{name}.json", "commit": meta.get("git_commit")}


#: Localizers of ``dl_localizer.json`` as the Results chart names them (D-044).
LOCALIZER_NAMES = {
    "nearest_sensor": "Nearest sensor",
    "sensitivity_cosine": "Sensitivity cosine",
    "network": "Graph network (GCN)",
    "interpolation": "Interpolation",
    "gls_sim": "GLS, simulated noise",
    "gls_real": "GLS, recorded noise",
}


def results_view(
    rows: Sequence[Sequence[str]],
    load: Callable[[str], Mapping[str, Any] | None],
    target_pct: float,
) -> dict[str, Any]:
    """The Results view: the README's rows (misses included) and two charts.

    ``rows`` are ``eval.reports.readme_rows()``: result, value as measured (targets and chance
    levels are in the value's words), metrics file. ``load(name)`` reads ``reports/metrics``.
    """
    table = []
    for fact, value, source in rows:
        name = str(source).strip("`").removesuffix(".json")
        table.append({"result": fact, "value": value, **_source(name, load)})
    comparison = (load("dl_lstm_ae") or {}).get("matched_false_alarm_comparison") or {}
    detection = []
    for name, budgets in comparison.items():
        at = (budgets or {}).get("at_most_2_fa_per_week") or {}
        reach = bool(at.get("within_budget"))
        detection.append(
            {
                "detector": str(name),
                "reachable": reach,
                "detection_pct": _pct(at.get("detection_rate")) if reach else None,
                "chance_pct": _pct(at.get("chance_level")) if reach else None,
            }
        )
    localizer = load("dl_localizer") or {}
    bars = []
    for name, res in (localizer.get("simulated_test") or {}).items():
        ml = (res or {}).get("medium_large") or {}
        if str(name).startswith("candidate:") or _pct(ml.get("top5")) is None:
            continue
        ci = ml.get("top5_ci95") or [None, None]
        bars.append(
            {
                "name": str(name),
                "label": LOCALIZER_NAMES.get(str(name), str(name)),
                "top5_pct": _pct(ml.get("top5")),
                "ci_pct": [_pct(ci[0]), _pct(ci[1])],
                "n": ml.get("n"),
                "chosen": name == localizer.get("chosen"),
            }
        )
    return {
        "rows": table,
        "detection": {"bars": detection, **_source("dl_lstm_ae", load)},
        "localizer": {"bars": bars, "target_pct": target_pct, **_source("dl_localizer", load)},
    }


#: Work-order generators as the screen names them.
GENERATORS = {"template": "template", "llm": "model"}


def history_view(alerts: Sequence[Mapping[str, Any]], tz: str) -> dict[str, Any]:
    """The History view: batch alerts of the main lake, newest first, with counts per year."""
    out = []
    years: dict[str, int] = {}
    for a in sorted(
        alerts,
        key=lambda a: to_utc(a.get("start_ts")) or datetime.min.replace(tzinfo=UTC),
        reverse=True,
    ):
        start, end = to_utc(a.get("start_ts")), to_utc(a.get("end_ts"))
        if start is None:
            continue
        year = str(start.astimezone(ZoneInfo(tz)).year)
        years[year] = years.get(year, 0) + 1
        last = end or to_utc(a.get("last_window_end"))
        cands = [
            str(c["node_id"])
            for c in a.get("gnn_top5") or []
            if isinstance(c, Mapping) and c.get("node_id")
        ]
        loss = number(a.get("est_loss_m3h"))
        out.append(
            {
                "alert_id": str(a.get("alert_id")),
                "year": year,
                "started": fmt_time(start, tz, year=True),
                "ended": "open" if end is None else fmt_time(end, tz, year=True),
                "lasted": None if last is None else fmt_duration((last - start).total_seconds()),
                "area": a.get("area"),
                "ratio": score_ratio(a),
                "loss_m3h": None if loss is None else round(loss, 1),
                "candidate": cands[0] if cands else None,
                "order": GENERATORS.get(str(a.get("work_order_generator"))),
            }
        )
    return {"alerts": out, "years": dict(sorted(years.items()))}


def unavailable_view(now: datetime) -> dict[str, Any]:
    """What the page shows when the server could not build the live view at all."""
    title = "Screen data unavailable"
    return {
        "runner": {"code": "error", "label": title, "detail": "", "live": False},
        "clock": None,
        "banner": {
            "kind": "unknown",
            "title": title,
            "sub": "The server could not build the live view. See its log.",
        },
        "open_alerts": 0,
        "leaks": {"pending": [], "active": [], "failed": []},
        "incident": None,
        "drops": None,
        "analysed": None,
        "charts": None,
        "error": "snapshot failed",
        "generated_at": now,
    }


def live_view(
    *,
    state: Mapping[str, Any],
    alerts: Sequence[Mapping[str, Any]],
    now: datetime,
    cfg: Mapping[str, Any],
    n_pressure: int | None = None,
    lake_error: str | None = None,
    failed_leaks: Sequence[Mapping[str, Any]] = (),
    versions: Sequence[Mapping[str, Any]] = (),
    residuals: Sequence[Mapping[str, Any]] = (),
    scores: Sequence[Mapping[str, Any]] = (),
    orders: Sequence[Mapping[str, Any]] = (),
    distance: Callable[[str, str], float | None] | None = None,
    pipe_ends: Callable[[str], tuple[str, str] | None] | None = None,
) -> dict[str, Any]:
    """Everything the live page shows, from the runner state and the newest lake rows.

    Args:
        state: the runner's ``state.json``.
        alerts: current alerts (``alerts`` view, newest version of each).
        now: wall-clock time of this snapshot (UTC).
        cfg: configuration (``project``, ``dashboard``, ``demo``).
        n_pressure: number of pressure sensors (for the idle banner).
        lake_error: sentence for the screen when the lake could not be read.
        failed_leaks: leaks that vanished from the state without starting.
        versions: ``alert_events`` rows (``alert_id``, ``updated_at``, ``located``).
        residuals: ``features_stream`` windows, oldest first: ``window_end`` + one residual per
            sensor id.
        scores: ``scores`` windows, oldest first (``window_end``, ``score``, ``threshold``).
        orders: ``work_orders`` rows (``alert_id``, ``generator``, ``generated_at``, JSON).
        distance: pipe distance between two junctions (None until the map geometry is built).
        pipe_ends: the two nodes of a pipe (None until the map geometry is built).

    """
    tz = str(cfg["project"]["display_timezone"])
    dash = cfg["dashboard"]
    runner = runner_view(
        state,
        now,
        float(dash["stale_after_s"]),
        float(dash["starting_stale_after_s"]),
        busy=bool(state.get("pending_leaks")),
    )
    if runner["code"] == "starting":
        # the lake still holds the previous replay; the runner wipes it as it starts
        alerts, versions, residuals, scores, orders = [], [], [], [], []
    open_alerts = [a for a in alerts if a.get("status") == "open"]
    current = newest(open_alerts, "start_ts")
    incident = None
    if current is not None:
        mine = [v for v in versions if v.get("alert_id") == current.get("alert_id")]
        incident = incident_view(
            current,
            state.get("leaks") or [],
            mine,
            tz,
            float(dash.get("led_by_share_pct", LED_BY_SHARE_PCT)),
        )
        leak = next(
            (lk for lk in state.get("leaks") or [] if lk.get("leak_id") == incident["leak_id"]),
            None,
        )
        theirs = [o for o in orders if o.get("alert_id") == current.get("alert_id")]
        incident["order"] = order_view(theirs, mine, leak, tz)
        incident["truth"] = (
            None
            if leak is None or distance is None or not incident["candidates"]
            else truth_view(
                leak,
                incident["candidates"],
                incident["loss_now_m3h"],
                distance,
                incident["order"].get("pipes") or (),
                pipe_ends,
            )
        )
    last = residuals[-1] if residuals else None
    drops = None
    if last is not None:
        drops = drops_view(
            last.get("window_end"),
            {k: v for k, v in last.items() if k != "window_end"},
            float(dash["ring_floor_m"]),
            tz,
            [s["id"] for s in incident["sensors"] if s["kind"] == "pressure"] if incident else (),
        )
    return {
        "runner": runner,
        "clock": clock_view(state, cfg["demo"], tz) if state else None,
        "banner": banner_view(runner, open_alerts, n_pressure, lake_error, tz),
        "open_alerts": len(open_alerts),
        "leaks": leaks_view(state, failed_leaks, tz, alerts),
        "incident": incident,
        # above the question box: what the copilot's questions are about, in plain words
        "ask_about": ask_about(incident, tz),
        "drops": drops,
        "analysed": None
        if last is None or (end := to_utc(last.get("window_end"))) is None
        else fmt_time(end, tz),
        "charts": charts_view(
            scores,
            residuals,
            incident,
            state.get("leaks") or [],
            tz,
            float(dash["score_axis_min"]),
        ),
        "error": lake_error,
    }
