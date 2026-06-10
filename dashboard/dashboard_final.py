# =============================================================================
# Sensor Node Live Dashboard  (v2)
# -----------------------------------------------------------------------------
# Changes from v1:
#   - Incremental S3 polling: tracks a LastModified watermark so steady-state
#     polls only fetch objects newer than the last poll. First poll still does
#     the full 2-hour scan; subsequent polls are typically ~10 GETs/cycle.
#   - Display timestamps in Sydney local time (Australia/Sydney). Internal
#     storage and S3 key partitioning remain UTC.
# =============================================================================

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import boto3
import pandas as pd
from dash import Dash, dcc, html, Input, Output
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ============================ CONFIG =========================================
S3_BUCKET = os.getenv("SENSORNODE_S3_BUCKET", "your-sensornode-telemetry-bucket")
AWS_REGION = os.getenv("AWS_REGION", "ap-southeast-2")
S3_PREFIX_ROOT = "telemetry/"
POLL_INTERVAL_MS = 10_000
SESSION_GAP_MINUTES = 5
INITIAL_LOOKBACK_HOURS = 2
# Safety cap for one-shot historical S3 fetches from the Custom Range inputs.
# Three hours is enough for thesis survey comparison without accidentally scanning
# a large historical archive. Raise this if you intentionally need deeper history.
MAX_CUSTOM_FETCH_HOURS = 3
MAP_HEIGHT = 520
# Parallel S3 GET workers for historical Custom Range loading.
# 16-32 is usually safe for this dashboard use case.
S3_FETCH_WORKERS = 8
DISPLAY_TZ = ZoneInfo("Australia/Sydney")
UTC = timezone.utc

# ============================ S3 CLIENT ======================================
s3 = boto3.client("s3", region_name=AWS_REGION)

# Module-level state for incremental polling.
# Holds the LastModified timestamp of the most recent object successfully
# fetched. On each poll, we only GET objects strictly newer than this.
_watermark: datetime | None = None
# Cache of parsed records keyed by S3 object key, so we never re-parse.
_record_cache: dict[str, dict] = {}
# Hour prefixes already scanned by an on-demand Custom Range request. This
# prevents the same historical window from being re-listed every 10 seconds.
_custom_loaded_prefixes: set[str] = set()


def hive_prefix(dt: datetime) -> str:
    """Build a Hive-style prefix for a given UTC hour."""
    return (
        f"{S3_PREFIX_ROOT}"
        f"year={dt.year:04d}/"
        f"month={dt.month:02d}/"
        f"day={dt.day:02d}/"
        f"hour={dt.hour:02d}/"
    )


def list_objects_for_hour(dt_utc: datetime) -> list[dict]:
    """List all objects under a single UTC-hour Hive prefix."""
    prefix = hive_prefix(dt_utc)
    objects = []
    paginator = s3.get_paginator("list_objects_v2")
    try:
        for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=prefix):
            objects.extend(page.get("Contents", []))
    except Exception as e:
        print(f"[s3] list error for prefix {prefix}: {e}")
    return objects



def floor_to_utc_hour(dt_utc: datetime) -> datetime:
    """Return dt rounded down to the UTC hour."""
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=UTC)
    return dt_utc.astimezone(UTC).replace(minute=0, second=0, microsecond=0)


def iter_utc_hours(start_utc: datetime, end_utc: datetime) -> list[datetime]:
    """Inclusive list of UTC hour starts touched by [start_utc, end_utc]."""
    start_hour = floor_to_utc_hour(start_utc)
    end_hour = floor_to_utc_hour(end_utc)
    hours = []
    h = start_hour
    while h <= end_hour:
        hours.append(h)
        h += timedelta(hours=1)
    return hours


def parse_custom_range_utc(custom_start, custom_end):
    """
    Parse Custom Range text boxes as Sydney local time and return UTC datetimes.

    Returns (start_utc, end_utc, error_message). If parsing succeeds,
    error_message is None.
    """
    if not custom_start or not custom_end:
        return None, None, "Enter both custom start and end times."

    try:
        start_local = pd.to_datetime(custom_start)
        end_local = pd.to_datetime(custom_end)
    except Exception:
        return None, None, "Could not parse custom range. Use YYYY-MM-DD HH:MM."

    if pd.isna(start_local) or pd.isna(end_local):
        return None, None, "Could not parse custom range. Use YYYY-MM-DD HH:MM."

    if start_local.tzinfo is None:
        start_local = start_local.tz_localize(DISPLAY_TZ)
    else:
        start_local = start_local.tz_convert(DISPLAY_TZ)

    if end_local.tzinfo is None:
        end_local = end_local.tz_localize(DISPLAY_TZ)
    else:
        end_local = end_local.tz_convert(DISPLAY_TZ)

    start_utc = start_local.tz_convert(UTC).to_pydatetime()
    end_utc = end_local.tz_convert(UTC).to_pydatetime()

    if end_utc <= start_utc:
        return None, None, "Custom end time must be after custom start time."

    span_hours = (end_utc - start_utc).total_seconds() / 3600.0
    if span_hours > MAX_CUSTOM_FETCH_HOURS:
        return (
            None,
            None,
            f"Custom range is {span_hours:.1f} hours. The current safety cap "
            f"is {MAX_CUSTOM_FETCH_HOURS} hours; increase "
            "MAX_CUSTOM_FETCH_HOURS if you really want to scan deeper history.",
        )

    return start_utc, end_utc, None


def dataframe_from_record_cache() -> pd.DataFrame:
    """Convert the module-level record cache into the dashboard DataFrame."""
    if not _record_cache:
        return pd.DataFrame()

    df = pd.DataFrame(list(_record_cache.values()))

    # Cloud firmware JSON uses "fix"; some dashboard code expects "fix_type".
    if "fix_type" not in df.columns and "fix" in df.columns:
        df["fix_type"] = df["fix"]

    if "ingest_ts_ms" not in df.columns:
        return pd.DataFrame()

    df["timestamp_utc"] = pd.to_datetime(df["ingest_ts_ms"], unit="ms", utc=True)
    df["timestamp_local"] = df["timestamp_utc"].dt.tz_convert(DISPLAY_TZ)
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    return df



def fetch_s3_range(start_utc: datetime, end_utc: datetime) -> tuple[int, int, int]:
    """
    One-shot historical S3 fetch for the selected Custom Range.

    Returns (new_records_fetched, objects_seen, prefixes_scanned). Records are
    added to the same cache used by the live dashboard, but this function does
    not move the live LastModified watermark.

    This version fetches S3 objects concurrently. Without this, a 1-2 hour
    1 Hz survey can require thousands of serial get_object() calls, which can
    cause Dash to report: "Callback failed: the server did not respond".
    """
    global _record_cache, _custom_loaded_prefixes

    new_records = 0
    objects_seen = 0
    prefixes_scanned = 0

    def read_one_object(obj: dict):
        key = obj["Key"]
        try:
            resp = s3.get_object(Bucket=S3_BUCKET, Key=key)
            payload = json.loads(resp["Body"].read())

            if payload.get("ingest_ts_ms") is None:
                return None

            return key, payload

        except Exception as e:
            print(f"[s3] failed to read historical object {key}: {e}")
            return None

    for hour in iter_utc_hours(start_utc, end_utc):
        prefix = hive_prefix(hour)

        if prefix in _custom_loaded_prefixes:
            continue

        prefixes_scanned += 1
        objects = list_objects_for_hour(hour)
        objects_seen += len(objects)

        to_fetch = [obj for obj in objects if obj["Key"] not in _record_cache]

        if not to_fetch:
            _custom_loaded_prefixes.add(prefix)
            continue

        print(
            f"[s3] historical fetch: {prefix} -> "
            f"{len(to_fetch):,} object(s), workers={S3_FETCH_WORKERS}"
        )

        completed = 0
        with ThreadPoolExecutor(max_workers=S3_FETCH_WORKERS) as executor:
            futures = [executor.submit(read_one_object, obj) for obj in to_fetch]

            for future in as_completed(futures):
                result = future.result()
                completed += 1

                if completed % 500 == 0:
                    print(f"[s3] historical fetch progress: {completed:,}/{len(to_fetch):,}")

                if result is None:
                    continue

                key, payload = result
                if key not in _record_cache:
                    _record_cache[key] = payload
                    new_records += 1

        _custom_loaded_prefixes.add(prefix)

    print(
        f"[s3] historical fetch done: scanned={prefixes_scanned}, "
        f"seen={objects_seen:,}, added={new_records:,}"
    )

    return new_records, objects_seen, prefixes_scanned



def poll_s3_incremental(trim_old: bool = True) -> pd.DataFrame:
    """
    Fetch new objects since the last poll.

    First call: scans the last INITIAL_LOOKBACK_HOURS of S3 (cold start).
    Subsequent calls: only fetches objects with LastModified > watermark.
    Set trim_old=False while Custom Range is active so historical records that
    were fetched on demand are not immediately discarded.
    """
    global _watermark, _record_cache

    now_utc = datetime.now(UTC)

    # Build the list of hour-prefixes to scan.
    if _watermark is None:
        # Cold start: full lookback.
        hours = [now_utc - timedelta(hours=h)
                 for h in range(INITIAL_LOOKBACK_HOURS + 1)]
    else:
        # Warm: scan from the watermark's hour up to now (usually 1-2 hours).
        # Add a 1-hour safety margin to handle clock drift / boundary objects.
        start = _watermark - timedelta(hours=1)
        hours_diff = int((now_utc - start).total_seconds() // 3600) + 1
        hours = [start + timedelta(hours=h) for h in range(hours_diff + 1)]

    all_objs = []
    seen_hour_prefixes = set()
    for h in hours:
        prefix = hive_prefix(h)
        if prefix in seen_hour_prefixes:
            continue
        seen_hour_prefixes.add(prefix)
        all_objs.extend(list_objects_for_hour(h))

    # Filter to genuinely-new objects. Track the newest listed LastModified even
    # for objects already present in cache; this avoids a cold-start loop if a
    # Custom Range fetch already loaded recent objects before the live poll.
    new_objs = []
    newest_lm = _watermark
    for obj in all_objs:
        if newest_lm is None or obj["LastModified"] > newest_lm:
            newest_lm = obj["LastModified"]

        key = obj["Key"]
        if key in _record_cache:
            continue  # already parsed
        if _watermark is not None and obj["LastModified"] <= _watermark:
            continue  # older than watermark
        new_objs.append(obj)

    # Fetch and parse new objects.
    for obj in new_objs:
        try:
            resp = s3.get_object(Bucket=S3_BUCKET, Key=obj["Key"])
            payload = json.loads(resp["Body"].read())
            _record_cache[obj["Key"]] = payload
            if newest_lm is None or obj["LastModified"] > newest_lm:
                newest_lm = obj["LastModified"]
        except Exception as e:
            print(f"[s3] failed to read {obj['Key']}: {e}")

    if newest_lm is not None:
        _watermark = newest_lm

    if not _record_cache:
        return pd.DataFrame()

    # Trim the cache to objects within the last INITIAL_LOOKBACK_HOURS+1 so it
    # doesn't grow unbounded across a long-running dashboard session. Historical
    # Custom Range records are kept while Custom Range is active.
    if trim_old:
        cutoff_ms = (now_utc - timedelta(hours=INITIAL_LOOKBACK_HOURS + 1)).timestamp() * 1000
        fresh = {k: v for k, v in _record_cache.items()
                 if v.get("ingest_ts_ms", 0) >= cutoff_ms}
        if len(fresh) != len(_record_cache):
            _record_cache = fresh

    return dataframe_from_record_cache()


# ============================ SESSION DETECTION ==============================
def detect_current_session(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    gap = timedelta(minutes=SESSION_GAP_MINUTES)
    diffs = df["timestamp_utc"].diff()
    session_breaks = diffs > gap
    if not session_breaks.any():
        return df
    last_break_idx = session_breaks[session_breaks].index[-1]
    return df.iloc[last_break_idx:].reset_index(drop=True)


# ============================ WINDOW FILTERING ===============================
def filter_by_window(df: pd.DataFrame, window: str,
                     custom_start=None, custom_end=None) -> pd.DataFrame:
    if df.empty:
        return df
    now_utc = datetime.now(UTC)
    if window == "5min":
        return df[df["timestamp_utc"] >= now_utc - timedelta(minutes=5)]
    elif window == "30min":
        return df[df["timestamp_utc"] >= now_utc - timedelta(minutes=30)]
    elif window == "session":
        return detect_current_session(df)
    elif window == "custom":
        start_utc, end_utc, err = parse_custom_range_utc(custom_start, custom_end)
        if err:
            return df.iloc[0:0]
        return df[(df["timestamp_utc"] >= start_utc) &
                  (df["timestamp_utc"] <= end_utc)]
    return df



# ============================ LIVE MAP HELPERS ===============================
def blank_figure(message: str, height: int) -> go.Figure:
    """Return a consistent empty-state figure for the dashboard."""
    fig = go.Figure()
    fig.update_layout(
        annotations=[dict(text=message,
                          xref="paper", yref="paper",
                          x=0.5, y=0.5, showarrow=False,
                          font=dict(size=18))],
        height=height,
        margin=dict(t=30, b=30, l=30, r=30),
    )
    return fig


def prepare_map_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only samples that can be plotted on the live map.

    Expected firmware/S3 fields are lat and lon. If fix_type exists, fix_type=0
    is treated as no GNSS fix and is removed from the map.
    """
    if df.empty or "lat" not in df.columns or "lon" not in df.columns:
        return pd.DataFrame()

    out = df.copy()
    out["lat"] = pd.to_numeric(out["lat"], errors="coerce")
    out["lon"] = pd.to_numeric(out["lon"], errors="coerce")
    out = out.dropna(subset=["lat", "lon"])

    out = out[out["lat"].between(-90, 90) & out["lon"].between(-180, 180)]
    out = out[~((out["lat"].abs() < 1e-9) & (out["lon"].abs() < 1e-9))]

    if "fix_type" in out.columns:
        fix_type = pd.to_numeric(out["fix_type"], errors="coerce")
        if fix_type.notna().any():
            out = out[fix_type > 0]

    numeric_cols = ["t_c", "rh_pct", "p_hpa", "gas_ohm", "sats", "hdop"]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "gas_ohm" in out.columns:
        out["gas_kohm"] = out["gas_ohm"] / 1000.0

    return out.reset_index(drop=True)


def build_live_map_figure(df: pd.DataFrame) -> go.Figure:
    """Build the live GNSS/sensor map from the selected dashboard window."""
    map_df = prepare_map_dataframe(df)
    if map_df.empty:
        return blank_figure("No valid GNSS positions in selected window.", MAP_HEIGHT)

    center = {
        "lat": float(map_df["lat"].mean()),
        "lon": float(map_df["lon"].mean()),
    }

    hover_cols = [
        c for c in [
            "timestamp_local", "t_c", "rh_pct", "p_hpa", "gas_kohm",
            "sats", "hdop", "fix_type"
        ]
        if c in map_df.columns
    ]

    labels = {
        "lat": "Latitude",
        "lon": "Longitude",
        "t_c": "Temp (°C)",
        "rh_pct": "RH (%)",
        "p_hpa": "Pressure (hPa)",
        "gas_kohm": "Gas (kΩ)",
        "sats": "Satellites",
        "hdop": "HDOP",
        "fix_type": "Fix type",
    }

    color_col = "gas_kohm" if "gas_kohm" in map_df.columns else None

    if hasattr(px, "scatter_map"):
        fig = px.scatter_map(
            map_df,
            lat="lat",
            lon="lon",
            color=color_col,
            color_continuous_scale="Viridis",
            hover_data=hover_cols,
            labels=labels,
            center=center,
            zoom=16,
            height=MAP_HEIGHT,
            map_style="open-street-map",
        )
        fig.update_layout(map=dict(center=center, zoom=16))
    else:
        fig = px.scatter_mapbox(
            map_df,
            lat="lat",
            lon="lon",
            color=color_col,
            color_continuous_scale="Viridis",
            hover_data=hover_cols,
            labels=labels,
            center=center,
            zoom=16,
            height=MAP_HEIGHT,
            mapbox_style="open-street-map",
        )
        fig.update_layout(mapbox=dict(center=center, zoom=16))

    fig.update_traces(marker=dict(size=9, opacity=0.85))
    fig.update_layout(
        margin=dict(t=10, b=10, l=10, r=10),
        coloraxis_colorbar=dict(title="Gas (kΩ)"),
        # Keeps the user's manual zoom/pan when the dashboard updates.
        uirevision="preserve-live-map-camera",
    )
    return fig


# ============================ DASH LAYOUT ====================================
app = Dash(__name__)
app.title = "Sensor Node Live Dashboard"

app.layout = html.Div(
    style={"fontFamily": "system-ui, sans-serif", "padding": "20px",
           "maxWidth": "1200px", "margin": "auto"},
    children=[
        html.H1("Sensor Node Live Dashboard"),
        html.Div("All times shown in Sydney local time (AEST/AEDT).",
                 style={"color": "#666", "marginBottom": "10px",
                        "fontSize": "13px"}),
        html.Div(id="status-row",
                 style={"padding": "10px", "background": "#f4f4f4",
                        "borderRadius": "6px", "marginBottom": "15px"}),

        html.Div([
            html.Label("Time window:", style={"fontWeight": "bold",
                                              "marginRight": "10px"}),
            dcc.RadioItems(
                id="window-selector",
                options=[
                    {"label": "Last 5 min", "value": "5min"},
                    {"label": "Last 30 min", "value": "30min"},
                    {"label": "Entire session (default)", "value": "session"},
                    {"label": "Custom range", "value": "custom"},
                ],
                value="session",
                inline=True,
                labelStyle={"marginRight": "20px"},
            ),
        ], style={"marginBottom": "15px"}),

        html.Div([
            html.Label("Custom range (Sydney local time): "),
            dcc.Input(id="custom-start", type="text",
                      placeholder="YYYY-MM-DD HH:MM",
                      style={"marginRight": "10px"}),
            dcc.Input(id="custom-end", type="text",
                      placeholder="YYYY-MM-DD HH:MM"),
        ], id="custom-range-row", style={"display": "none",
                                          "marginBottom": "8px"}),

        html.Div(id="history-status-row",
                 style={"color": "#666", "fontSize": "13px",
                        "marginBottom": "15px"}),

        html.H2("Live Spatial Map", style={"marginTop": "20px"}),
        html.Div("Valid GNSS samples are shown as coloured points. Colour is gas resistance in kΩ.",
                 style={"color": "#666", "marginBottom": "8px",
                        "fontSize": "13px"}),
        dcc.Graph(
            id="live-map",
            style={"height": f"{MAP_HEIGHT}px"},
            config={"scrollZoom": True, "displaylogo": False},
        ),

        html.H2("Live Time Series", style={"marginTop": "25px"}),
        dcc.Graph(id="timeseries-plot", style={"height": "800px"}),

        dcc.Store(id="raw-data-store"),
        dcc.Interval(id="poll-interval",
                     interval=POLL_INTERVAL_MS,
                     n_intervals=0),
    ],
)


# ============================ CALLBACKS ======================================
@app.callback(
    Output("raw-data-store", "data"),
    Output("history-status-row", "children"),
    Input("poll-interval", "n_intervals"),
    Input("window-selector", "value"),
    Input("custom-start", "value"),
    Input("custom-end", "value"),
)
def poll_s3(_n, window, custom_start, custom_end):
    history_status = ""

    if window == "custom":
        start_utc, end_utc, err = parse_custom_range_utc(custom_start, custom_end)

        if err:
            df = dataframe_from_record_cache()
            history_status = err
        else:
            print(
                f"[dash] Custom Range request: {start_utc.isoformat()} -> {end_utc.isoformat()}",
                flush=True,
            )

            new_records, objects_seen, prefixes_scanned = fetch_s3_range(start_utc, end_utc)
            df = dataframe_from_record_cache()

            start_local = pd.Timestamp(start_utc).tz_convert(DISPLAY_TZ).strftime("%Y-%m-%d %H:%M")
            end_local = pd.Timestamp(end_utc).tz_convert(DISPLAY_TZ).strftime("%Y-%m-%d %H:%M")

            if prefixes_scanned == 0:
                history_status = (
                    f"Custom range {start_local} → {end_local} is already loaded "
                    "from S3 cache for this dashboard session."
                )
            else:
                history_status = (
                    f"Custom range {start_local} → {end_local}: scanned "
                    f"{prefixes_scanned} S3 hour-prefix(es), saw {objects_seen:,} "
                    f"object(s), added {new_records:,} new record(s)."
                )

    else:
        df = poll_s3_incremental(trim_old=True)

    if df.empty:
        return None, history_status

    # Important: only send the selected window to the browser.
    # Sending the full cache through dcc.Store can blank or freeze the dashboard.
    out_df = filter_by_window(df, window, custom_start, custom_end)

    if out_df.empty:
        if history_status:
            history_status += " No records matched the selected time window after filtering."
        return None, history_status

    print(
        f"[dash] Sending {len(out_df):,} selected records to browser.",
        flush=True,
    )

    out = out_df.copy()
    out["timestamp_utc"] = out["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    out["timestamp_local"] = out["timestamp_local"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return out.to_dict("records"), history_status


@app.callback(
    Output("custom-range-row", "style"),
    Input("window-selector", "value"),
)
def toggle_custom_range(window):
    if window == "custom":
        return {"display": "block", "marginBottom": "15px"}
    return {"display": "none", "marginBottom": "15px"}


@app.callback(
    Output("timeseries-plot", "figure"),
    Output("status-row", "children"),
    Input("raw-data-store", "data"),
    Input("window-selector", "value"),
    Input("custom-start", "value"),
    Input("custom-end", "value"),
)
def update_plots(raw_data, window, custom_start, custom_end):
    poll_time_local = datetime.now(DISPLAY_TZ).strftime("%H:%M:%S")

    if not raw_data:
        fig = blank_figure("Waiting for telemetry from S3...", 800)
        return fig, f"No data yet. Last polled: {poll_time_local}"

    df = pd.DataFrame(raw_data)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df["timestamp_local"] = pd.to_datetime(df["timestamp_local"]).dt.tz_localize(DISPLAY_TZ)
    df = filter_by_window(df, window, custom_start, custom_end)

    if df.empty:
        fig = blank_figure("No samples in selected window.", 800)
        return fig, f"Window is empty. Last polled: {poll_time_local}"

    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=("Temperature (°C)", "Relative Humidity (%)",
                        "Pressure (hPa)", "Gas Resistance (kΩ)"),
    )

    metrics = [
        ("t_c", 1, "tomato"),
        ("rh_pct", 2, "royalblue"),
        ("p_hpa", 3, "darkgreen"),
        ("gas_ohm", 4, "purple"),
    ]
    for col, row, color in metrics:
        if col not in df.columns:
            continue
        y = df[col]
        if col == "gas_ohm":
            y = y / 1000.0
        fig.add_trace(
            go.Scatter(x=df["timestamp_local"], y=y,
                       mode="lines+markers",
                       name=col,
                       line=dict(color=color, width=1.5),
                       marker=dict(size=4)),
            row=row, col=1,
        )

    fig.update_layout(
        height=800,
        showlegend=False,
        margin=dict(t=40, b=40, l=60, r=20),
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="Time (Sydney local)", row=4, col=1)

    latest = df.iloc[-1]
    last_local = pd.to_datetime(latest["timestamp_local"]).strftime("%H:%M:%S")
    status = html.Div([
        html.Span(f"Samples in window: {len(df):,}",
                  style={"marginRight": "20px", "fontWeight": "bold"}),
        html.Span(f"Latest: T={latest.get('t_c', 0):.2f}°C  "
                  f"RH={latest.get('rh_pct', 0):.1f}%  "
                  f"P={latest.get('p_hpa', 0):.1f} hPa  "
                  f"Gas={latest.get('gas_ohm', 0)/1000:.1f} kΩ  "
                  f"Sats={latest.get('sats', 'n/a')}",
                  style={"marginRight": "20px"}),
        html.Span(f"Last sample: {last_local} | Polled: {poll_time_local}",
                  style={"color": "#666"}),
    ])
    return fig, status



@app.callback(
    Output("live-map", "figure"),
    Input("raw-data-store", "data"),
    Input("window-selector", "value"),
    Input("custom-start", "value"),
    Input("custom-end", "value"),
)
def update_live_map(raw_data, window, custom_start, custom_end):
    if not raw_data:
        return blank_figure("Waiting for telemetry from S3...", MAP_HEIGHT)

    df = pd.DataFrame(raw_data)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df["timestamp_local"] = pd.to_datetime(df["timestamp_local"]).dt.tz_localize(DISPLAY_TZ)
    df = filter_by_window(df, window, custom_start, custom_end)

    if df.empty:
        return blank_figure("No samples in selected window.", MAP_HEIGHT)

    return build_live_map_figure(df)


# ============================ MAIN ===========================================
if __name__ == "__main__":
    print(f"Starting dashboard. Bucket: {S3_BUCKET}, region: {AWS_REGION}")
    print(f"Polling every {POLL_INTERVAL_MS / 1000:.0f} seconds.")
    print(f"Display timezone: {DISPLAY_TZ}")
    print("Open http://127.0.0.1:8050 in your browser.")
    app.run(debug=False, host="127.0.0.1", port=8050)
