"""
reconstruct_from_s3.py — rebuild an SD-style CSV from S3-archived telemetry.

When the SD card fails to log a survey (or you want to compare cloud-vs-SD),
this script pulls every JSON message from the S3 bucket in a given time
window and stitches them into the same CSV column order the firmware uses,
so the resulting file plugs straight into analyse.py.

Usage:
    python reconstruct_from_s3.py \
        --start 2026-05-25T09:15:37Z \
        --end   2026-05-25T20:02:46Z \
        --output survey2_reconstructed.csv

Requires:
    pip install boto3
    AWS credentials configured (the same setup the dashboard uses).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
import pandas as pd


# ── Configuration ──
S3_BUCKET = "your-sensornode-telemetry-bucket"
AWS_REGION = "ap-southeast-2"
S3_PREFIX_ROOT = "telemetry/"

# Column order matches the firmware's CSV_HEADER constant exactly.
# Keep this in sync with main.cpp's CSV_HEADER if it ever changes.
CSV_COLUMNS = [
    "timestamp_utc", "timestamp_ms", "fix_type",
    "latitude", "longitude", "altitude_m",
    "satellites", "hdop", "speed_mps", "heading_deg",
    "temperature_c", "humidity_pct", "pressure_hpa", "gas_ohm",
    "wifi_geo_valid", "wifi_geo_lat", "wifi_geo_lon",
    "wifi_geo_accuracy_m", "wifi_geo_age_s",
    "wifi_rssi_dbm", "vbat_v",
]

# Mapping from the MQTT JSON field names (shortened for payload size) to the
# CSV column names. Must mirror publishMQTT() in main.cpp.
JSON_TO_CSV = {
    "ts":          "timestamp_utc",
    "ts_ms":       "timestamp_ms",
    "fix":         "fix_type",
    "lat":         "latitude",
    "lon":         "longitude",
    "alt_m":       "altitude_m",
    "sats":        "satellites",
    "hdop":        "hdop",
    # speed_mps and heading_deg are not currently in the MQTT payload; left
    # empty in reconstructed rows.
    "t_c":         "temperature_c",
    "rh_pct":      "humidity_pct",
    "p_hpa":       "pressure_hpa",
    "gas_ohm":     "gas_ohm",
    "wifi_lat":    "wifi_geo_lat",
    "wifi_lon":    "wifi_geo_lon",
    "wifi_acc":    "wifi_geo_accuracy_m",
    "wifi_age":    "wifi_geo_age_s",
    "rssi_dbm":    "wifi_rssi_dbm",
    "vbat_v":      "vbat_v",
}


def hive_prefixes(start_utc: datetime, end_utc: datetime):
    """Iterate over the Hive-style hour-partition prefixes covering the window."""
    cur = start_utc.replace(minute=0, second=0, microsecond=0)
    while cur <= end_utc:
        yield f"{S3_PREFIX_ROOT}year={cur.year:04d}/month={cur.month:02d}/day={cur.day:02d}/hour={cur.hour:02d}/"
        cur += timedelta(hours=1)


def list_keys_in_range(s3, bucket: str, start_utc: datetime, end_utc: datetime):
    """List every S3 object key in the time-window, across hourly partitions."""
    keys = []
    paginator = s3.get_paginator("list_objects_v2")
    n_prefixes = 0
    for prefix in hive_prefixes(start_utc, end_utc):
        n_prefixes += 1
        n_in_prefix = 0
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                # Filter by S3-side LastModified to avoid pulling adjacent-hour
                # objects that fell on a different partition rounding edge.
                lm = obj["LastModified"]
                if start_utc <= lm <= end_utc:
                    keys.append(obj["Key"])
                    n_in_prefix += 1
        if n_in_prefix:
            print(f"  {prefix}: {n_in_prefix} objects")
    print(f"  scanned {n_prefixes} hour-partitions, {len(keys)} objects in range")
    return keys


def fetch_record(s3, bucket: str, key: str) -> dict | None:
    """Download and parse one JSON object from S3."""
    try:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        return json.loads(body)
    except Exception as e:
        print(f"  !! failed to fetch {key}: {e}")
        return None


def json_to_csv_row(record: dict) -> dict:
    """Translate one MQTT-style JSON record into a CSV row dict."""
    row = {col: "" for col in CSV_COLUMNS}     # blanks for missing fields
    for json_key, csv_col in JSON_TO_CSV.items():
        if json_key in record:
            row[csv_col] = record[json_key]
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", required=True,
                    help="UTC start time, ISO-8601 (e.g. 2026-05-25T09:15:37Z)")
    ap.add_argument("--end", required=True,
                    help="UTC end time, ISO-8601")
    ap.add_argument("--output", required=True, type=Path,
                    help="Output CSV path")
    ap.add_argument("--bucket", default=S3_BUCKET,
                    help=f"S3 bucket (default: {S3_BUCKET})")
    args = ap.parse_args()

    # Parse times. Replace 'Z' with '+00:00' for compatibility with fromisoformat.
    start_utc = datetime.fromisoformat(args.start.replace("Z", "+00:00"))
    end_utc = datetime.fromisoformat(args.end.replace("Z", "+00:00"))

    duration = end_utc - start_utc
    print(f"[range] {start_utc} → {end_utc}  ({duration})")
    print(f"[s3]    bucket={args.bucket} region={AWS_REGION}")

    s3 = boto3.client("s3", region_name=AWS_REGION)

    print("\n[list] enumerating objects in window...")
    keys = list_keys_in_range(s3, args.bucket, start_utc, end_utc)
    if not keys:
        print("  !! no objects found. Check bucket name / time range / region.")
        sys.exit(1)

    print(f"\n[fetch] downloading {len(keys)} objects (this may take a minute)...")
    records = []
    for i, key in enumerate(keys):
        rec = fetch_record(s3, args.bucket, key)
        if rec is not None:
            records.append(rec)
        if (i + 1) % 500 == 0:
            print(f"  fetched {i + 1}/{len(keys)}")
    print(f"  fetched {len(records)} valid records")

    print("\n[build] assembling CSV rows...")
    rows = [json_to_csv_row(r) for r in records]
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)

    # Sort by timestamp_ms so the CSV is monotonic, like the SD log would be.
    # timestamp_ms is the ESP32 millis() counter — monotonic within a session,
    # but may reset between power-cycles. Reset-detection is a TODO.
    df["timestamp_ms"] = pd.to_numeric(df["timestamp_ms"], errors="coerce")
    df = df.sort_values("timestamp_ms", kind="stable").reset_index(drop=True)

    args.output.parent.mkdir(exist_ok=True, parents=True)
    df.to_csv(args.output, index=False)
    print(f"\n[write] {len(df)} rows → {args.output}")
    print("        Ready for analyse.py.")


if __name__ == "__main__":
    main()
