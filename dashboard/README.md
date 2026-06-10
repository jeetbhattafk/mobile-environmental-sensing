# Dashboard

Python Dash dashboard for live monitoring of telemetry archived in Amazon S3.

Install dependencies:

```bash
pip install -r requirements.txt
```

Set the bucket name before running:

```bash
set SENSORNODE_S3_BUCKET=your-bucket-name
python dashboard_final.py
```

On macOS/Linux use `export SENSORNODE_S3_BUCKET=your-bucket-name`.
