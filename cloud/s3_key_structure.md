# S3 Key Structure

Telemetry objects are stored using a date-partitioned key pattern:

```text
telemetry/year=YYYY/month=MM/day=DD/hour=HH/<device_id>_<timestamp>.json
```
