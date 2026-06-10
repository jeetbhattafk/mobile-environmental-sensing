# Mobile Environmental Sensing

This repository supports a Master's thesis project on a hand-carried mobile environmental sensing system for relative spatial mapping.

## Contents

- `firmware/` — ESP32 PlatformIO firmware for sensing, GNSS geotagging, SD logging, and MQTT publishing.
- `dashboard/` — Python Dash dashboard for live monitoring from Amazon S3.
- `analysis/` — Python post-processing scripts for S3 reconstruction, kriging, IDW comparison, and validation.
- `cloud/` — AWS IoT Core and Amazon S3 configuration templates.
- `sample_data/` — example CSV and JSON records documenting the telemetry schema.
- `figures/` — exported thesis figures and reproduction notes.

## Security Notice

This repository intentionally excludes WiFi passwords, AWS IoT private keys, device certificates, API keys, and deployment-specific configuration files. Template files use placeholders where required.

## Basic Workflow

1. Copy `firmware/include/secrets.example.h` to `firmware/include/secrets.h` and fill in local credentials.
2. Build and flash the firmware with PlatformIO.
3. Configure AWS IoT Core and S3 using the templates in `cloud/`.
4. Run the dashboard from `dashboard/`.
5. Reconstruct or analyse survey data using the scripts in `analysis/`.
