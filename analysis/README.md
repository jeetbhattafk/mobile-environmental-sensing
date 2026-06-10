# Analysis Pipeline

This folder contains the Python post-processing scripts used for spatial analysis and S3 recovery.

Example commands:

```bash
python analyse.py sample_data/sample_record.csv --output-dir output_ft --value-col gas_ohm --idw --loocv
python reconstruct_from_s3.py --bucket your-bucket-name --start 2026-05-25T09:15:37Z --end 2026-05-25T20:02:46Z --output survey_reconstructed.csv
```

Stationary mode currently expects valid GNSS fixes because the script uses the same filtering and UTM projection path as the field-survey analysis.
