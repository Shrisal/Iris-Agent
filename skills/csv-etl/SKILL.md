---
name: csv-etl
description: Safe CSV/JSON ETL conventions (UTF-8-BOM handling, RFC 4180 quoting, explicit encoding).
---

# CSV ETL Skill

1. Always pass `encoding="utf-8-sig"` when reading CSV files that may include a UTF-8 BOM.
2. Always pass `encoding="utf-8", newline=""` when writing CSV files with Python's `csv` module.
3. Validate numeric parsing inside `try/except` and record rejected rows separately.
4. Verify output row counts and header columns after running the pipeline.
