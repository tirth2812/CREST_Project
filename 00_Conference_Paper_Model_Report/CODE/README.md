# Code guide

## Stage-wise source review

`crest_conference_full_report.py` audits saved data, checkpoints and recorded metrics; `make_crest_graphs.py` generates charts from recorded CSVs. CSV parsing now streams rows. Historical report tools may still require original lab paths and missing logs; the old Phase 40 path remains a historical provenance reference.

## Current Python files

- [`crest_conference_full_report.py`](crest_conference_full_report.py) — [code guide](crest_conference_full_report.py.README.md)
- [`make_crest_graphs.py`](make_crest_graphs.py) — [code guide](make_crest_graphs.py.README.md)
