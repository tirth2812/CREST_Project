# Read-only RFID diagnostics

These tools are retained from the source archive. They read PLC inputs for checking reader identity and physical positions; inspect their configured PLC address before running in the laboratory.

- [Verify physical RFID1/RFID2 positions](62_crest_verify_rfid1_rfid2_physical_positions.py) ([guide](62_crest_verify_rfid1_rfid2_physical_positions.py.README.md))
- [Check a single RFID reader](64_crest_single_rfid_reader_check.py) ([guide](64_crest_single_rfid_reader_check.py.README.md))

They are diagnostic utilities, not the final live runtime or robot-control scripts.

## Stage-wise source review

The dual-reader read-only diagnostic no longer draws a discarded camera overlay before rendering the visible image. The single-reader diagnostic already batches the four input words; only its explanatory comments were improved. No polling intervals, word addresses or actuation logic were changed.

## Current Python files

- [`62_crest_verify_rfid1_rfid2_physical_positions.py`](62_crest_verify_rfid1_rfid2_physical_positions.py) — [code guide](62_crest_verify_rfid1_rfid2_physical_positions.py.README.md)
- [`64_crest_single_rfid_reader_check.py`](64_crest_single_rfid_reader_check.py) — [code guide](64_crest_single_rfid_reader_check.py.README.md)
