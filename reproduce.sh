#!/usr/bin/env bash
# Run the unit tests and every experiment in the order the README lists.
set -euo pipefail

python -m pytest -m "not market_data" -q

python -m exp.exp1_identification
python -m exp.exp2_three_asset_rules
python -m exp.exp3_seven_asset_portfolios
python -m exp.exp4_monthly_updates
