#!/bin/bash
# Build every table and figure of the paper from the released records into paper_outputs/ (CPU, a few seconds; needs
# numpy and matplotlib only).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p paper_outputs
python paper/select_checkpoints.py --md paper_outputs/selection.md > /dev/null
python paper/main_table.py --md paper_outputs/table1.md --prov paper_outputs/table1_provenance.md
python paper/table2_ablation.py --md paper_outputs/table2.md
python paper/noenergy_tasks.py --md paper_outputs/noenergy_tasks.md
python paper/table3_efficiency.py --md paper_outputs/table3.md
python paper/fig2_dynamics.py --out paper_outputs/fig2
python paper/fig3_energy.py --out paper_outputs/fig3
