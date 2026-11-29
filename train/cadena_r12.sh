#!/bin/bash
# Cadena en la PC: espera R11 -> maestro de 2.ª generación -> R12 (CV + full) -> ensamble adaptativo -> CSV (sin enviar)
cd "$(dirname "$0")/.." && export PATH=~/burrosmx-hackathon/.venv/bin:$PATH
until [ -f train/runs/r11.done ]; do sleep 60; done
P2="$(cat train/runs/maestro_pool.txt) r10_moe_distill r11_moe_distill_s9 r11_operator_distill r11_warp_distill r11_dilated_distill r11_pyramid_distill"
echo $P2 > train/runs/maestro2_pool.txt
for f in 0 1 2; do python -u train/maestro.py --out maestro2 --fold $f --names $P2; done > train/runs/maestro2.out 2>&1
python -u train/maestro.py --out maestro2 --full --names $P2 >> train/runs/maestro2.out 2>&1
python -u train/ronda12.py > train/runs/ronda12.out 2>&1
python -u train/ronda12.py --mode full > train/runs/full_r12.out 2>&1
python -u train/adaptativo_r8.py > train/runs/adapt_r12.out 2>&1 && python -u train/adaptativo_r8.py --submission train/runs/r8_final_plan.json >> train/runs/adapt_r12.out 2>&1
touch train/runs/r12.done
