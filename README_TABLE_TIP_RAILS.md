# Patch Mesa + Tip + Trilhos com Facing Elíptico

Este patch usa as fórmulas do `MouthpieceFacingCalculator` para aplicar uma curva elíptica real ao facing:

```text
glass_gauge = offset_x - a*cos(t)
feeler = (b + b*sin(t)) / (2 / 0.03937)
```

A curva é normalizada para:

```text
ponta = tip_opening_mm
break/facing_length = 0 mm
após facing_length = mesa reta
```

## Arquivos

```text
mouthpiece_table_tip_rail_tools.py
apply_table_tip_rail_refinement_batch.py
run_ai_luthier_pipeline_v3_table_tip_rails.py
run_generation2_learning_pipeline_v3_table_tip_rails.py
```

## Uso para geração normal

```cmd
python run_ai_luthier_pipeline_v3_table_tip_rails.py ^
  --input_dir "E:\bc_niteroi_rj\boquilhas\STLs" ^
  --work_dir "E:\bc_niteroi_rj\boquilhas\experimento_v3_table" ^
  --percents "3,5,10" ^
  --combine_pairs ^
  --facing_length 25 ^
  --base_tip_opening 1.10 ^
  --facing_ellipse_a 200 ^
  --facing_ellipse_b 200 ^
  --table_side auto ^
  --rail_micro_radius 0.18 ^
  --reed_type legere ^
  --reed 3 ^
  --tip_opening 1.10 ^
  --pressure 8750 ^
  --fundamental 220 ^
  --postprocess
```

## Uso para Geração 2

```cmd
python run_generation2_learning_pipeline_v3_table_tip_rails.py ^
  --evaluations "E:\bc_niteroi_rj\boquilhas\experimento_ia_001\evaluation_results\evaluations_all.csv" ^
  --work_dir "E:\bc_niteroi_rj\boquilhas\experimento_gen2_table" ^
  --top_k_seeds 5 ^
  --percents "6,8,10,12,15" ^
  --combine_pairs ^
  --smart_pairs ^
  --facing_length 25 ^
  --base_tip_opening 1.10 ^
  --facing_ellipse_a 200 ^
  --facing_ellipse_b 200 ^
  --table_side auto ^
  --rail_micro_radius 0.18 ^
  --reed_type legere ^
  --reed 3 ^
  --tip_opening 1.10 ^
  --pressure 8750 ^
  --fundamental 220 ^
  --copy_best
```

## Se a mesa ficar para o lado errado

Rode novamente com:

```cmd
--table_direction 1
```

ou force o lado:

```cmd
--table_side floor
```

ou

```cmd
--table_side roof
```
