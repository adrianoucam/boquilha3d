# Geração 2 Orientada por Aprendizado

Copie estes scripts para a mesma pasta do pipeline anterior.

## Uso recomendado

```cmd
python run_generation2_learning_pipeline.py ^
  --evaluations "E:\bc_niteroi_rj\boquilhas\experimento_ia_001\evaluation_results\evaluations_all.csv" ^
  --work_dir "E:\bc_niteroi_rj\boquilhas\experimento_ia_002_gen2" ^
  --top_k_seeds 5 ^
  --percents "6,8,10,12,15" ^
  --combine_pairs ^
  --smart_pairs ^
  --reed_type legere ^
  --reed 3 ^
  --tip_opening 1.10 ^
  --pressure 8750 ^
  --fundamental 220 ^
  --copy_best
```

## Operações novas

- rollover_baffle_refined
- step_baffle_refined
- wedge_baffle
- inverse_wedge_baffle
- elliptical_throat
- hyperbolic_throat
- hybrid_oval_horseshoe_chamber
- blc_chamber_texture
- blc_rail_micro_radius
- parabolic_rollover_combo
- oval_venturi_refined

## Hipótese musical

- wedge/step: mais brilho, ataque, projeção e altíssimo;
- inverse wedge: mais escuro e redondo;
- rollover refinado: equilíbrio;
- throat elíptica: foco;
- throat hiperbólica: menor perda BLC;
- câmara oval + horseshoe: corpo com projeção;
- textura BLC: limpeza do fluxo, usar baixo percentual.
