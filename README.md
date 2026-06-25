# Plataforma de Luteria Computacional Assistida por IA

Pipeline em Python para gerar, avaliar e ranquear variações de boquilhas STL com foco em:

- acústica simulada: Helmholtz, FFT, centróide espectral, harmônicos;
- aerodinâmica simplificada: fluxo, Reynolds, pressão dinâmica;
- BLC: perda de camada limite, zonas mortas, throat-bore e assimetria;
- FDM: printability, penalização por suporte, garganta crítica, cantos difíceis;
- percepção musical: brilho, resistência, projeção, ataque, estabilidade, altíssimo;
- classificação automática do instrumento: sax alto, tenor, barítono, clarinete, clarinete baixo etc.

## Instalação

```bash
pip install numpy pandas scipy trimesh matplotlib scikit-learn
```

Opcional:

```bash
pip install numpy-stl PythonSLM
```

## Uso rápido

```bash
python run_ai_luthier_pipeline.py ^
  --input_dir "E:\bc_niteroi_rj\boquilhas\STLs" ^
  --work_dir "E:\bc_niteroi_rj\boquilhas\experimento_ia_001" ^
  --percents "3,5,10" ^
  --combine_pairs ^
  --reed_type legere ^
  --reed 3 ^
  --tip_opening 1.10 ^
  --pressure 8750 ^
  --fundamental 220 ^
  --postprocess
```

## Saídas

Na pasta `work_dir` serão gerados:

```text
designspace_variants/
evaluation_results/
evaluation_results_musical/
```

Arquivos principais:

```text
evaluations_all.csv
ranking_best_choices.csv
comparison_matrix.csv
best_choice.json
best_choice_summary.txt
musical_perception_ranking.csv
best_by_instrument.csv
fdm_print_profiles_by_candidate.csv
operation_importance.csv
```

## Índices principais

### IQB
Qualidade acústica/aerodinâmica.

### BLC
Controle de camada limite.

### Printability
Viabilidade de fabricação FDM.

### NMI
Índice técnico final.

### MPS
Musician Perception Score: índice focado na percepção do músico.

### AMS
Acoustic-Musical Score: combinação final para escolher protótipo real.
