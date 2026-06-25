# Atualização: STL fechado + Mesa reta + Facing elíptico

Arquivos novos:

- `mouthpiece_mesh_facing_tools.py`
- `generate_mouthpiece_designspace_variants_v3_closed_facing.py`
- `generate_mouthpiece_generation2_learning_v3_closed_facing.py`
- `run_ai_luthier_pipeline_v2_closed_facing.py`
- `run_generation2_learning_pipeline_v2_closed_facing.py`

## O que mudou

1. Todo STL exportado passa por reparo não-voxel:
   - remove faces duplicadas;
   - remove faces degeneradas;
   - remove vértices soltos;
   - corrige normais/winding/inversão;
   - tenta `fill_holes`;
   - opcionalmente usa `pymeshfix`, sem voxelização.

2. Cada STL exportado grava um relatório lateral:

```text
nome_da_boquilha.stl.mesh_quality.json
```

com:

```text
is_watertight
is_volume
open_edges_count
nonmanifold_edges_count
overused_edges_count_gt_2
```

3. A região da mesa é protegida:
   - da ponta até `--facing_length`: curva de facing;
   - depois de `--facing_length`: mesa reta, sem deformação.

4. As operações de facing agora usam curva elíptica:

```text
x = 0 mm na ponta
x = facing_length no ponto de inflexão
abertura = tip_opening na ponta
abertura = 0 no ponto de inflexão
mesa = reta após o ponto de inflexão
```

## Uso Geração 1

```cmd
python run_ai_luthier_pipeline_v2_closed_facing.py ^
  --input_dir "E:\bc_niteroi_rj\boquilhas\STLs" ^
  --work_dir "E:\bc_niteroi_rj\boquilhas\experimento_closed_facing" ^
  --percents "3,5,10" ^
  --combine_pairs ^
  --reed_type legere ^
  --reed 3 ^
  --tip_opening 1.10 ^
  --pressure 8750 ^
  --fundamental 220 ^
  --facing_length 25 ^
  --base_tip_opening 1.10 ^
  --postprocess
```

## Uso Geração 2

```cmd
python run_generation2_learning_pipeline_v2_closed_facing.py ^
  --evaluations "E:\bc_niteroi_rj\boquilhas\experimento_ia_001\evaluation_results\evaluations_all.csv" ^
  --work_dir "E:\bc_niteroi_rj\boquilhas\experimento_ia_002_closed_facing" ^
  --top_k_seeds 5 ^
  --percents "6,8,10,12,15" ^
  --combine_pairs ^
  --smart_pairs ^
  --reed_type legere ^
  --reed 3 ^
  --tip_opening 1.10 ^
  --pressure 8750 ^
  --fundamental 220 ^
  --facing_length 25 ^
  --base_tip_opening 1.10 ^
  --copy_best
```

## Parâmetros importantes

- `--facing_length`: distância da ponta até o ponto de inflexão/facing break, em mm.
- `--base_tip_opening`: abertura base na ponta, em mm.
- `--no_table_protection`: desativa proteção da mesa reta.
- `--no_repair_on_export`: exporta sem reparo não-voxel.
- `--no_meshfix`: não tenta usar PyMeshFix.

## Sobre a planilha

A planilha usa uma construção elíptica para relacionar abertura, distância e ponto de contato.
Nesta versão, a mesma lógica foi implementada como curva elíptica tangente à mesa:

```text
facing_curve(x) = tip_opening * (1 - sqrt(1 - (1 - x / facing_length)^2))
```

Assim:

```text
na ponta: abertura = tip_opening
no ponto de inflexão: abertura = 0
após o ponto de inflexão: mesa reta
```
