# Dataset de boquilhas e palhetas para simulação

Arquivos criados:

1. `mouthpiece_reference_seed.csv`  
   Tabela inicial de referência comercial de boquilhas por instrumento, marca, modelo e abertura de ponta.

2. `reed_reference_seed.csv`  
   Tabela inicial de palhetas, com massa, módulo flexural, material e frequências modais aproximadas.

3. `boquilha_dataset_schema.csv`  
   Dicionário de campos para estruturar o dataset final.

4. `build_boquilha_similarity_dataset.py`  
   Programa que consolida os resultados exportados pelo visualizador/simulador em um dataset único, calcula similaridade entre boquilhas, clusteriza e aponta a referência comercial mais próxima por abertura de ponta.

Uso:

```cmd
python build_boquilha_similarity_dataset.py --sim_dir "E:\bc_niteroi_rj\boquilhas\resultados" --out dataset_boquilhas
```

Recomendação metodológica:
- rode todas as boquilhas com a mesma palheta, mesma pressão, mesma abertura e mesma fundamental;
- só depois compare IQB, Helmholtz, Reynolds, centróide espectral e fluxo;
- use `similarity_pairs.csv` para encontrar boquilhas simuladas parecidas;
- use `nearest_commercial_refs.csv` para aproximar cada STL de modelos comerciais por abertura.

