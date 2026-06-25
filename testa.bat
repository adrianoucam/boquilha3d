python3 run_ai_luthier_pipeline_v3_table_tip_rails.py ^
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


--------------------- velho
python3 run_ai_luthier_pipeline_v2_closed_facing.py ^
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


------------------
PASSO 1
python3 run_ai_luthier_pipeline.py ^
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


PASSO 2
python3 run_mouthpiece_ai_platform_pipeline_v2_instruments.py ^
  --input_dir "E:\bc_niteroi_rj\boquilhas\STLs" ^
  --work_dir "E:\bc_niteroi_rj\boquilhas\experimento_002" ^
  --percents "3,5,10" ^
  --combine_pairs ^
  --reed_type legere ^
  --reed 3 ^
  --tip_opening 1.10 ^
  --pressure 8750 ^
  --fundamental 220 ^
  --postprocess_fdm

python3 run_generation2_learning_pipeline.py ^
  --evaluations "E:\bc_niteroi_rj\boquilhas\experimento_ia_001\evaluation_results\evaluations_all.csv" ^
  --work_dir "E:\bc_niteroi_rj\boquilhas\experimento_ia_001" ^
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




---------------------------

python3 run_mouthpiece_ai_platform_pipeline.py ^
  --input_dir "E:\bc_niteroi_rj\boquilhas\STLs" ^
  --work_dir "E:\bc_niteroi_rj\boquilhas\experimento_001" ^
  --percents "3,5,10" ^
  --combine_pairs ^
  --reed_type legere ^
  --reed 3 ^
  --tip_opening 1.10 ^
  --pressure 8750 ^
  --fundamental 220 ^
  --copy_best

python3 postprocess_mouthpiece_results_v3_fdm.py ^
  --evaluations "E:\bc_niteroi_rj\boquilhas\experimento_001\evaluation_results\evaluations_all.csv" ^
  --out_dir "avaliacao_nmi_v2_fdm" ^
  --top_n 30

python3 run_mouthpiece_ai_platform_pipeline_v2_instruments.py ^
  --input_dir "E:\bc_niteroi_rj\boquilhas\STLs" ^
  --work_dir "E:\bc_niteroi_rj\boquilhas\experimento_002" ^
  --percents "3,5,10" ^
  --combine_pairs ^
  --reed_type legere ^
  --reed 3 ^
  --tip_opening 1.10 ^
  --pressure 8750 ^
  --fundamental 220 ^
  --postprocess_fdm


----velho




python3 mouthpiece_simulation_viewer_app_v4_blc.py --stl "STLs\tenor_72_0110.stl" --reed_type legere --reed 3 --tip_opening 1.10 --pressure 8750 --fundamental 220
python3 mouthpiece_simulation_viewer_app_v4_blc.py --stl "STLs\CBC_MP_Cave_8_8_mm.stl"  --reed_type legere --reed 3 --tip_opening 1.10 --pressure 8750 --fundamental 220
python3 mouthpiece_simulation_viewer_app_v4_blc.py --stl "STLs\t20basedbync_.stl" --reed_type legere --reed 3 --tip_opening 1.10 --pressure 8750 --fundamental 220
python3 mouthpiece_simulation_viewer_app_v4_blc.py --stl "STLs\Tenor_Perfecto_7.stl" --reed_type legere --reed 3 --tip_opening 1.10 --pressure 8750 --fundamental 220





python3 build_boquilha_similarity_dataset_v2_blc.py --sim_dir "E:\bc_niteroi_rj\boquilhas\resultados" --out dataset_boquilhas_v2
python3 generate_mouthpiece_stl_variants.py --input "STLs\tenor_72_0110.stl" --out_dir "variacoes_tenor_72" --percents "5,10,20"

python3 evaluate_mouthpiece_variants_batch.py   --variants_dir "variacoes_tenor_72"   --out_dir "avaliacao_variacoes_tenor_72"   --reed_type legere   --reed 3   --tip_opening 1.10   --pressure 8750   --fundamental 220   --copy_best

velho

python3 mouthpiece_simulation_viewer_app_v2.py --stl "CBC_MP_Cave_8_8_mm.stl" --reed_type legere --reed 3 --tip_opening 1.8  --pressure 6500 --fundamental 220

python3 mouthpiece_simulation_viewer_app_v2.py --stl "files\t20basedbync_.stl" --reed_type legere --reed 3 --tip_opening 2.04  --pressure 6500 --fundamental 220

python3 mouthpiece_simulation_viewer_app_v2.py --stl "files\Tenor_Perfecto_7.stl" --reed_type legere --reed 3 --tip_opening 1.8 --pressure 6500 --fundamental 220


python mouthpiece_simulation_viewer_app_v3_iqb.py --stl "tenor_72_0110.stl" --reed_type legere --reed 3 --tip_opening 1.10 --pressure 8750 --fundamental 220


python3 mouthpiece_simulation_viewer_app_v2.py --stl "tenor_72_0110.stl" --reed_type legere --reed 3 --tip_opening 1.10 --pressure 6500 --fundamental 220

python3 mouthpiece_simulation_viewer_app_v2.py --stl "wcw_tenor_64_95_l9.stl" --reed_type legere --reed 3 --tip_opening 1.10 --pressure 6500 --fundamental 220



python3 build_boquilha_similarity_dataset.py --sim_dir "E:\bc_niteroi_rj\boquilhas\resultados" --out dataset_boquilhas
