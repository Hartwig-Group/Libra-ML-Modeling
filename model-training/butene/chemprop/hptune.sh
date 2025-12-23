uv run --directory /global/cfs/projectdirs/m636/nhadler/projects/Libra-ML-Modeling/ chemprop hpopt \
    --data-path /global/cfs/projectdirs/m636/nhadler/projects/Libra-ML-Modeling/model-training/butene/chemprop/data/splits-csv/combined-0.csv \
    --task-type regression \
    --loss-function mse \
    --descriptors-path /global/cfs/projectdirs/m636/nhadler/projects/Libra-ML-Modeling/model-training/butene/chemprop/data/splits-npz/reaction_conditions-0.npz \
    --splits-column split \
    --hpopt-save-dir /global/cfs/projectdirs/m636/nhadler/projects/Libra-ML-Modeling/model-training/butene/chemprop/hp-tuning \
    --raytune-use-gpu 

