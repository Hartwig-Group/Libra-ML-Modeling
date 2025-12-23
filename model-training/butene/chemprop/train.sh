for split in $(seq "$1" "$2")
do
if [ -f "models/split_${split}/model_0/test_predictions.csv" ]; then
    echo "Skipping split ${split} - predictions already exist"
    continue
fi
    uv run chemprop train \
        --data-path data/splits-csv/combined-${split}.csv \
        --task-type regression \
        --loss-function mse \
        --output-dir models/split_${split}/ \
        --descriptors-path data/splits-npz/reaction_conditions-${split}.npz \
        --config-path hp-tuning/best_config.toml \
        --splits-column split

done