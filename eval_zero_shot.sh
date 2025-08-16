#!/bin/bash

MODEL_PATH=$1
BACKEND=$2
REVISION_NAME=${3:-"epoch-10"}
EVAL_DIR=${4:-"/work/u3191895/babylm/evaluation_data/full_eval"}

if [[ "$BACKEND" == *"enc_dec"* ]]; then
    BACKEND_READ="enc_dec"
else
    BACKEND_READ=$BACKEND
fi

echo "Starting eval_zero_shot.sh with:"
echo "MODEL_PATH: $MODEL_PATH"
echo "BACKEND: $BACKEND"
echo "REVISION_NAME: $REVISION_NAME"
echo "EVAL_DIR: $EVAL_DIR"
echo "BACKEND_READ: $BACKEND_READ"

# Add set -x for debugging and set -e to exit on error
set -x
set -e

echo "Running blimp_filtered..."
python -m evaluation_pipeline.sentence_zero_shot.run --model_path_or_name $MODEL_PATH --backend $BACKEND --task blimp --data_path "${EVAL_DIR}/blimp_filtered" --save_predictions --revision_name $REVISION_NAME
echo "✅ blimp_filtered completed"

echo "Running supplement_filtered..."
python -m evaluation_pipeline.sentence_zero_shot.run --model_path_or_name $MODEL_PATH --backend $BACKEND --task blimp --data_path "${EVAL_DIR}/supplement_filtered" --save_predictions --revision_name $REVISION_NAME
echo "✅ supplement_filtered completed"

echo "Running ewok_filtered..."
python -m evaluation_pipeline.sentence_zero_shot.run --model_path_or_name $MODEL_PATH --backend $BACKEND --task ewok --data_path "${EVAL_DIR}/ewok_filtered" --save_predictions --revision_name $REVISION_NAME
echo "✅ ewok_filtered completed"

echo "Running entity_tracking..."
python -m evaluation_pipeline.sentence_zero_shot.run --model_path_or_name $MODEL_PATH --backend $BACKEND --task entity_tracking --data_path "${EVAL_DIR}/entity_tracking" --save_predictions --revision_name $REVISION_NAME
echo "✅ entity_tracking completed"

echo "Running wug_adj..."
python -m evaluation_pipeline.sentence_zero_shot.run --model_path_or_name $MODEL_PATH --backend $BACKEND --task wug_adj --data_path "${EVAL_DIR}/wug_adj_nominalization" --save_predictions --revision_name $REVISION_NAME
echo "✅ wug_adj completed"

echo "Running wug_past..."
python -m evaluation_pipeline.sentence_zero_shot.run --model_path_or_name $MODEL_PATH --backend $BACKEND --task wug_past --data_path "${EVAL_DIR}/wug_past_tense" --save_predictions --revision_name $REVISION_NAME
echo "✅ wug_past completed"

echo "Running comps..."
python -m evaluation_pipeline.sentence_zero_shot.run --model_path_or_name $MODEL_PATH --backend $BACKEND --task comps --data_path "${EVAL_DIR}/comps" --save_predictions --revision_name $REVISION_NAME
echo "✅ comps completed"

echo "Running reading..."
python -m evaluation_pipeline.reading.run --model_path_or_name $MODEL_PATH --backend $BACKEND_READ --data_path "${EVAL_DIR}/reading/reading_data.csv" --revision_name $REVISION_NAME
echo "✅ reading completed"

echo "🎉 All eval_zero_shot tasks completed successfully!"