#!/bin/bash

MODEL_PATH=$1
BACKEND=$2
TRACK=$3
EVAL_DIR=${4:-"/work/u3191895/babylm/evaluation_data/fast_eval"}

for i in {1..10}; do
    checkpoint="epoch-${i}"
    echo "Evaluating checkpoint ${checkpoint}"
    bash eval_zero_shot_fast.sh $MODEL_PATH $checkpoint $BACKEND $EVAL_DIR
done

# for i in {10..100..10}; do
#     checkpoint="chck_${i}M"
#     echo "Evaluating checkpoint ${checkpoint}"
#     bash eval_zero_shot_fast.sh $MODEL_PATH $checkpoint $BACKEND $EVAL_DIR
# done

# # Conditional on whether the track is strict-small
# if [[ "$3" != "strict-small" ]]; then
#     for i in {200..1000..100}; do
# 	checkpoint="chck_${i}M"
# 	echo "Evaluating checkpoint ${checkpoint}"
# 	bash eval_zero_shot_fast.sh $MODEL_PATH $checkpoint $BACKEND $EVAL_DIR
#     done
# fi
