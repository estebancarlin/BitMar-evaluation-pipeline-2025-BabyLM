#!/bin/bash

MODEL_PATH=$1
REVISION_NAME=${2:-"epoch-10"}
LR=${3:-3e-5}           # default: 3e-5
BSZ=${4:-32}            # default: 32
BIG_BSZ=${5:-16}        # default: 16
MAX_EPOCHS=${6:-10}     # default: 10 (FIXED: was ${5:-10})
WSC_EPOCHS=${7:-30}     # default: 30 (FIXED: was ${6:-30})
SEED=${8:-42}           # default: 42 (FIXED: was ${7:-42})

model_basename=$(basename $MODEL_PATH)

for task in {boolq,multirc}; do
        
    python -m evaluation_pipeline.finetune.run \
        --model_name_or_path "$MODEL_PATH" \
        --revision_name "$REVISION_NAME" \
        --train_data "/work/u3191895/babylm/evaluation_data/full_eval/glue_filtered/$task.train.jsonl" \
        --valid_data "/work/u3191895/babylm/evaluation_data/full_eval/glue_filtered/$task.valid.jsonl" \
        --predict_data "/work/u3191895/babylm/evaluation_data/full_eval/glue_filtered/$task.valid.jsonl" \
        --task "$task" \
        --num_labels 2 \
        --batch_size $BIG_BSZ \
        --learning_rate $LR \
        --num_epochs $MAX_EPOCHS \
        --sequence_length 512 \
        --results_dir "results" \
        --save \
        --save_dir "models" \
        --metrics accuracy f1 mcc \
        --metric_for_valid accuracy \
        --seed $SEED \
        --verbose \
        --wandb
done

python -m evaluation_pipeline.finetune.run \
    --model_name_or_path "$MODEL_PATH" \
    --revision_name "$REVISION_NAME" \
    --train_data "/work/u3191895/babylm/evaluation_data/full_eval/glue_filtered/rte.train.jsonl" \
    --valid_data "/work/u3191895/babylm/evaluation_data/full_eval/glue_filtered/rte.valid.jsonl" \
    --predict_data "/work/u3191895/babylm/evaluation_data/full_eval/glue_filtered/rte.valid.jsonl" \
    --task rte \
    --num_labels 2 \
    --batch_size $BSZ \
    --learning_rate $LR \
    --num_epochs $MAX_EPOCHS \
    --sequence_length 512 \
    --results_dir "results" \
    --save \
    --save_dir "models" \
    --metrics accuracy f1 mcc \
    --metric_for_valid accuracy \
    --seed $SEED \
    --verbose \
    --wandb

python -m evaluation_pipeline.finetune.run \
    --model_name_or_path "$MODEL_PATH" \
    --revision_name "$REVISION_NAME" \
    --train_data "/work/u3191895/babylm/evaluation_data/full_eval/glue_filtered/wsc.train.jsonl" \
    --valid_data "/work/u3191895/babylm/evaluation_data/full_eval/glue_filtered/wsc.valid.jsonl" \
    --predict_data "/work/u3191895/babylm/evaluation_data/full_eval/glue_filtered/wsc.valid.jsonl" \
    --task wsc \
    --num_labels 2 \
    --batch_size $BSZ \
    --learning_rate $LR \
    --num_epochs $WSC_EPOCHS \
    --sequence_length 512 \
    --results_dir "results" \
    --save \
    --save_dir "models" \
    --metrics accuracy f1 mcc \
    --metric_for_valid accuracy \
    --seed $SEED \
    --verbose \
    --wandb

for task in {mrpc,qqp}; do
        
    python -m evaluation_pipeline.finetune.run \
        --model_name_or_path "$MODEL_PATH" \
        --revision_name "$REVISION_NAME" \
        --train_data "/work/u3191895/babylm/evaluation_data/full_eval/glue_filtered/$task.train.jsonl" \
        --valid_data "/work/u3191895/babylm/evaluation_data/full_eval/glue_filtered/$task.valid.jsonl" \
        --predict_data "/work/u3191895/babylm/evaluation_data/full_eval/glue_filtered/$task.valid.jsonl" \
        --task "$task" \
        --num_labels 2 \
        --batch_size $BSZ \
        --learning_rate $LR \
        --num_epochs $MAX_EPOCHS \
        --sequence_length 512 \
        --results_dir "results" \
        --save \
        --save_dir "models" \
        --metrics accuracy f1 mcc \
        --metric_for_valid f1 \
        --seed $SEED \
        --verbose \
        --wandb
done

python -m evaluation_pipeline.finetune.run \
    --model_name_or_path "$MODEL_PATH" \
    --revision_name "$REVISION_NAME" \
    --train_data "/work/u3191895/babylm/evaluation_data/full_eval/glue_filtered/mnli.train.jsonl" \
    --valid_data "/work/u3191895/babylm/evaluation_data/full_eval/glue_filtered/mnli.valid.jsonl" \
    --predict_data "/work/u3191895/babylm/evaluation_data/full_eval/glue_filtered/mnli.valid.jsonl" \
    --task mnli \
    --num_labels 3 \
    --batch_size $BSZ \
    --learning_rate $LR \
    --num_epochs $MAX_EPOCHS \
    --sequence_length 512 \
    --results_dir "results" \
    --save \
    --save_dir "models" \
    --metrics accuracy \
    --metric_for_valid accuracy \
    --seed $SEED \
    --verbose \
    --wandb