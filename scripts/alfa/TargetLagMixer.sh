#!/usr/bin/env bash

# TLM_READOUT=shared or fixed runs the corresponding readout ablation.
readout="${TLM_READOUT:-adaptive}"

python -u run.py \
    --task_name forecast \
    --is_training 1 \
    --model_id Roll_8 \
    --model TargetLagMixer \
    --des "lag_${readout}" \
    --tlm_readout "$readout" \
    --data ALFA_Forecast \
    --root_path ./datasets/ALFA/forecast/alfa_roll_bias_8_base \
    --features MS \
    --target field.measured.roll \
    --scaler standard \
    --seq_len 16 \
    --pred_len 1 \
    --stride 1 \
    --enc_in 17 \
    --c_out 1 \
    --d_model 32 \
    --n_heads 4 \
    --d_ff 64 \
    --e_layers 3 \
    --dropout 0.1 \
    --batch_size 32 \
    --train_epochs 20 \
    --learning_rate 0.001 \
    --lradj type3 \
    --patience 5 \
    --num_workers 0 \
    --thres_method sigma \
    --thres_args 1.0 \
    --smooth_method ewma \
    --smooth_args 0.1 \
    --gpu 0 \
    --seed 2024 \
    --itr 1 \
    "$@"
