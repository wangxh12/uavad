#!/usr/bin/env bash

readout="${TLM_READOUT:-adaptive}"
anchor="${TLM_ANCHOR_LEN:-4}"
bash "$(dirname "$0")/TargetLagMixer.sh" \
    --tlm_anchor_len "$anchor" \
    --des "continuous_${readout}_anchor${anchor}" \
    "$@"
