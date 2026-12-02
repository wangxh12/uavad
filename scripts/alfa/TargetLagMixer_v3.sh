#!/usr/bin/env bash

bash "$(dirname "$0")/TargetLagMixer_v2.sh" \
    --tlm_recent_query \
    --des continuous_recent_query \
    "$@"
