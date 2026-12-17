#!/bin/bash
LOG=/scratch3/mos105/pest/run_debug.log
echo "$(date) start pwd=$(pwd) host=$(hostname)" >> $LOG
/home/mos105/envs/pitlakes/bin/python forward_run.py > forward_run.log 2>&1
echo "$(date) exit=$? pwd=$(pwd)" >> $LOG
