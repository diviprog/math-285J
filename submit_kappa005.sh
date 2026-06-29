#!/bin/bash
set -euo pipefail

unset LC_ALL
export LANG=C

cd /u/home/d/dmishra/285J_PROJECT
mkdir -p logs checkpoints_kappa005 runs_kappa005

JID0=$(qsub job_lambda00_kappa005.sh | awk '{print $3}')
JID5=$(qsub job_lambda05_kappa005.sh | awk '{print $3}')
JID10=$(qsub job_lambda10_kappa005.sh | awk '{print $3}')

echo "Submitted:"
echo "  lambda=0.0  job_id=$JID0"
echo "  lambda=0.5  job_id=$JID5"
echo "  lambda=1.0  job_id=$JID10"
echo ""
echo "Monitor with:"
echo "  qstat -u dmishra"
echo "  tail -f logs/kappa005_lam05.$JID5.out"
echo "  tail -f logs/kappa005_lam00.$JID0.out"
echo "  tail -f logs/kappa005_lam10.$JID10.out"
