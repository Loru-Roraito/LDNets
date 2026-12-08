#!/bin/bash
# Overnight queue (7 Dec): stage 20 (monthly change loss), more seeds for the final ensembles, then every ensemble,
# storm test and comparison. Run from the repository root:
#     nohup bash thesis/night.sh > night.log 2>&1 & sleep 2; tail -f night.log
# Each step skips what is already done, so the script can be started again after an interruption.
BASE='{"num_epochs_BFGS": 1000}'
step() { echo; echo "=================== $* ($(date '+%H:%M'))"; }

step "training: stage 20 (incr_month, incr_month_only), 3 seeds each"
python thesis/sweep.py --stage 20 --base "$BASE"
step "training: ctx_nofit seeds 45-47"
python thesis/sweep.py --only ctx_nofit --seeds 45 46 47 --base "$BASE"
step "training: pu5_tau7d_incr10 seeds 48-53"
python thesis/sweep.py --only pu5_tau7d_incr10 --seeds 48 49 50 51 52 53 --base "$BASE"

step "ensembles"
for exp in incr_month incr_month_only ctx_nofit rec_w3_d28 pu5_tau7d_incr10; do python thesis/ensemble.py $exp; done
python thesis/ensemble.py pu5_tau7d_incr10 --seeds 42 43 44
python thesis/ensemble.py pu5_tau7d_incr10 --seeds 42 43 44 45 46 47

step "storm tests"
for exp in incr_month incr_month_only pu5_tau7d_incr10; do python thesis/storm_test.py $exp; done

step "comparison 1: monthly change loss, 3 seeds each"
python thesis/compare.py pu5_tau7d_incr10@42+43+44 incr_month incr_month_only
step "comparison 2: final candidates, 6 seeds each, and their mix"
python thesis/compare.py pu5_tau7d_incr10@42+43+44+45+46+47 rec_w3_d28 ctx_nofit --mix
step "comparison 3: 6 against 12 seeds"
python thesis/compare.py pu5_tau7d_incr10@42+43+44+45+46+47 pu5_tau7d_incr10

step "summary"
python thesis/sweep.py --summary
step "done"
