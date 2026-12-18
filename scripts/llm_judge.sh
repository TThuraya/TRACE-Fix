#!/usr/bin/env bash
# The LLM-judge baseline. Only the design and validation splits are sent to the judge; the test split never is.
# Run after scripts/development.sh and the validation run (scripts/evaluate_split.sh totalseg_c1_deva ...).
# `python tools/llm_judge.py build <set>` writes the judge's images and one example prompt without calling the API.
# Needs OPENAI_API_KEY in the environment (it is never printed or logged). Every call is logged with its token use;
# a run stops before the spend logged by all judge runs would pass the budget (US$, last argument, default 25).
#   1 judge runs: one process per model and set, resumed after an interruption (at most 5 attempts)
#   2 test H5 against the judge: the repair chosen from the judge's answer vs the repair matched to TRACE-Fix's
#     diagnosis (GPU, one model at a time)
#   3 read-outs: agreement with TRACE-Fix's diagnosis, and who names the stage of a planted fault
# Prices are US$ per 1M input and output tokens (OpenAI standard rates when the runs were made).
# Usage: scripts/llm_judge.sh [budget]
source "$(dirname "$0")/env.sh"
B=${1:-25}
ASTRA="gpt-6.3-astra 8 40"; G4O="gpt-4o 2.5 10"

judge() {  # judge <set> <variant> <judge id> <price in> <price out>
  local S=$1 V=$2 J=$3 PIN=$4 POUT=$5 m
  local tag="judge_$(echo "$S" | tr ':' '-')_${V}__${J}"
  for m in $MODELS; do
    (
      for try in 1 2 3 4 5; do
        $PY tools/llm_judge.py run "$S" --variant "$V" --models "$m" --judge "$J" \
            --price-in "$PIN" --price-out "$POUT" --budget "$B" >> "logs/${tag}_$m.log" 2>&1
        tail -n 3 "logs/${tag}_$m.log" | grep -q -e "JUDGE RUN .* complete" -e "^budget:" && exit 0
        sleep 20
      done
      exit 1
    ) &
  done
  wait
  echo "[$(date '+%H:%M:%S')] $tag done"
}

# 1 judge runs
judge natural:totalseg_c1_devb labelled $ASTRA
judge natural:totalseg_c1_devb labelfree $ASTRA
judge natural:totalseg_c1_deva labelled $ASTRA
judge natural:totalseg_c1_deva labelfree $ASTRA
judge planted labelled $ASTRA
judge planted labelled $G4O
judge planted:f5box labelled $ASTRA
judge planted:f5box labelled $G4O

# 2 test H5 against the judge
for C in totalseg_c1_devb totalseg_c1_deva; do
  for m in $MODELS; do step h5judge_${C}_$m $PY tools/h5_judge.py $m --judge gpt-6.3-astra --cohort $C; done
  step h5judge_${C}_read $PY tools/h5_judge.py --read --judge gpt-6.3-astra --cohort $C
done

# 3 read-outs
step judge_read $PY tools/llm_judge.py read
step planted_compare $PY tools/planted_compare.py
echo "judge done"
