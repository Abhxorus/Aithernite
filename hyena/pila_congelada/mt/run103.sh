#!/bin/sh
cd "$(dirname "$0")"
run() { o=fsrun/$1; shift; mkdir -p $o; ./fs --seed 103 --steps 3000 --probe 100 "$@" --out $o > $o.log 2>&1; }
(run stack_s103 --strategy stack; run plain2_s103 --strategy plain --layers 2; run ewc1000_s103 --strategy ewc --ewc-lambda 1000) &
(run plain6_s103 --strategy plain; run replay6_s103 --strategy replay --replay-p 0.3) &
wait
