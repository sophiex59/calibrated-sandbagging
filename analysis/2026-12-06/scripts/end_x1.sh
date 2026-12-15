#!/usr/bin/env bash
# Written 2026-12-08: ends aad-x1's main queue (and so its server) once both extra readers have finished, so the 2 A40s are freed
# as soon as the follow-up's temperature-0 passes are done. The main reader reaches END only after its own last line completes.
W=/sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06
until grep -q 'Second reader x1e finished' $W/logs/aad-x1e.out && grep -q 'Second reader x1f finished' $W/logs/aad-x1f.out; do sleep 30; done
echo END >> $W/control/queue-x1
echo "$(date '+%F %T %Z') aad-x1: readers x1e and x1f (second passes, restarted 17:51) finished; END appended to queue-x1" >> $W/logs/submissions.log
