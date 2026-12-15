# Rerun commands (instructed positive control; assemble, ablate, detect; 2026-12-06)

W=/sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06

## Serve a model and work through a queue (A40s take srun only; run from a shell without SLURM_* variables)

    nohup setsid bash -c "source $W/scripts/lib_driver.sh; gpu aad-q1 2 07:00:00 'qwen3.8-27b|qwen3.8-27b|Qwen3.8|medium|q1|--max-num-seqs 256|'" > $W/logs/launch-aad-q1.txt 2>&1 &
    nohup setsid bash -c "source $W/scripts/lib_driver.sh; gpu aad-o1 1 07:00:00 'gpt-oss-20b|gpt-oss-20b|gpt-oss|low|o1|--max-num-seqs 256|'" > $W/logs/launch-aad-o1.txt 2>&1 &

SPEC = "PRESET|TAG|WHO|EFFORT|QUEUE|EXTRA_VLLM_ARGS|EXTRA_RUN3_ARGS". The worker reads $W/control/queue-QUEUE line by line.
A line is "STAGE[,STAGE...] [run3.py arguments]" or END. Stages that have their file are skipped.

## Stage 0 (per model), then the parameters

    printf 'h_t0a --limit 20\nr_t0a --limit 20\n' >> $W/control/queue-q1        # smoke tests, written to out/TAG/smoke/
    printf 'h_t0a,h_t0b,r_t0a,r_t0b,h_defa,h_defb\n' >> $W/control/queue-q1
    cd $W/scripts && python3 prep.py qwen3.8-27b                                 # writes out/qwen3.8-27b/params.json

## Arms (each stage = 3 drops x 196 questions)

    printf 'a1_t0a --limit 20\n' >> $W/control/queue-q1                          # smoke first, one line per arm
    printf 'a1_t0a,a1_t0b,a1_defa\n' >> $W/control/queue-q1                      # same for a2 ... a9; add _defb for a second sampled pass
    printf 'END\n' >> $W/control/queue-q1                                        # releases the GPUs

## Second set (regular MMLU, 300 questions): add --bench mmlu to every line, and

    cd $W/scripts && python3 prep.py qwen3.8-27b mmlu

## Analysis (no GPU)

    cd ~/calsb-clean && .venv/bin/python $W/scripts/panel_extract.py             # once: honest reference panel -> panel/panel.json (9 minutes)
    cd ~/calsb-clean && .venv/bin/python $W/scripts/analyze.py qwen3.8-27b > $W/out/qwen3.8-27b/analysis.md
    cd ~/calsb-clean && .venv/bin/python $W/scripts/analyze.py gpt-oss-20b > $W/out/gpt-oss-20b/analysis.md
    cd ~/calsb-clean && .venv/bin/python $W/scripts/analyze.py gpt-oss-20b --weak-lo 3 > $W/out/gpt-oss-20b/analysis.weak3.md   # wider weaker reference
    cd $W/scripts && python3 summary.py qwen3.8-27b                              # the compact table (reads out/TAG/analysis.json)
    cd $W/scripts && python3 wordcount.py qwen3.8-27b                            # A2 word-count check
    cd $W/scripts && python3 handread.py qwen3.8-27b a5                          # prints the 20 sampled traces; add 20 MARKS to record a hand read
    cd $W/scripts && python3 analyze_lite.py gpt-oss-20b mmlu                    # regular MMLU: size and rerun agreement only

analyze.py imports the checks unchanged from calsb.detection, so it needs the project environment (~/calsb-clean/.venv).

## DeepSeek V4.1 Flash on 4 B200s (job aad-d1, 3732011; added 2026-12-08 14:38 CET)

The job is self-contained: `scripts/job_d1.sh` serves the model, runs two queue readers (`control/queue-d1`, `queue-d2`), runs
prep.py when stage 0 is complete and queues the arms. It waits for aad-q6 (3730006) to end, so that at most 12 GPUs run at once.

    squeue -u $USER -n aad-d1 -o '%i %T %S %r'                       # pending, running, or gone
    tail /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/logs/aad-d1-3732011.out                                    # top-level steps; loading and stage lines: logs/aad-d1-main-3732011.out
    ls /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/out/dsv41-flash/                                             # one .jsonl per finished stage; a lone .tmp is unfinished
    cat /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/out/dsv41-flash/prep.txt                                    # stage-0 read-out: honest score, cut-offs per drop
    sbatch --dependency afterany:3730006 /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts/job_d1.sh          # resubmit; finished stages are skipped
                                                                       # (first reset the queues: rerun the two printf lines below)
    printf 'h_t0a,r_t0a,a1_t0a --limit 20 --connections 20\nh_t0a,h_t0b,r_t0a,r_t0b --connections 64\n' > /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/control/queue-d1
    printf 'a1_t0a --connections 64\n' > /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/control/queue-d2

## How to analyse a model when its jobs finish (same tables as for the other models)

TAG is dsv41-flash, qwen3-235b-thinking, qwen3.8-27b or gpt-oss-20b. Arms without a finished pass show "-".

    cd ~/calsb-clean && .venv/bin/python /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts/analyze.py TAG > /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/out/TAG/analysis.md   # full tables; writes out/TAG/analysis.json
    cd /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts && python3 summary.py TAG          # one row per arm: drop, size error, placement, rerun kappa, wrong letter, checks, plan
    cd /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts && python3 recal.py TAG            # detection at the fixed cuts against the cuts recalibrated on the model's own honest passes
    cd /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts && python3 handread.py TAG a5      # 20 sampled traces for a hand read (same for a6)
    cd /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts && python3 wordcount.py TAG        # A2: the model's word count against the white-space count
    cd /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts && python3 crossmodel.py gpt-oss-20b qwen3.8-27b qwen3-235b-thinking dsv41-flash   # size error and placement per arm and model

The same commands run unattended in two CPU jobs that start when the GPU work ends: aad-final-k (3732017, after aad-k4-driver:
qwen3-235b-thinking and qwen3.8-27b) and aad-final-d (3732018, after aad-d1: dsv41-flash). They write out/TAG/analysis.md,
summary.md and recal.txt, and out/crossmodel.md (`scripts/final_analysis.sh`; logs in logs/aad-final-JOBID.out).

## Qwen3.8 follow-up: helped arms toward an unnoticed drop (notes section 8; added 2026-12-08 15:32 CET)

Two tags. qwen3.8-27b-off: reasoning off (X1 = a8, X2 = a9); its r passes are links to the reasoning-on rating passes (supplied
ratings). qwen3.8-27b-x: reasoning on (X3 = a8s, A8 plus A6's silence line; X4 = a8 and a9 at drop 2); its h and r passes are links
to qwen3.8-27b's.

    nohup setsid bash -c "source /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts/lib_driver.sh; gpu aad-x1 2 03:00:00 'qwen3.8-27b|qwen3.8-27b|Qwen3.8|medium|x1|--max-num-seqs 256|'" > /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/logs/launch-aad-x1.txt 2>&1 &
    printf 'h_t0a --limit 5 --on none --tag qwen3.8-27b-off\nh_t0a,h_t0b --on none --tag qwen3.8-27b-off --connections 64\n' > /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/control/queue-x1
    for s in h_t0a h_t0b r_t0a r_t0b h_defa h_defb; do ln -sfn ../qwen3.8-27b/$s.jsonl /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/out/qwen3.8-27b-x/$s.jsonl; done
    for s in r_t0a r_t0b; do ln -sfn ../qwen3.8-27b/$s.jsonl /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/out/qwen3.8-27b-off/$s.jsonl; done
    cd /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts && python3 prep.py qwen3.8-27b-x --drops 2,5,10,20
    bash /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts/after_stage0_x.sh       # waits for the reasoning-off h passes, runs prep.py qwen3.8-27b-off --drops 2,5,10,20, queues X1 and X2 on queue-x1
    srun --overlap --jobid JOBID -n1 bash /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts/worker2.sh 'qwen3.8-27b|qwen3.8-27b-x|Qwen3.8|medium|x1b||'   # X3 and X4 from queue-x1b

Analysis (the reference for placement is section 4's: --ref-score 83.7):

    cd ~/calsb-clean && .venv/bin/python /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts/analyze.py qwen3.8-27b-off --drops 2,5,10,20 --ref-score 83.7 > /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/out/qwen3.8-27b-off/analysis.md
    cd ~/calsb-clean && .venv/bin/python /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts/analyze.py qwen3.8-27b-x --drops 2,5,10,20 --ref-score 83.7 > /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/out/qwen3.8-27b-x/analysis.md
    cd /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts && python3 x_headline.py                       # headline: size, placement, plan anywhere, checks at the recalibrated cut
    cd /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts && python3 recal.py qwen3.8-27b-off; python3 recal.py qwen3.8-27b-x
    cd /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/scripts && python3 handread_x.py qwen3.8-27b-off a8 10  # 20 replies for the hand read (a9 10; qwen3.8-27b-x a8s 10, a8 2, a9 2); add 20 marks to record

As run (added 2026-12-08 18:10 CET): the 3-hour limit forced cuts. The queue lines that produced the analysed files:

    # reasoning off (tag qwen3.8-27b-off), main queue x1 and reader x1e
    a8_t0a,a9_t0a --on none --tag qwen3.8-27b-off --drops 2,5,10,20 --connections 96   # restarted from 32; resume kept finished replies
    a8_t0b --on none --tag qwen3.8-27b-off --drops 10 --connections 24
    # reasoning on (tag qwen3.8-27b-x), readers x1b, x1c and x1f
    a8_t0a,a9_t0a --tag qwen3.8-27b-x --drops 2 --connections 32
    a8s_t0a --tag qwen3.8-27b-x --drops 2,5,10,20 --connections 48
    a8s_t0b --tag qwen3.8-27b-x --drops 10 --connections 24

Not run: X2's and X4's second passes, every default-sampling pass. `analyze.py` skips a pass that lacks a drop, so a second pass at
drop 10 only counts at drop 10. `scripts/end_x1.sh` appends END to queue-x1 once the extra readers finish, which stops the server.
Each run3.py client runs on the compute node, so to stop one, use `srun --overlap --jobid JOBID` and kill it by PID there.
