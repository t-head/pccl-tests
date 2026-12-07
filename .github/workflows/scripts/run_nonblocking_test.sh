#!/bin/bash
set -ex
set -o pipefail

source "$(dirname "$0")/setup_test_env.sh"

export NCCL_COMM_BLOCKING=0

echo "######################### $(date +%Y%m%d%H%M%S) nonblocking test ##########################"
echo $PWD
echo "pwd has:"
ls

for benchmark in all_reduce_perf alltoall_perf; do
    # A usage-only exit can return zero; require the benchmark's correctness summary.
    "$benchmark" -b 4 -e 1G -f 2 -g 2 -R 0 -z 0 --init_blocking 0 | awk '
        { print }
        /^# Out of bounds values : 0 OK$/ { ok = 1 }
        END { if (!ok) { print "Missing successful benchmark summary" > "/dev/stderr"; exit 1 } }
    '
done

python3 ${TEST_ROOT}/run_test.py --op alltoall_perf --algo Ring --proto Auto --ranks 2 --data-type int8 --data-size 32MB --iters 10 --nproc 1 --threads 2 --nnodes 1 --auto-detect --non-blocking
python3 ${TEST_ROOT}/run_test.py --op all_reduce_perf --algo Ring --proto LL --ranks 2 --data-type half --data-size 32MB --iters 10 --nproc 1 --threads 2 --nnodes 1 --auto-detect --non-blocking
python3 ${TEST_ROOT}/run_test.py --op all_reduce_perf --algo Ring --proto LL --ranks 2 --data-type float --data-size 32MB --iters 10 --nproc 1 --threads 2 --nnodes 1 --auto-detect --non-blocking

echo "######################### $(date +%Y%m%d%H%M%S) nonblocking test finish ##########################"
