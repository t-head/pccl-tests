# PCCL Tests

PCCL Tests provides performance and correctness benchmarks for [PCCL](https://github.com/t-head/pccl) collective
operations on Zhenwu PPU devices.

## Build

Set up the T-Head SAIL SDK environment and set `PCCL_HOME` to the PCCL
installation directory before building:

```shell
export PPU_SDK=/usr/local/PPU_SDK  # or your T-Head SAIL SDK path
source "$PPU_SDK/envsetup.sh"
export PCCL_HOME=/path/to/pccl-install
./build.sh
```

Multi-process tests require Open MPI. To build with MPI support:

```shell
./build.sh --use_mpi
```

Use `--rebuild` when changing build options to recompile existing objects.

Benchmark executables are generated in `build/`.

MPI builds also include eight independent
[GIN P2P benchmarks](src/device_api/gin/README.md). They use exactly two ranks
and report latency, bandwidth, and message rate.
Throughput defaults to four CTAs with one device thread per CTA; latency uses
one CTA and one thread. Their `-c/-t` options select CTAs/device threads.

For build options, run:

```shell
./build.sh --help
```

## Usage

Use MPI to launch multiple processes. Set the number of host threads per
process with `-t` and the number of PPU devices per thread with `-g`.

### Quick Examples

Run AllReduce on eight PPU devices and sweep message sizes from 8 bytes to
128 MiB, doubling the size after each measurement:

```shell
./build/all_reduce_perf -b 8 -e 128M -f 2 -g 8
```

The benchmarks must be built with `--use_mpi` before they can be launched with
MPI. The following example runs 64 ranks across eight nodes, using one PPU
device per process:

```shell
mpirun -np 64 -N 8 \
  ./build/all_reduce_perf -b 8 -e 8G -f 2 -g 1
```

For reproducible performance results, configure MPI process binding and
CPU/device affinity explicitly.

### Performance

The default report includes operation time in microseconds, algorithm
bandwidth (`algbw`), bus bandwidth (`busbw`), and the number of incorrect
elements (`#wrong`) for in-place and out-of-place tests.

- `algbw` is the message size divided by operation time.
- `busbw` applies a collective-specific correction factor so results can be
  compared more directly with the communication bandwidth of the system.
- `#wrong` must be zero for a successful correctness run.

See [Performance](doc/PERFORMANCE.md) for the formulas and timing-mode
details.

### Arguments

The collective benchmark executables share the following common options.
The independent GIN benchmarks use their own options, documented in their
[guide](src/device_api/gin/README.md). SIGNAL and PUT_SIGNAL accept
`--gin_signal_type inc|set` (default `inc`). Run a benchmark with `-h` or `--help`
to see the options available in your build.

- Number of devices

  - `-t, --nthreads <N>` Host threads per process. Default: `1`.
  - `-g, --ngpus <N>` PPU devices per thread. Default: `1`.

- Message sizes

  - `-b, --minbytes <size>` Minimum message size. Default: `32M`.
  - `-e, --maxbytes <size>` Maximum message size. Default: `32M`.
  - `-i, --stepbytes <bytes>` Fixed increment between message sizes, in bytes.
    Default: `1048576` (1 MiB).
  - `-f, --stepfactor <factor>` Multiplicative increment; values greater than
    `1` override `--stepbytes`. Default: `1` (disabled).
  - `--sizelist <sizes>` Comma-separated message sizes. Default: unset.
  - `--random_size_num <N>` Generate `N` random message sizes in the configured
    range. Default: `0`.

  `--minbytes`, `--maxbytes`, and `--sizelist` accept `K`, `M`, and `G`
  suffixes using powers of 1024. `--stepbytes` takes an integer byte count.

- PCCL operations

  - `-o, --op <op>` Reduction operation: `sum`, `prod`, `min`, `max`, `avg`,
    `mulsum`, or `all`. Default: `sum`.
  - `-d, --datatype <type>` Data type or `all`. Default: `float`.
    The base types are `int8`, `uint8`, `int32`, `uint32`, `int64`, `uint64`,
    `half`, `float`, and `double`. Availability of `bf16`, `f8e4m3`, and
    `f8e5m2` depends on the PCCL and HGGC versions.
  - `-r, --root <rank>` Root rank for rooted collectives. Default: `0`.

- Performance and reporting

  - `-n, --iters <N>` Timed iterations. Default: `20`.
  - `-w, --warmup_iters <N>` Warm-up iterations. Default: `5`.
  - `-N, --run_cycles <N>` Message-size sweeps per datatype, operation, and
    root combination. Default: `1`; `0` repeats until interrupted.
  - `-m, --agg_iters <N>` Operations aggregated in each iteration. Default: `1`.
  - `-a, --average <0/1/2/3>` Report rank 0, average, minimum, or maximum time.
    Default: `2`.
  - `--elapsed_type <0/1/2>` CPU, HGGC event, or HGPTI timing. Default: `0`.
    HGPTI timing (`2`) is not supported with `-H 1`.
  - `--api_time` Report host API overhead in the default report mode
    (`--report_type 0`). Default: disabled.
  - `--acu_profile <0/1>` Enable Asight Compute profiling. Default: `0`.
  - `--target_process <rank>` Process rank to profile with `--acu_profile`;
    `-1` selects all processes. Default: `-1`.
  - `--report_type <0/1/2>` Default, summary, or detailed report. Default: `0`.
  - `--report_check_filename <prefix>` Write correctness failures to
    `<prefix>_<rank>.log`. Default: unset.

- Test operation

  - `-c, --check <0/1>` Validate results. Default: `1`.
  - `-k, --test_buffer_kind <0/1/2>` In-place only, out-of-place only, or both.
    Default: `2`.
  - `-z, --blocking <0/1>` Wait and synchronize after each collective.
    Default: `0`.
  - `-G, --hggcgraph <N>` Capture iterations in an HGGC graph and replay it
    `N` times. Default: `0` (disabled).
  - `-R, --local_register <0/1/2>` Disable buffer registration, use local
    registration, or use symmetric registration. Default: `0`.
  - `-x, --cta_policy <0/1/2>` CTA policy: default, efficiency, or zero.
    Default: unset.
  - `-D, --device_implementation <N>` Device-side implementation ID; `0` uses
    the standard collective API. Default: `0`. Values greater than `0`
    require PCCL 2.2 or later and symmetric registration (`-R 2`).
    Support varies by benchmark. AlltoAll mode `5` uses multi-context GIN for
    all peers, with one requested context per CTA (`-V`), and requires full GIN
    connectivity.
  - `-H, --host_rma_implementation <1>` Use host one-sided RMA
    (`pcclPutSignal`/`pcclWaitSignal`) instead of the built-in collective.
    Supported by sendrecv, alltoall, all_gather, broadcast, gather, and
    scatter. Must be `1`: PCCL supports a single RMA context. Requires PCCL
    2.3 or later, symmetric registration (`-R 2`), and is mutually exclusive
    with `-D`. Use CPU timing (`--elapsed_type 0`) or HGGC event timing
    (`--elapsed_type 1`); HGPTI timing (`--elapsed_type 2`) is rejected before
    initialization.
  - `-V, --device_cta_count <N>` Number of CTAs for device-side implementations,
    from `1` to `128`. Default: `16`. With `-D 2` and no explicit `-V`, the
    default becomes one CTA per CU (max 128) when the minimum compute capability
    across ranks is 8.9; this also applies to legacy D2 kernels and to builds
    without LSA bulk. For eligible shapes, AllToAll additionally requires
    `deviceCtaCount >= 16` to use the bulk kernel (below that it runs the
    original kernel); AllReduce bulk routing is independent of `-V`.

- Initialization

  - `-p, --init_type <0/1/2>` Configured, parallel, or scalable communicator
    initialization. Default: `0`.
  - `--init_blocking <0/1>` Use nonblocking or blocking communicator
    initialization. Default: `1`.
  - `-T, --init_blocking_timeout <seconds>` Timeout when polling a nonblocking
    communicator; `0` disables the timeout. Default: `600`.
  - `--init_only <0/1>` Initialize communicators without running benchmarks.
    Default: `0`.

  `--init_blocking` and `--cta_policy` configure multi-process initialization
  with `--init_type 0` or `2`. For a single process, these modes use
  `pcclCommInitAll` instead, except with `-H 1`, which uses grouped
  `pcclCommInitRankConfig` and applies the same configuration options.

- Debugging and failure testing

  - `-s, --single_test <0/1>` Skip the extra untimed collective before each
    measurement; warm-up iterations still run. Default: `0`.
  - `--buffer_offset <bytes>` Offset send/receive buffers on even-numbered
    devices. Rounded down to a multiple of the data type size. Default: `0`.
  - `--core_dump <0/1>` Request unlimited core dump size from the operating
    system. Default: `0`.
  - `--abnormal_mode <0/1/2/3>` Failure-injection mode: disabled, datatype
    mismatch, count mismatch, or delayed processes. Default: `0`.
    These modes can deliberately hang or delay a run.

### Host RMA prerequisites and diagnostics

Host RMA support is determined per communicator by the `hostRmaSupport` field
returned by `pcclCommQueryProperties`. Selecting `-R 2` requests symmetric
registration, but does not guarantee that the communicator supports symmetric
memory or Host RMA.

Host RMA currently supports only communicators whose ranks all belong to the
same LSA team.

If the capability check fails, enable initialization and network diagnostics:

```shell
export PCCL_DEBUG=INFO
export PCCL_DEBUG_SUBSYS=INIT,NET
```

For MPI runs, propagate these variables to all processes. Check the logs for
platform eligibility, single-LSA-team scope, and symmetric memory support
before retrying `-H 1 -R 2`.

### Running multiple operations in parallel

PCCL Tests can divide PPU devices into groups that run the same operation
in parallel. With an MPI build (`--use_mpi`), set `NCCL_TESTS_SPLIT_MASK` to
a hexadecimal mask. Processes with the same `MPI rank & mask` value form
a group, shown next to each device at startup.

For example, on multiple nodes with eight PPU devices per node, one device
per MPI process (`-t 1 -g 1`), and consecutive MPI ranks on each node:

- `NCCL_TESTS_SPLIT_MASK=0x7`: Run eight groups in parallel, each with one
  device per node (inter-node communication).
- `NCCL_TESTS_SPLIT_MASK=0x1`: Run two groups containing even and odd MPI
  ranks, respectively.

### Communicator operations (`comm_ops_perf`)

`comm_ops_perf` measures the latency of communicator initialization, split,
shrink, and grow. Each MPI process uses one PPU and blocking communicators.

Build with `--use_mpi` and PCCL 2.3.0 or later. The MPI build skips this
executable when the installed PCCL headers are older than 2.3.0.

The following examples use eight MPI ranks to test initialization, Split at a
fixed communicator size, and Grow with a resize factor of `1.5`:

```shell
mpirun -np 8 ./build/comm_ops_perf init
mpirun -np 8 ./build/comm_ops_perf split --sweep-comms fixed
mpirun -np 8 ./build/comm_ops_perf grow --resize factor-1.5
```

Select `init`, `split`, `shrink`, or `grow` as the first argument, followed by
the benchmark options. This executable has its own options; the collective
arguments above do not apply. Run `./build/comm_ops_perf --help` for the full list.

- `-i, --iterations <N>` Timed iterations. Default: `2`.
- `-w, --warmup <N>` Untimed warm-up iterations. Default: `1`.
- `-s, --sweep-comms <factor-N|step-N|fixed>` Sweep communicator sizes by a
  factor or a fixed step, or use `fixed` to test only the starting size.
  Default: `factor-2`.
- `-b, --sweep-begin <ranks>` Starting communicator size. Default: all MPI ranks.
- `-e, --sweep-end <ranks>` Ending communicator size. Default: `1`.
- `-r, --resize <factor-N|step-N>` Resize by a factor or a number of ranks for
  split, shrink, and grow. Default: `factor-2`.
- `-S, --share` Enable `splitShare` and `shrinkShare` on the parent communicator.
  Default: disabled.
- `-a, --abort` Use CommAbort for teardown. Shrink also uses `PCCL_SHRINK_ABORT`.
  Cannot be combined with `--share` in `split` mode. In `shrink` mode, resource
  sharing is disabled when `--abort` is set. Default: disabled.
- `-c, --check <0/1>` Validate AllReduce results. Default: `1`.

The summary reports maximum, average, and standard deviation of operation times
in milliseconds, separately for each parent or child communicator. `Comm size`
is the actual communicator size, `Color` identifies the Split group, and
`Sweep size` is the number of MPI ranks used for that configuration.
The AllReduce timer measures the host call, not completion on the PPU.
`--all-timers` also reports the separate stream synchronization call.

Split, Shrink, and Grow skip sizes whose resize would leave either group empty.
A run fails if every size is skipped. AllReduce results are checked against the
`verifiable` reference using the expected MPI membership and a different seed
for each Split group. `#wrong: 0` is reported only after results have been
checked. Failures report the rank, group, sweep size, and seed. Input preparation
and verification are outside the measured intervals.

By default, each process selects the device matching its local MPI rank.
`NCCL_TESTS_DEVICE=-1` keeps this automatic selection; a nonnegative value
selects a visible device index. Set it to `0` when each process is given its own
single visible PPU.

## Copyright

Licensed under the BSD 3-Clause license. See [LICENSE.txt](LICENSE.txt).

Copyright (c) 2016-2026, NVIDIA CORPORATION. All rights reserved.

Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All Rights Reserved.
