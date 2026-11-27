/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for license information
 ************************************************************************/
#include "pccl.h"
#include "pccl_device.h"
#include "common.h"
#include "args.h"
#include "gin_context.h"

template <bool skipCreditCheck, bool aggregateRequests, bool strongSignal,
          pcclGinResourceSharingMode rsm, bool setSignal = false>
__global__ void ginPutSignalBwKernel(pcclDevComm comm, pcclWindow_t devWindow, int iters, size_t numElems,
                                       int queueDepth, int wqesPerOp, size_t maxElems) {
  const int tag = blockIdx.x;
  pcclTeam team = pcclTeamWorld(comm);
  const int peer = team.rank ^ 1;
  pcclGin gin(comm, tag, rsm);

  const size_t slots = maxElems / numElems;
  const size_t offset = (size_t)(threadIdx.x % slots) * numElems;
  pcclSymPtr<int> dbuf = pcclSymPtr<int>(devWindow, offset * sizeof(int));
  pcclSymPtr<int> sbuf = pcclSymPtr<int>(devWindow, offset * sizeof(int));

  const int lastActive = (int)(blockDim.x - 1);

  constexpr uint32_t optFlags =
    skipCreditCheck ? pcclGinOptFlagsMaySkipCreditCheck : pcclGinOptFlagsDefault;

  const int wqesPerIter = blockDim.x * wqesPerOp;
  const int flushEvery = (queueDepth / 2) / wqesPerIter < 1 ? 1 : (queueDepth / 2) / wqesPerIter;

  const pcclGinSignal_t signalId = setSignal ? threadIdx.x : 0;

  for (int i = 0; i < iters; i++) {
    /* PCCL does not yet distinguish weak/strong signal actions. */
    (void)strongSignal;
    if constexpr (aggregateRequests) {
      if (threadIdx.x != lastActive) {
        gin.put(team, peer, dbuf, sbuf, numElems, ginSignalAction<setSignal>(signalId, i), pcclGin_None{}, pcclCoopThread{},
                pcclGin_None{}, hggc::thread_scope_thread, hggc::thread_scope_thread,
                optFlags | pcclGinOptFlagsAggregateRequests);
      }
      __syncthreads();
      if (threadIdx.x == lastActive) {
        gin.put(team, peer, dbuf, sbuf, numElems, ginSignalAction<setSignal>(signalId, i), pcclGin_None{}, pcclCoopThread{},
                pcclGin_None{}, hggc::thread_scope_thread, hggc::thread_scope_thread, optFlags);
      }
    } else {
      gin.put(team, peer, dbuf, sbuf, numElems, ginSignalAction<setSignal>(signalId, i), pcclGin_None{}, pcclCoopThread{},
              pcclGin_None{}, hggc::thread_scope_thread, hggc::thread_scope_thread, optFlags);
    }
    if constexpr (skipCreditCheck) {
      if (i % flushEvery == 0) gin.flush(pcclCoopCta{});
    } else {
      __syncthreads();
    }
  }
  gin.flush(pcclCoopCta{});
}

template <pcclGinResourceSharingMode rsm, bool setSignal>
static void ginPutSignalBWLaunchRsm(const ginContext_t* ctx, hggcStream_t stream,
                                     const ginArgs_t* args, size_t numElems, int iters) {
  const int queueDepth = args->queueDepth;
  const int wqesPerOp = pcclTestGinWqesPerOp(numElems * sizeof(int), pcclGinOpPutSignal);
  const size_t maxElems = args->maxBytes / sizeof(int);
#define LAUNCH_BW_PUT_SIGNAL(SKIP, AG, STRONG) \
  ginPutSignalBwKernel<SKIP, AG, STRONG, rsm, setSignal><<<args->numCtas, args->numThreads, 0, stream>>>(ctx->dcomm, ctx->devBufWindow, iters, numElems, queueDepth, wqesPerOp, maxElems)

  if (args->ginSkipCreditCheck) {
    if (args->ginAggregateRequests) {
      if (args->ginStrongSignal) LAUNCH_BW_PUT_SIGNAL(true, true, true);
      else                         LAUNCH_BW_PUT_SIGNAL(true, true, false);
    } else {
      if (args->ginStrongSignal) LAUNCH_BW_PUT_SIGNAL(true, false, true);
      else                         LAUNCH_BW_PUT_SIGNAL(true, false, false);
    }
  } else {
    if (args->ginAggregateRequests) {
      if (args->ginStrongSignal) LAUNCH_BW_PUT_SIGNAL(false, true, true);
      else                         LAUNCH_BW_PUT_SIGNAL(false, true, false);
    } else {
      if (args->ginStrongSignal) LAUNCH_BW_PUT_SIGNAL(false, false, true);
      else                         LAUNCH_BW_PUT_SIGNAL(false, false, false);
    }
  }

#undef LAUNCH_BW_PUT_SIGNAL
  HGGCCHECK_FATAL(hggcGetLastError());
}

void pcclTestGinPutSignalBWLaunch(const ginContext_t* ctx, hggcStream_t stream, const ginArgs_t* args, size_t numElems, int iters) {
  pcclTestGinDispatchSignal(args->signalType, [&](auto setSignal) {
    if (args->ginRsm == pcclGinRsmCta) {
      ginPutSignalBWLaunchRsm<PCCL_GIN_RESOURCE_SHARING_CTA, decltype(setSignal)::value>(ctx, stream, args, numElems, iters);
    } else {
      ginPutSignalBWLaunchRsm<PCCL_GIN_RESOURCE_SHARING_GPU, decltype(setSignal)::value>(ctx, stream, args, numElems, iters);
    }
  });
}
