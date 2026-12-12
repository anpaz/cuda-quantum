/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/algorithms/launch_records.h"
#include "common/ExecutionContext.h"
#include "cudaq/platform.h"
#include "cudaq/simulators.h"
#include <exception>

using namespace cudaq;

detail::OwnedKernelArgs::OwnedKernelArgs(const KernelArgs &args) {
  if (auto p = args.getPacked()) {
    hasPacked = true;
    packed.assign(p->data.begin(), p->data.end());
    resultOffset = p->resultOffset;
  }
  if (auto r = args.getTypeErased()) {
    hasRaw = true;
    raw.assign(r->begin(), r->end());
  }
}

KernelArgs detail::OwnedKernelArgs::view() {
  if (hasPacked && hasRaw)
    return KernelArgs{
        KernelArgs::PackedArgs{packed.data(), packed.size(), resultOffset},
        KernelArgs::TypeErasedArgs{raw}};
  if (hasPacked)
    return KernelArgs{
        KernelArgs::PackedArgs{packed.data(), packed.size(), resultOffset}};
  if (hasRaw)
    ex return KernelArgs{KernelArgs::TypeErasedArgs{raw}};
  return KernelArgs{};
}

launch_result detail::executeLocalLaunch(const CompiledModule &module,
                                         OwnedKernelArgs &args,
                                         std::size_t qpu_id,
                                         std::size_t decodedRecordBudgetBytes) {
  launch_result result;
  auto &platform = get_platform();
  platform.prepareExecution(qpu_id);

  auto *sim = get_simulator();
  sim->outputLog.clear();

  // The context only carries the kernel frame state that lets the simulator
  // defer an error out of the JIT frame; it names no policy.
  ExecutionContext ctx("launch");
  ctx.qpuId = qpu_id;
  std::optional<std::string> failure;
  detail::setExecutionContext(&ctx);
  try {
    [[maybe_unused]] auto r = executeCompiledModule(module, args.view());
  } catch (const std::exception &e) {
    failure = e.what();
  } catch (...) {
    failure = "the kernel failed with an unknown error";
  }
  detail::resetExecutionContext();

  std::string log = std::move(sim->outputLog);
  sim->outputLog.clear();
  // Leave the simulator ready for the next launch. A kernel that failed can
  // leave qubits allocated.
  sim->endExecution();

  try {
    auto decoded = records::decode(log, decodedRecordBudgetBytes);
    for (auto &rec : decoded.records)
      result.records.push_back(
          {rec.ordinal, std::move(rec.label), std::move(rec.value)});
    if (!failure && decoded.error)
      failure = "could not decode the kernel's output: " + *decoded.error;
    if (!failure && decoded.truncated)
      failure = "the kernel's output ends inside a record";
  } catch (const std::exception &e) {
    if (!failure)
      failure =
          std::string("could not decode the kernel's output: ") + e.what();
  }

  if (failure) {
    result.status = launch_status::failed;
    result.error = std::move(failure);
  } else {
    result.status = launch_status::succeeded;
  }
  return result;
}
