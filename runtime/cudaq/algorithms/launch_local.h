/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/CompiledModule.h"
#include "common/KernelArgs.h"
#include "cudaq/algorithms/launch_result.h"
#include <cstddef>
#include <vector>

namespace cudaq::detail {

/// Kernel arguments that own the bytes of their packed representation and the
/// vector of their type-erased pointers. The values the pointers refer to stay
/// owned by the caller.
class OwnedKernelArgs {
public:
  OwnedKernelArgs() = default;
  explicit OwnedKernelArgs(const KernelArgs &args);

  /// A view of the owned arguments, valid while this object is alive.
  KernelArgs view();

private:
  bool hasPacked = false;
  bool hasRaw = false;
  std::vector<std::byte> packed;
  std::uint64_t resultOffset = 0;
  std::vector<void *> raw;
};

/// Execute one launch of \p module on the local simulator at \p qpu_id.
/// Return its completion status and any records it produced.
launch_result launchLocal(const CompiledModule &module, OwnedKernelArgs &args,
                          std::size_t qpu_id,
                          std::size_t decodedRecordBudgetBytes);

} // namespace cudaq::detail
