/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t
// clang-format on

#include <cassert>
#include <cudaq.h>

// The first two records are complete before the failure, which is the
// simulator running out of memory.
__qpu__ void fails_after_records(int n) {
  cudaq::qvector a(2);
  h(a);
  bool first = mz(a[0]);
  cudaq::record(first, "first");
  cudaq::record(1, "second");
  for (int i = 0; i < n; ++i) {
    cudaq::qvector b(70);
    h(b);
    auto m = mz(b);
  }
  cudaq::record(2, "third");
}

__qpu__ void fine(int n) {
  cudaq::qvector q(3);
  h(q);
  auto m = mz(q);
  cudaq::record(n, "n");
}

int main() {
  auto failed = cudaq::launch(fails_after_records, 1).get();
  assert(failed.status == cudaq::launch_status::failed);
  assert(failed.error.has_value());
  // The complete records before the failure are kept, and the failure is not
  // mistaken for success.
  assert(failed.records.size() == 2);
  assert(failed.records[1].label == "second");
  bool threw = false;
  try {
    failed.throw_if_failed();
  } catch (const std::runtime_error &) {
    threw = true;
  }
  assert(threw);

  // The next launch is independent of the failure.
  auto next = cudaq::launch(fine, 7).get();
  assert(next.succeeded() && next.records.size() == 1);
  assert(next.records[0].as<int>() == 7);
  return 0;
}
