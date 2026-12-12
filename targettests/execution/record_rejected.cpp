/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t
// Remote targets compile the kernel's Quake at run time instead of using the
// native code `nvq++` produced, so they are rejected on that path.
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --quantinuum-machine Helios-1SC --emulate -DEMULATED %s -o %t && %t; fi
// clang-format on

#include <cassert>
#include <cudaq.h>
#include <string>

__qpu__ void helper() { cudaq::record(1, "h"); }
__qpu__ void records() {
  cudaq::qubit q;
  h(q);
  helper();
}
__qpu__ int records_and_returns() {
  cudaq::qubit q;
  x(q);
  helper();
  return 3;
}
__qpu__ void plain() {
  cudaq::qubit q;
  h(q);
}

// `record` only has a meaning under `launch`; the other APIs reject a kernel
// that records, also through a helper.
int main() {
  assert(cudaq::sample(10, plain).size() > 0);
  auto rejects = [](auto &&f) {
    try {
      f();
    } catch (const std::runtime_error &e) {
      return std::string(e.what()).find("cudaq::launch") != std::string::npos;
    }
    return false;
  };
  assert(rejects([] { cudaq::sample(10, records); }));
  assert(rejects([] { (void)cudaq::run(2, records_and_returns); }));
#ifndef EMULATED
  // Rejection leaves later launches working.
  assert(cudaq::launch(records).get().records.size() == 1);
#endif
  return 0;
}
