/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: cudaq-quake -verify %s

// clang-format off

#include <cudaq.h>

struct Pair {
  int a;
  double b;
};

__qpu__ void record_qubit() {
  cudaq::qubit q;
  // expected-error@+2{{statement not supported in qpu kernel}}
  // expected-error@+1{{cannot record a qubit; measure it and record the result}}
  cudaq::record(q);
}

__qpu__ void record_qvector() {
  cudaq::qvector qs(2);
  // expected-error@+2{{statement not supported in qpu kernel}}
  // expected-error@+1{{cannot record a qubit; measure it and record the result}}
  cudaq::record(qs, "qs");
}

__qpu__ void record_struct() {
  Pair p{1, 2.0};
  // expected-error@+2{{statement not supported in qpu kernel}}
  // expected-error@+1{{this type cannot be recorded}}
  cudaq::record(p);
}

__qpu__ void record_computed_label(bool c) {
  // expected-error@+2{{statement not supported in qpu kernel}}
  // expected-error@+1{{the label of cudaq::record must be a string literal}}
  cudaq::record(1, c ? "a" : "b");
}
// clang-format on
