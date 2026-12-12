/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: cudaq-quake %s | FileCheck %s

#include <cudaq.h>
#include <vector>

__qpu__ void helper(unsigned char u) { cudaq::record(u, "helper"); }

__qpu__ void experiment(double theta) {
  cudaq::qubit q;
  ry(theta, q);
  bool bit = mz(q);
  cudaq::record(bit, "readout");
  cudaq::record(theta);
  cudaq::record(mz(q));
  std::vector<int> v(3);
  cudaq::record(v, "v");
  cudaq::qvector qs(2);
  cudaq::record(mz(qs));
  helper(200);
}

// clang-format off
// CHECK-LABEL: func.func @__nvqpp__mlirgen__function_helper
// CHECK:       quake.evince %{{.*}} : (i8) -> () {label = "helper", record}

// CHECK-LABEL: func.func @__nvqpp__mlirgen__function_experiment
// CHECK:       quake.evince %{{.*}} : (i1) -> () {label = "readout", record
// CHECK:       quake.evince %{{.*}} : (f64) -> () {record
// CHECK:       quake.evince %{{.*}} : (i1) -> () {record
// CHECK:       quake.evince %{{.*}} : (!cc.sequence<i32>) -> () {label = "v"
// CHECK:       quake.discriminate %{{.*}} : (!cc.sequence<!quake.measure>) -> !cc.sequence<i1>
// CHECK:       quake.evince %{{.*}} : (!cc.sequence<i1>) -> () {record
// clang-format on
