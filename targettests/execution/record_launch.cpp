/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: nvq++ %s -o %t && %t

#include <cassert>
#include <cudaq.h>
#include <string>
#include <tuple>
#include <vector>

__qpu__ void helper(unsigned char u) { cudaq::record(u, "helper"); }

__qpu__ void experiment(double theta, std::vector<double> values) {
  cudaq::qubit q;
  x(q);
  bool bit = mz(q);
  cudaq::record(bit, "readout");
  cudaq::record(theta, "theta");
  cudaq::record(values);
  for (int i = 0; i < 3; ++i)
    cudaq::record(i);
  if (bit)
    helper(200);
  else
    cudaq::record(-1, "not taken");
}

__qpu__ void nothing(int) { cudaq::qubit q; }

__qpu__ void single(int n) { cudaq::record(n, "n"); }

int main() {
  std::vector<double> values{1.0, 2.0, 3.0};
  auto handle = cudaq::launch(experiment, 0.5, values);
  // The arguments were copied by `launch`.
  values.assign({9.0, 9.0});
  auto result = handle.get();
  result.throw_if_failed();
  assert(result.succeeded());

  // One record per execution of a `record` call, in program order; a branch
  // that does not execute a record produces none.
  assert(result.records.size() == 7);
  for (std::size_t i = 0; i < result.records.size(); ++i)
    assert(result.records[i].ordinal == i);
  assert(result.records[0].label == "readout");
  assert(result.records[0].as<bool>());
  assert(result.records[1].as<double>() == 0.5);
  assert(!result.records[1].label.has_value() ||
         *result.records[1].label == "theta");
  assert((result.records[2].as<std::vector<double>>() ==
          std::vector<double>{1.0, 2.0, 3.0}));
  assert(!result.records[3].label.has_value());
  assert(result.records[3].as<int>() == 0);
  assert(result.records[5].as<long>() == 2);
  // An unsigned value reads back as its source type.
  assert(result.records[6].label == "helper");
  assert(result.records[6].as<unsigned char>() == 200);

  // Success with no records.
  auto empty = cudaq::launch(nothing, 1).get();
  assert(empty.succeeded() && empty.records.empty());

  // Each launch uses its own decoded record budget.
  auto limited = cudaq::launch(
      cudaq::launch_options{.decoded_record_budget_bytes = 0}, single, 1);
  auto allowed = cudaq::launch(
      cudaq::launch_options{.decoded_record_budget_bytes = 4096}, single, 2);
  auto limitedResult = limited.get();
  assert(limitedResult.status == cudaq::launch_status::failed);
  assert(limitedResult.records.empty());
  assert(limitedResult.error &&
         limitedResult.error->find("allocation budget") != std::string::npos);
  auto allowedResult = allowed.get();
  assert(allowedResult.succeeded() && allowedResult.records.size() == 1);
  assert(allowedResult.records[0].as<int>() == 2);

  // Launches in flight keep their records separate, in submission order.
  std::vector<cudaq::launch_handle> handles;
  for (int i = 0; i < 8; ++i)
    handles.push_back(cudaq::launch(single, i));
  for (int i = 0; i < 8; ++i) {
    auto r = handles[i].get();
    assert(r.succeeded() && r.records.size() == 1);
    assert(r.records[0].as<int>() == i);
  }

  // A dropped handle leaves no state behind.
  {
    auto dropped = cudaq::launch(single, 1);
  }
  assert(cudaq::launch(single, 2).get().records[0].as<int>() == 2);

  // Reading a record as the wrong type is an error.
  bool threw = false;
  try {
    (void)result.records[0].as<double>();
  } catch (const std::runtime_error &) {
    threw = true;
  }
  assert(threw);
  return 0;
}
