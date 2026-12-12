/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: nvq++ %s -o %t && %t

#include <array>
#include <cassert>
#include <cudaq.h>
#include <vector>

// Sequences whose length is known only at run time.
__qpu__ void dynamic(int n, std::vector<bool> flags, std::vector<float> fs) {
  std::vector<int> ints(n);
  for (int i = 0; i < n; ++i)
    ints[i] = i * i;
  cudaq::record(ints, "ints");
  // The recorded values are copied at the call: later changes do not alter
  // them.
  if (n > 0)
    ints[0] = 100;
  cudaq::record(ints, "mutated");
  cudaq::record(flags, "flags");
  cudaq::record(fs, "floats");
  std::vector<unsigned char> bytes(n);
  for (int i = 0; i < n; ++i)
    bytes[i] = 250 + i;
  cudaq::record(bytes, "bytes");
}

// A sequence recorded from a scope that has ended by the time the kernel
// returns, and one measured in the kernel.
__qpu__ void scoped(int n) {
  {
    std::vector<double> inner(n);
    for (int i = 0; i < n; ++i)
      inner[i] = 1.5;
    cudaq::record(inner, "inner");
  }
  cudaq::qvector q(2);
  x(q);
  std::vector<bool> bits(n);
  for (int i = 0; i < n; ++i)
    bits[i] = mz(q[i % 2]);
  cudaq::record(bits, "bits");
  cudaq::record(mz(q));
}

int main() {
  {
    std::vector<bool> flags{true, false, true};
    std::vector<float> fs{0.1f, 0.25f};
    auto handle = cudaq::launch(dynamic, 4, flags, fs);
    flags.assign(10, false);
    fs.clear();
    auto result = handle.get();
    result.throw_if_failed();
    assert(result.records.size() == 5);
    assert((result.records[0].as<std::vector<int>>() ==
            std::vector<int>{0, 1, 4, 9}));
    assert((result.records[1].as<std::vector<int>>() ==
            std::vector<int>{100, 1, 4, 9}));
    assert((result.records[2].as<std::vector<bool>>() ==
            std::vector<bool>{true, false, true}));
    auto f = result.records[3].as<std::vector<float>>();
    assert(f.size() == 2 && f[0] == 0.1f && f[1] == 0.25f);
    assert((result.records[4].as<std::vector<unsigned char>>() ==
            std::vector<unsigned char>{250, 251, 252, 253}));
  }

  {
    // Empty sequences.
    auto result =
        cudaq::launch(dynamic, 0, std::vector<bool>{}, std::vector<float>{})
            .get();
    result.throw_if_failed();
    assert(result.records.size() == 5);
    assert(result.records[0].as<std::vector<int>>().empty());
    assert(result.records[1].as<std::vector<int>>().empty());
    assert(result.records[2].as<std::vector<bool>>().empty());
    assert(result.records[3].as<std::vector<float>>().empty());
    assert(result.records[4].as<std::vector<unsigned char>>().empty());
  }

  {
    // The result owns its values after the handle and the compiled module are
    // gone.
    cudaq::launch_result kept;
    {
      auto handle = cudaq::launch(scoped, 3);
      kept = handle.get();
    }
    kept.throw_if_failed();
    assert(kept.records.size() == 3);
    assert((kept.records[0].as<std::vector<double>>() ==
            std::vector<double>{1.5, 1.5, 1.5}));
    assert((kept.records[1].as<std::vector<bool>>() ==
            std::vector<bool>{true, true, true}));
    assert((kept.records[2].as<std::vector<bool>>() ==
            std::vector<bool>{true, true}));
  }
  return 0;
}
