/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: nvq++ %s -o %t && %t
// RUN: nvq++ -fquantum-opt-level=0 %s -o %t && %t
// RUN: nvq++ -fquantum-opt-level=1 %s -o %t && %t
// RUN: nvq++ -fquantum-opt-level=3 %s -o %t && %t
// RUN: nvq++ --target qpp-cpu %s -o %t && %t

#include <cassert>
#include <cudaq.h>
#include <vector>

// A record copies its value at the call, so later changes do not alter it.
__qpu__ void mutation(int n) {
  int x = n;
  cudaq::record(x, "before");
  x = x + 1;
  cudaq::record(x, "after");
  x *= 10;
  cudaq::record(x, "last");

  std::vector<double> v(3);
  v[0] = 1.0;
  v[1] = 2.0;
  v[2] = 3.0;
  cudaq::record(v, "v0");
  v[0] = -1.0;
  cudaq::record(v, "v1");
  for (int i = 0; i < 3; ++i)
    v[i] = 0.0;
  cudaq::record(v, "v2");
}

// Records placed between measurements and gates. The two bits of a Bell pair
// agree in every execution, so the correlation must survive.
__qpu__ void bell() {
  cudaq::qvector q(2);
  h(q[0]);
  cx(q[0], q[1]);
  bool a = mz(q[0]);
  cudaq::record(a, "a");
  x(q[1]); // after a record, before the next measurement
  bool b = mz(q[1]);
  cudaq::record(b, "b");
  // Re-measuring the collapsed state gives the same results.
  cudaq::record(mz(q[0]), "a again");
}

__qpu__ void helper(int i, bool flag) {
  if (flag)
    cudaq::record(i, "flagged");
  cudaq::record(i * i, "square");
}

// A helper called from loops and branches records once per call.
__qpu__ void callers(int n) {
  cudaq::qubit q;
  for (int i = 0; i < n; ++i) {
    x(q);
    bool m = mz(q);
    helper(i, m);
  }
  helper(100, true);
}

// A record under a condition that depends on a measurement.
__qpu__ void conditional() {
  cudaq::qubit q;
  x(q);
  if (mz(q)) {
    cudaq::record(1, "taken");
    x(q);
  } else {
    cudaq::record(0, "not taken");
  }
  cudaq::record(mz(q), "final");
}

int main() {
  {
    auto r = cudaq::launch(mutation, 5).get();
    r.throw_if_failed();
    assert(r.records.size() == 6);
    assert(r.records[0].as<int>() == 5);
    assert(r.records[1].as<int>() == 6);
    assert(r.records[2].as<int>() == 60);
    using D = std::vector<double>;
    assert((r.records[3].as<D>() == D{1.0, 2.0, 3.0}));
    assert((r.records[4].as<D>() == D{-1.0, 2.0, 3.0}));
    assert((r.records[5].as<D>() == D{0.0, 0.0, 0.0}));
  }

  {
    int ones = 0;
    for (int shot = 0; shot < 40; ++shot) {
      auto r = cudaq::launch(bell).get();
      r.throw_if_failed();
      assert(r.records.size() == 3);
      bool a = r.records[0].as<bool>();
      bool b = r.records[1].as<bool>();
      // `b` was measured after flipping the partner of `a`.
      assert(a != b);
      assert(r.records[2].as<bool>() == a);
      assert(r.records[0].label == "a" && r.records[1].label == "b");
      ones += a;
    }
    assert(ones > 0 && ones < 40);
  }

  {
    // The qubit alternates 1, 0, 1, ... between the measurements.
    auto r = cudaq::launch(callers, 4).get();
    r.throw_if_failed();
    std::vector<int> flagged, squares;
    for (auto &rec : r.records) {
      if (rec.label == "flagged")
        flagged.push_back(rec.as<int>());
      else
        squares.push_back(rec.as<int>());
    }
    assert((flagged == std::vector<int>{0, 2, 100}));
    assert((squares == std::vector<int>{0, 1, 4, 9, 10000}));
    assert(r.records.size() == 8);
    assert(r.records.back().as<int>() == 10000);
    for (std::size_t i = 0; i < r.records.size(); ++i)
      assert(r.records[i].ordinal == i);
  }

  {
    auto r = cudaq::launch(conditional).get();
    r.throw_if_failed();
    assert(r.records.size() == 2);
    assert(r.records[0].label == "taken");
    // The branch flipped the qubit back.
    assert(!r.records[1].as<bool>());
  }
  return 0;
}
