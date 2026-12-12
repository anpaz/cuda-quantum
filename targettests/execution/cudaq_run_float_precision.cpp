/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// clang-format on

// `run` returns floating-point values exactly, not rounded to the output
// stream's default precision.

#include <cstdio>
#include <cudaq.h>
#include <limits>
#include <vector>

__qpu__ double double_test(double x) { return x; }

__qpu__ float float_test(float x) { return x; }

__qpu__ std::vector<double> vector_double_test(double x) {
  std::vector<double> result(2);
  result[0] = x;
  result[1] = -x;
  return result;
}

int main() {
  const double d = 0.123456789;
  const double third = 1.0 / 3.0;
  const float f = 0.1f;

  auto doubles = cudaq::run(1, double_test, d);
  if (doubles.size() != 1 || doubles[0] != d) {
    std::printf("FAILED - double_test: %.17g\n", doubles.at(0));
    return 1;
  }
  std::printf("success - double_test\n");

  auto floats = cudaq::run(1, float_test, f);
  if (floats.size() != 1 || floats[0] != f) {
    std::printf("FAILED - float_test: %.9g\n", floats.at(0));
    return 1;
  }
  std::printf("success - float_test\n");

  auto vectors = cudaq::run(1, vector_double_test, third);
  if (vectors.size() != 1 || vectors[0] != std::vector<double>{third, -third}) {
    std::printf("FAILED - vector_double_test\n");
    return 1;
  }
  std::printf("success - vector_double_test\n");

  // Subnormal values are exact too.
  const double tiny = std::numeric_limits<double>::denorm_min();
  const float tinyFloat = std::numeric_limits<float>::denorm_min();
  auto tinyDoubles = cudaq::run(1, double_test, tiny);
  auto tinyFloats = cudaq::run(1, float_test, tinyFloat);
  if (tinyDoubles.size() != 1 || tinyDoubles[0] != tiny ||
      tinyFloats.size() != 1 || tinyFloats[0] != tinyFloat) {
    std::printf("FAILED - subnormal_test\n");
    return 1;
  }
  std::printf("success - subnormal_test\n");
  return 0;
}

// CHECK: success - double_test
// CHECK: success - float_test
// CHECK: success - vector_double_test
// CHECK: success - subnormal_test
