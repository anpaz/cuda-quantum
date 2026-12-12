/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "CUDAQTestUtils.h"
#include "common/RecordDecoder.h"
#include "nvqir/CircuitSimulator.h"
#include <cmath>
#include <limits>

using namespace cudaq::records;
using Kind = Value::Kind;

namespace {
/// The envelope line of a record, with the label as it appears in the log.
std::string env(std::optional<std::string> encodedLabel = std::nullopt) {
  std::string label = "cudaq.record.v1";
  if (encodedLabel)
    label += ":" + *encodedLabel;
  return "OUTPUT\tTUPLE\t1\t" + label + "\n";
}
} // namespace

CUDAQ_TEST(RecordDecoder, scalars) {
  std::string log = env("flag") + "OUTPUT\tBOOL\ttrue\ti1\n" + env("n") +
                    "OUTPUT\tINT\t-7\ti32\n" + env() +
                    "OUTPUT\tDOUBLE\t0.5\tf64\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.records.size(), 3u);
  EXPECT_EQ(r.records[0].ordinal, 0u);
  EXPECT_EQ(r.records[0].label, "flag");
  EXPECT_EQ(r.records[0].value.kind, Kind::Bool);
  EXPECT_TRUE(r.records[0].value.b);
  EXPECT_EQ(r.records[1].value.kind, Kind::Int);
  EXPECT_EQ(r.records[1].value.i, -7);
  EXPECT_EQ(r.records[2].ordinal, 2u);
  EXPECT_FALSE(r.records[2].label.has_value());
  EXPECT_EQ(r.records[2].value.kind, Kind::Float);
  EXPECT_EQ(r.records[2].value.d, 0.5);
}

CUDAQ_TEST(RecordDecoder, emptyLogHasNoRecords) {
  auto r = decode("");
  EXPECT_TRUE(r.ok());
  EXPECT_TRUE(r.records.empty());
}

CUDAQ_TEST(RecordDecoder, structuresAndNestedContainers) {
  // tuple<i32, array<array<f64 x 2> x 2>, bool>
  std::string log = env("nested") + "OUTPUT\tTUPLE\t3\ttuple\n"
                                    "OUTPUT\tINT\t1\t.0\n"
                                    "OUTPUT\tARRAY\t2\t.1\n"
                                    "OUTPUT\tARRAY\t2\n"
                                    "OUTPUT\tDOUBLE\t1.5\n"
                                    "OUTPUT\tDOUBLE\t2.5\n"
                                    "OUTPUT\tARRAY\t2\n"
                                    "OUTPUT\tDOUBLE\t3.5\n"
                                    "OUTPUT\tDOUBLE\t4.5\n"
                                    "OUTPUT\tBOOL\tfalse\t.2\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok()) << *r.error;
  ASSERT_EQ(r.records.size(), 1u);
  auto &t = r.records[0].value;
  EXPECT_EQ(t.kind, Kind::Tuple);
  ASSERT_EQ(t.items.size(), 3u);
  EXPECT_EQ(t.items[0].i, 1);
  EXPECT_EQ(t.items[1].kind, Kind::Array);
  EXPECT_EQ(t.items[1].items[1].items[0].d, 3.5);
  EXPECT_FALSE(t.items[2].b);
}

CUDAQ_TEST(RecordDecoder, emptyValuesKeepTheirBoundary) {
  std::string log = env("empty tuple") + "OUTPUT\tTUPLE\t0\ttuple<>\n" +
                    env("empty array") + "OUTPUT\tARRAY\t0\tarray\n" +
                    env("after") + "OUTPUT\tBOOL\ttrue\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.records.size(), 3u);
  EXPECT_EQ(r.records[0].value.kind, Kind::Tuple);
  EXPECT_TRUE(r.records[0].value.items.empty());
  EXPECT_EQ(r.records[1].value.kind, Kind::Array);
  EXPECT_TRUE(r.records[1].value.items.empty());
  EXPECT_TRUE(r.records[2].value.b);
}

CUDAQ_TEST(RecordDecoder, dynamicArrayLengths) {
  std::string log = env() +
                    "OUTPUT\tARRAY\t2\n"
                    "OUTPUT\tBOOL\ttrue\n"
                    "OUTPUT\tBOOL\tfalse\n" +
                    env() + "OUTPUT\tARRAY\t0\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.records.size(), 2u);
  EXPECT_EQ(r.records[0].value.items.size(), 2u);
  EXPECT_EQ(r.records[1].value.items.size(), 0u);
}

CUDAQ_TEST(RecordDecoder, repeatedLabelsAreSeparateRecordsInLogOrder) {
  std::string log = env("x") + "OUTPUT\tINT\t1\n" + env("x") +
                    "OUTPUT\tINT\t2\n" + env("x") + "OUTPUT\tINT\t3\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.records.size(), 3u);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(r.records[i].ordinal, i);
    EXPECT_EQ(r.records[i].label, "x");
    EXPECT_EQ(r.records[i].value.i, static_cast<std::int64_t>(i + 1));
  }
}

CUDAQ_TEST(RecordDecoder, labelsArePercentDecoded) {
  std::string log = env("a%09b%0Ac%25d") + "OUTPUT\tINT\t1\n" + env("") +
                    "OUTPUT\tINT\t2\n" + env() + "OUTPUT\tINT\t3\n" +
                    env("caf\xc3\xa9:x %7f") + "OUTPUT\tINT\t4\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok()) << *r.error;
  ASSERT_EQ(r.records.size(), 4u);
  EXPECT_EQ(r.records[0].label, "a\tb\nc%d");
  // An empty label is kept, and is not the same as no label.
  EXPECT_EQ(r.records[1].label, "");
  EXPECT_FALSE(r.records[2].label.has_value());
  // Other bytes, including `:`, pass through; lowercase hex is accepted.
  EXPECT_EQ(r.records[3].label, "caf\xc3\xa9:x \x7f");
}

CUDAQ_TEST(RecordDecoder, integerBoundaries) {
  // The payload is the 64-bit sign-extended two's complement pattern.
  std::string log = env() + "OUTPUT\tINT\t-1\n" + env() +
                    "OUTPUT\tINT\t9223372036854775807\n" + env() +
                    "OUTPUT\tINT\t-9223372036854775808\n" + env() +
                    "OUTPUT\tINT\t-128\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok()) << *r.error;
  ASSERT_EQ(r.records.size(), 4u);
  EXPECT_EQ(r.records[0].value.i, -1);
  EXPECT_EQ(r.records[1].value.i, std::numeric_limits<std::int64_t>::max());
  EXPECT_EQ(r.records[2].value.i, std::numeric_limits<std::int64_t>::min());
  EXPECT_EQ(r.records[3].value.i, -128);
}

CUDAQ_TEST(RecordDecoder, nonFiniteFloats) {
  std::string log = env() + "OUTPUT\tDOUBLE\tinf\n" + env() +
                    "OUTPUT\tDOUBLE\t-inf\n" + env() + "OUTPUT\tDOUBLE\tnan\n" +
                    env() + "OUTPUT\tDOUBLE\t-0\n" + env() +
                    "OUTPUT\tDOUBLE\t1e-300\n" + env() +
                    "OUTPUT\tDOUBLE\t4.9406564584124654e-324\n" + env() +
                    "OUTPUT\tDOUBLE\t-nan\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok()) << r.error.value_or("");
  ASSERT_EQ(r.records.size(), 7u);
  EXPECT_TRUE(std::isinf(r.records[0].value.d) && r.records[0].value.d > 0);
  EXPECT_TRUE(std::isinf(r.records[1].value.d) && r.records[1].value.d < 0);
  EXPECT_TRUE(std::isnan(r.records[2].value.d));
  EXPECT_TRUE(std::signbit(r.records[3].value.d));
  EXPECT_EQ(r.records[3].value.d, 0.0);
  EXPECT_EQ(r.records[4].value.d, 1e-300);
  // A subnormal value is read exactly.
  EXPECT_EQ(r.records[5].value.d, std::numeric_limits<double>::denorm_min());
  EXPECT_TRUE(std::isnan(r.records[6].value.d));
}

CUDAQ_TEST(RecordDecoder, truncatedRecordIsNotReturned) {
  {
    // Envelope with no payload.
    auto r = decode(env() + "OUTPUT\tINT\t1\n" + env());
    EXPECT_TRUE(r.truncated);
    EXPECT_FALSE(r.error.has_value());
    ASSERT_EQ(r.records.size(), 1u);
  }
  {
    // A container cut off after its first element.
    auto r = decode(env() + "OUTPUT\tINT\t1\n" + env() +
                    "OUTPUT\tTUPLE\t2\n"
                    "OUTPUT\tBOOL\ttrue\n");
    EXPECT_TRUE(r.truncated);
    ASSERT_EQ(r.records.size(), 1u);
  }
  {
    // A line cut off mid-write has no terminator.
    auto r = decode(env() + "OUTPUT\tINT\t12");
    EXPECT_TRUE(r.truncated);
    EXPECT_TRUE(r.records.empty());
  }
  {
    // A partial line after a complete record.
    auto r = decode(env() + "OUTPUT\tINT\t1\nOUTPUT\tTUP");
    EXPECT_TRUE(r.truncated);
    ASSERT_EQ(r.records.size(), 1u);
  }
}

CUDAQ_TEST(RecordDecoder, malformedLogs) {
  auto bad = [&](const std::string &log) {
    auto r = decode(log);
    EXPECT_TRUE(r.error.has_value()) << log;
    EXPECT_FALSE(r.truncated) << log;
  };
  bad("OUTPUT\tINT\t1\n");                         // no envelope
  bad("OUTPUT\tTUPLE\t2\tcudaq.record.v1\n");      // envelope of wrong size
  bad("OUTPUT\tTUPLE\t1\tcudaq.record.v2\n");      // other encoding version
  bad("OUTPUT\tTUPLE\t1\tcudaq.record.v10\n");     // not the version's label
  bad("OUTPUT\tTUPLE\t1\tcudaq.record.v1.7\n");    // not the version's label
  bad(env("bad%2") + "OUTPUT\tINT\t1\n");          // truncated escape
  bad(env("bad%zz") + "OUTPUT\tINT\t1\n");         // not hex
  bad(env() + "OUTPUT\tINT\tabc\n");               // bad number
  bad(env() + "OUTPUT\tDOUBLE\t1.5x\n");           // bad number
  bad(env() + "OUTPUT\tDOUBLE\t 1.5\n");           // leading space
  bad(env() + "OUTPUT\tDOUBLE\t\n");               // no number
  bad(env() + "OUTPUT\tBOOL\tyes\n");              // bad Boolean
  bad(env() + "OUTPUT\tARRAY\t-1\n");              // bad count
  bad(env() + "OUTPUT\tRESULT\t0\tr0\n");          // not a record value
  bad("garbage\n");                                // not an output line
  bad(env() + "OUTPUT\tINT\t1\nOUTPUT\tINT\t2\n"); // value without envelope
}

CUDAQ_TEST(RecordDecoder, nestingIsLimited) {
  auto nested = [](std::size_t depth) {
    std::string log = env();
    for (std::size_t k = 1; k < depth; ++k)
      log += "OUTPUT\tTUPLE\t1\n";
    return log + "OUTPUT\tINT\t1\n";
  };
  // The envelope counts as one level.
  EXPECT_TRUE(decode(nested(maxNesting)).ok());
  auto r = decode(nested(maxNesting + 1));
  EXPECT_TRUE(r.error.has_value());
}

CUDAQ_TEST(RecordDecoder, errorKeepsEarlierRecords) {
  auto r = decode(env() + "OUTPUT\tINT\t1\n" + "OUTPUT\tTUPLE\t1\tother\n");
  ASSERT_TRUE(r.error.has_value());
  EXPECT_EQ(r.records.size(), 1u);
}

CUDAQ_TEST(RecordDecoder, envelopeInsidePayloadIsMalformed) {
  const std::string complete = env() + "OUTPUT\tINT\t1\n";
  for (const std::string_view payload : {"", "OUTPUT\tARRAY\t1\n"}) {
    auto r = decode(complete + env() + std::string(payload) + env("next") +
                    "OUTPUT\tINT\t2\n");
    EXPECT_FALSE(r.truncated);
    ASSERT_TRUE(r.error.has_value());
    EXPECT_NE(r.error->find("unexpected record envelope"), std::string::npos);
    ASSERT_EQ(r.records.size(), 1u);
    EXPECT_EQ(r.records.front().value.i, 1);
  }
}

CUDAQ_TEST(RecordDecoder, lineLengthIsLimited) {
  const std::string prefix = "OUTPUT\tINT\t1\t";
  const std::string line =
      prefix + std::string(maxLineBytes - prefix.size(), 'x');
  const std::string complete = env() + line + "\n";
  EXPECT_TRUE(decode(complete).ok());
  for (const std::string_view suffix : {"x", "x\n"}) {
    auto r = decode(complete + env() + line + std::string(suffix));
    EXPECT_FALSE(r.truncated);
    ASSERT_TRUE(r.error.has_value());
    EXPECT_NE(r.error->find("size limit"), std::string::npos);
    EXPECT_EQ(r.records.size(), 1u);
  }
}

CUDAQ_TEST(RecordDecoder, malformedFieldsHaveBoundedDiagnostics) {
  const std::string complete = env() + "OUTPUT\tINT\t1\n";
  const std::string excessiveFields =
      "OUTPUT\tINT\t1\t" + std::string(4096, '\t');
  const std::string invalidInteger = "OUTPUT\tINT\t" + std::string(4096, 'x');
  for (const auto &line : {excessiveFields, invalidInteger}) {
    auto r = decode(complete + env() + line + "\n");
    ASSERT_TRUE(r.error.has_value());
    EXPECT_LT(r.error->size(), 128u);
    EXPECT_TRUE(r.error->ends_with("at line 4"));
    EXPECT_EQ(r.records.size(), 1u);
  }
}

CUDAQ_TEST(RecordDecoder, allocationBudgetKeepsEarlierRecords) {
  const std::string complete = env() + "OUTPUT\tINT\t1\n";
  auto expectLimit = [&](const std::string &next, std::size_t budget) {
    auto r = decode(complete + next, budget);
    ASSERT_TRUE(r.error.has_value());
    EXPECT_NE(r.error->find("allocation budget"), std::string::npos);
    EXPECT_FALSE(r.truncated);
    ASSERT_EQ(r.records.size(), 1u);
    EXPECT_EQ(r.records.front().value.i, 1);
  };
  EXPECT_TRUE(decode(complete, sizeof(Record)).ok());
  expectLimit(complete, 2 * sizeof(Record));
  EXPECT_TRUE(decode(complete + complete, 3 * sizeof(Record)).ok());
  expectLimit(env() + "OUTPUT\tARRAY\t2\n"
                      "OUTPUT\tINT\t2\n"
                      "OUTPUT\tINT\t3\n",
              sizeof(Record) + 2 * sizeof(Value));
  expectLimit(env(std::string(1024, 'x')) + "OUTPUT\tINT\t2\n",
              3 * sizeof(Record));
}

CUDAQ_TEST(RecordDecoder, declaredCountDoesNotAllocateStorage) {
  auto r = decode(env() + "OUTPUT\tARRAY\t18446744073709551615\n",
                  /*allocationBudget=*/0);
  EXPECT_TRUE(r.truncated);
  EXPECT_FALSE(r.error.has_value());
  EXPECT_TRUE(r.records.empty());
}

//===----------------------------------------------------------------------===//
// What NVQIR writes
//===----------------------------------------------------------------------===//

extern "C" {
void __quantum__rt__tuple_record_output(std::uint64_t, const char *);
void __quantum__rt__array_record_output(std::uint64_t, const char *);
void __quantum__rt__double_record_output(double, const char *);
}

namespace nvqir {
CircuitSimulator *getCircuitSimulatorInternal();
}
extern "C" void __nvqir__setCircuitSimulator(nvqir::CircuitSimulator *);
extern "C" nvqir::CircuitSimulator *getCircuitSimulator_qpp();

CUDAQ_TEST(RecordDecoder, nvqirDoublesRoundTrip) {
  __nvqir__setCircuitSimulator(getCircuitSimulator_qpp());
  auto *sim = nvqir::getCircuitSimulatorInternal();
  sim->outputLog.clear();
  // Doubles are written with the fewest digits that read back exactly, inside
  // a record or not.
  __quantum__rt__double_record_output(0.1, "f64");
  __quantum__rt__double_record_output(3.14159265358979, "f64");
  __quantum__rt__double_record_output(1.0 / 3.0, "f64");
  EXPECT_EQ(sim->outputLog, "OUTPUT\tDOUBLE\t0.1\tf64\n"
                            "OUTPUT\tDOUBLE\t3.14159265358979\tf64\n"
                            "OUTPUT\tDOUBLE\t0.3333333333333333\tf64\n");
  sim->outputLog.clear();

  const double values[] = {0.1,
                           3.14159265358979,
                           1.0 / 3.0,
                           -0.0,
                           1e-300,
                           std::numeric_limits<double>::denorm_min(),
                           std::numeric_limits<double>::max(),
                           std::numeric_limits<double>::lowest(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()};
  __quantum__rt__tuple_record_output(1, "cudaq.record.v1:values");
  __quantum__rt__array_record_output(std::size(values), "array");
  for (double v : values)
    __quantum__rt__double_record_output(v, "f64");

  auto r = decode(sim->outputLog);
  ASSERT_TRUE(r.ok()) << r.error.value_or("");
  ASSERT_EQ(r.records.size(), 1u);
  EXPECT_EQ(r.records[0].label, "values");
  auto &items = r.records[0].value.items;
  ASSERT_EQ(items.size(), std::size(values));
  for (std::size_t i = 0; i < items.size(); ++i) {
    EXPECT_EQ(items[i].d, values[i]) << i;
    EXPECT_EQ(std::signbit(items[i].d), std::signbit(values[i])) << i;
  }
  sim->outputLog.clear();
}
