<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# C++ Tests

Native test sources live in `unit_tests/`. The pytest wrappers in
[`tests/integration/defs/cpp`](../../tests/integration/defs/cpp/) select CTest
groups or native executables and prepare resources required by those tests.
Read the [C++ test guidance](AGENTS.md) before changing targets or build behavior.

## Run through pytest

Use a supported build environment with the matching TensorRT-LLM wheel and test
dependencies installed. Run these commands from the repository root to inspect
the available wrapper cases:

```bash
pytest tests/integration/defs/cpp/test_unit_tests.py --collect-only
pytest tests/integration/defs/cpp/test_multi_gpu.py --collect-only
```

The build fixtures first try the prebuilt C++ test bundle. If no applicable
bundle is available, they configure and build selected native targets. See
[CI bundle and source-build fallback](AGENTS.md#ci-bundle-and-source-build-fallback)
for bundle rules, supported fallback fixtures, and target selection.
The multi-GPU wrappers also use this bundle-first fixture.

Choose a collected case for your hardware and required GPU count. For example,
on a suitable SM90 system:

```bash
pytest 'tests/integration/defs/cpp/test_unit_tests.py::test_unit_tests[runtime-90]'
pytest 'tests/integration/defs/cpp/test_multi_gpu.py::test_mpi_utils[90]'
```

The MPI example uses four ranks. Runtime and batch-manager wrapper groups also
prepare LoRA test weights through the `lora_setup` fixture. Running native
executables directly does not perform that preparation.

## Build from source and run directly

From the repository root, build and install the wheel, then build the tests.
Replace `90` with the CUDA architecture needed by your tests:

```bash
CPP_BUILD_DIR=cpp/build
python3 scripts/build_wheel.py -a "90" --build_dir "${CPP_BUILD_DIR}"
pip install -r requirements-dev.txt
pip install build/tensorrt_llm*.whl
cmake --build "${CPP_BUILD_DIR}" --target google-tests --parallel "$(nproc)"
```

`google-tests` builds all enabled native tests. To build a directory subset, use
its recursive target, for example `cpp-tests-common`. Component targets such as
`common-tests` cover migrated tests for that owner and are not interchangeable
with directory targets.

For example, build the common directory's executables before running its CTest
group:

```bash
cmake --build "${CPP_BUILD_DIR}" --target cpp-tests-common
ctest --test-dir "${CPP_BUILD_DIR}/tests/unit_tests/common" --output-on-failure --output-junit "cpp-test-report.xml"
```

Run an individual test directly after building its target:

```bash
cmake --build "${CPP_BUILD_DIR}" --target optionalRefTest
"${CPP_BUILD_DIR}/tests/unit_tests/common/optionalRefTest"
```

After building all enabled tests and preparing their required resources, run
the full CTest tree with:

```bash
ctest --test-dir "${CPP_BUILD_DIR}" --output-on-failure --output-junit "cpp-test-report.xml"
```

Avoid scanning a CTest directory whose executables were only partially built.
For a single-target build, run that executable directly, as the compression and
FMHA head-104 wrappers do.

### Kernel components and Torch operator families

Kernel declarations use `ON_DEMAND` to select referenced archive members through
`kernels_src`. `PRODUCT` retains all component exports in `libtensorrt_llm.so`.
A component without either option is an ordinary utility dependency.
File placement does not select the retention policy. Consumers of an on-demand
component must declare its `tllm::kernel_*` target directly.

`kernels_src` packages specialized backend objects and on-demand components for
aggregate consumers. Retiring it requires moving the remaining backend-object
packaging and aggregate calls to explicit consumers; this series keeps that
compatibility contract intact. Whole-archiving all remaining components would
retain unused CUDA payloads and is not an equivalent replacement.

When adding or moving a Torch operator, update its family dependencies and
`unit_tests/thop/torch<Family>RegistrationTest.cpp`. These inventories intentionally
check schemas, dispatch keys, and the absence of unrelated family registrations.
The MoE, attention, and VisualGen tables are co-owned with their domain teams.
## Audit the C++ build graph

Run the audit in an existing configured build:

```bash
cmake --build "${CPP_BUILD_DIR}" --target check-build-graph
```

CMake supplies the evaluated dependencies, including configuration-specific
generator expressions, through its File API. The audit treats dependency
violations as errors and reports the shortest paths. The
[build-graph policy](../cmake/build_graph_policy.json) selects production
targets by name and source directory for facade, binding, test, and benchmark
restrictions. Component tests may link individual Torch operator families.
The named lightweight tests also have restrictions on kernel and attention
aggregates, and the audit checks their evaluated linker inputs for imported
Torch libraries.

Use `report-build-graph` to write the graph and findings without failing on
dependency violations. The CMake targets write `build-graph-<config>.json` in
the build directory. To set the report path or fail on advisories, invoke the
checker directly:

```bash
python3 scripts/check_cpp_build_graph.py \
  --build-dir "${CPP_BUILD_DIR}" --report /tmp/build-graph.json --strict
```

For a multi-config build, pass `--config` to the checker to select the
configuration. Reports include compiled source ownership, compile-unit counts,
and dependency counts. CUDA compile-unit counts measure translation units.

Baselines in `cpp/cmake/build_graph_baselines/<profile-hash>.json` match the
configured generator, build type, architecture, toolchain, and effective
options. A missing baseline is advisory in the default check. An explicitly
selected baseline must match the profile. After reviewing intentional
dependency changes, regenerate the matching baseline:

```bash
python3 scripts/check_cpp_build_graph.py \
  --build-dir "${CPP_BUILD_DIR}" --update-baseline
```

The checker refuses to capture a baseline containing dependency violations.
Intentional duplicate compilation is recorded in the policy by source pattern
and allowed owners, such as the MoE tests for the OSS and internal CUTLASS
implementations.

## Measure C++ component builds

The [component benchmark](../../scripts/benchmark_cpp_components.py) requires
a configured Ninja build. It records wall time, compile and link actions, and
build metadata. The default measures an incremental build. Use
`--clean-dependencies` to clean the selected targets and their dependencies
between phases and measure uncached, cache-fill, warm-cache, and steady-state
builds. This mode requires `ccache` on `PATH` and configured as both the C++
and CUDA compiler launcher. Configure those launchers with
`scripts/build_wheel.py --use_ccache` or set
`CMAKE_CXX_COMPILER_LAUNCHER=ccache` and
`CMAKE_CUDA_COMPILER_LAUNCHER=ccache` in CMake. Run the benchmark with exclusive
use of the build directory.

```bash
python3 scripts/benchmark_cpp_components.py \
  --build-dir "${CPP_BUILD_DIR}" \
  --targets stringUtilsTest executorConfigTest contextTransferCoordinatorTest \
  --jobs 16 --clean-dependencies \
  --leaf-source cpp/tensorrt_llm/common/stringUtils.cpp \
  --header cpp/include/tensorrt_llm/common/assert.h \
  --output /tmp/component-builds.json
```

The cache-fill and warm-cache phases share an isolated cache across the
selected targets. The source and header options update modification times
temporarily and restore the timestamps after the build. The script writes a
report after each completed phase and saves logs alongside it. Use a fresh
output name for each clean measurement series. Steady-state timings include
the graph audit.
