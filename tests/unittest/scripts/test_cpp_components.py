# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU-only regression coverage for CMake components and test helpers."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only
REPO_ROOT = Path(__file__).resolve().parents[3]


def configure_kernel_ownership_fixture(tmp_path: Path, extra: str = "") -> Path:
    if not shutil.which("cmake") or not shutil.which("ninja"):
        pytest.skip("CMake and Ninja are required for ownership integration coverage")
    module = REPO_ROOT / "cpp/tensorrt_llm/kernels/kernelSourceOwnership.cmake"
    (tmp_path / "owned.cpp").write_text("int owned() { return 1; }\n")
    (tmp_path / "CMakeLists.txt").write_text(
        f'''cmake_minimum_required(VERSION 3.27)
project(kernel_ownership LANGUAGES CXX)
include("{module.as_posix()}")
add_library(owner STATIC owned.cpp)
{extra}
tllm_check_kernel_source_ownership(TARGETS owner ${{other_targets}}
  ${{delegation}} ${{ownership_options}})
'''
    )
    return tmp_path / "build"


def test_new_kernel_file_fails_reconfiguration_before_compilation(tmp_path: Path) -> None:
    build_dir = configure_kernel_ownership_fixture(tmp_path)
    subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    (tmp_path / "unowned.cpp").write_text("#error This file must not be compiled\n")
    result = subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "owner"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode
    assert "Kernel source has no explicit owner: unowned.cpp" in result.stdout + result.stderr
    assert not list(build_dir.rglob("*.o"))


@pytest.mark.parametrize("case", ["disabled", "unowned", "missing", "compiled"])
def test_disabled_kernel_sources_are_explicit_and_uncompiled(tmp_path: Path, case: str) -> None:
    (tmp_path / "optional.cpp").write_text("#error Disabled kernel must not be compiled\n")
    source = "missing.cpp" if case == "missing" else "optional.cpp"
    extra = f"set(ownership_options DISABLED_SOURCES {source})"
    if case == "unowned":
        (tmp_path / "unowned.cpp").write_text("#error Undeclared kernel must not be compiled\n")
    elif case == "compiled":
        extra += "\nadd_library(other STATIC optional.cpp)\nset(other_targets other)"
    build_dir = configure_kernel_ownership_fixture(tmp_path, extra)
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    errors = {
        "unowned": "Kernel source has no explicit owner: unowned.cpp",
        "missing": "Disabled kernel source is not in the inventory: missing.cpp",
        "compiled": "Disabled kernel source has an owner: optional.cpp: other",
    }
    if case in errors:
        assert result.returncode
        assert errors[case] in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "owner"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )


def test_duplicate_kernel_owners_fail_configuration(tmp_path: Path) -> None:
    build_dir = configure_kernel_ownership_fixture(
        tmp_path, "add_library(other STATIC owned.cpp)\nset(other_targets other)"
    )
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode
    assert "Kernel source has multiple owners: owned.cpp: owner, other" in result.stderr


@pytest.mark.parametrize("source", ["backend/optional.cpp", "backend_extra/unowned.cpp"])
def test_backend_delegation_has_directory_boundaries(tmp_path: Path, source: str) -> None:
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend/CMakeLists.txt").write_text(
        "file(GLOB sources CONFIGURE_DEPENDS *.cpp)\n"
        "if(sources)\n  add_library(backend_owner STATIC ${sources})\nendif()\n"
    )
    path = tmp_path / source
    path.parent.mkdir(exist_ok=True)
    path.write_text("int optional() { return 0; }\n")
    build_dir = configure_kernel_ownership_fixture(
        tmp_path, "add_subdirectory(backend)\nset(delegation DELEGATED_DIRECTORIES backend)"
    )
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if source.startswith("backend/"):
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode
        assert f"Kernel source has no explicit owner: {source}" in result.stderr


def test_missing_backend_definition_is_rejected(tmp_path: Path) -> None:
    build_dir = configure_kernel_ownership_fixture(
        tmp_path, "set(delegation DELEGATED_DIRECTORIES missing_backend)"
    )
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode
    assert "Missing delegated kernel build: missing_backend" in result.stderr


@pytest.mark.parametrize("spelling", ["sub/../owned.cpp", "alias.cpp"])
def test_kernel_ownership_resolves_physical_source_identity(tmp_path: Path, spelling: str) -> None:
    (tmp_path / "sub").mkdir()
    if spelling == "alias.cpp":
        (tmp_path / spelling).symlink_to("owned.cpp")
    build_dir = configure_kernel_ownership_fixture(
        tmp_path, f"add_library(other STATIC {spelling})"
    )
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode
    assert "Kernel source has multiple owners: owned.cpp" in result.stderr


@pytest.mark.parametrize("case", ["unconfigured", "unowned", "duplicate", "disabled"])
def test_delegation_requires_a_validated_inventory(tmp_path: Path, case: str) -> None:
    backend = tmp_path / "backend"
    backend.mkdir()
    (backend / "CMakeLists.txt").write_text(
        "add_library(backend_owner STATIC kernel.cpp)\n" if case == "duplicate" else ""
    )
    (backend / "kernel.cpp").write_text("int backend() { return 3; }\n")
    extra = "set(delegation DELEGATED_DIRECTORIES backend)"
    if case != "unconfigured":
        extra += "\nadd_subdirectory(backend)"
    if case == "duplicate":
        extra += "\ntarget_sources(owner PRIVATE backend/kernel.cpp)"
    if case == "disabled":
        extra += (
            '\ntllm_disable_kernel_sources(REASON "Backend disabled" SOURCES backend/kernel.cpp)'
        )
    build_dir = configure_kernel_ownership_fixture(tmp_path, extra)
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if case == "disabled":
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode
        expected = {
            "unconfigured": "Delegated kernel build was not configured: backend",
            "unowned": "Kernel source has no explicit owner: backend/kernel.cpp",
            "duplicate": "Kernel source has multiple owners: backend/kernel.cpp",
        }
        assert expected[case] in result.stderr


@pytest.mark.parametrize(
    ("case", "configuration"),
    [
        (case, config)
        for case in ("conditional", "computed", "inactive")
        for config in ("Debug", "Release")
    ]
    + [
        (case, "Debug")
        for case in ("forwarded", "variant", "stale_variant", "generated", "unowned_generated")
    ],
)
def test_evaluated_kernel_ownership_before_compilation(
    tmp_path: Path, configuration: str, case: str
) -> None:
    (tmp_path / "other.cpp").write_text("int other() { return 2; }\n")
    extra = "add_library(other STATIC other.cpp)\n"
    expected = ""
    if case in ("conditional", "computed"):
        source = "owned.cpp" if case == "conditional" else "own$<1:ed>.cpp"
        extra += f'target_sources(other PRIVATE "$<$<CONFIG:Debug>:${{CMAKE_CURRENT_SOURCE_DIR}}/{source}>")'
        if configuration == "Debug":
            expected = "Kernel source has multiple owners: source/owned.cpp"
    elif case == "forwarded":
        (tmp_path / "forward.cpp").write_text("int forwarded() { return 3; }\n")
        extra += "add_library(objects OBJECT forward.cpp)\n"
        extra += 'target_sources(owner PRIVATE "$<TARGET_OBJECTS:objects>")'

    elif case in ("variant", "stale_variant"):
        if case == "variant":
            extra += "target_sources(other PRIVATE owned.cpp)\n"
        extra += "target_compile_options(other PRIVATE -fsanitize=undefined)\n"
        source = "owned.cpp"
        extra += (
            "tllm_allow_kernel_source_variant(BASE_TARGET owner VARIANT_TARGET other "
            f'REASON "UBSan" SOURCES {source})'
        )
        if case == "stale_variant":
            expected = "Invalid or stale kernel variant"
    elif case == "inactive":
        (tmp_path / "optional.cpp").write_text("int optional() { return 3; }\n")
        extra += 'target_sources(owner PRIVATE "$<$<CONFIG:Debug>:${CMAKE_CURRENT_SOURCE_DIR}/optional.cpp>")\n'
        extra += (
            "set(ownership_options DISABLED_SOURCES "
            '"$<$<NOT:$<CONFIG:Debug>>:${CMAKE_CURRENT_SOURCE_DIR}/optional.cpp>")'
        )
    else:
        extra += 'set(generated "${CMAKE_CURRENT_BINARY_DIR}/generated.cpp")\n'
        if case == "unowned_generated":
            extra += 'set(ownership_options GENERATED_SOURCES "${generated}")\n'
            expected = "Kernel source has no explicit owner"
        else:
            (tmp_path / "template.txt").write_text("int generated() { return 5; }\n")
            extra += (
                'add_custom_command(OUTPUT "${generated}" COMMAND "${CMAKE_COMMAND}" -E copy '
                '"${CMAKE_CURRENT_SOURCE_DIR}/template.txt" "${generated}")\n'
            )
            extra += 'add_library(generated_owner OBJECT "${generated}")\n'
            extra += 'target_sources(other PRIVATE "$<1:${generated}>")\n'
            expected = "Kernel source has multiple owners: build/generated.cpp"
    build_dir = configure_kernel_ownership_fixture(tmp_path, extra)
    configured = subprocess.run(
        [
            "cmake",
            "-S",
            str(tmp_path),
            "-B",
            str(build_dir),
            "-G",
            "Ninja",
            f"-DCMAKE_BUILD_TYPE={configuration}",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if configured.returncode:
        assert expected, configured.stderr
        assert expected in " ".join(configured.stderr.split())
    else:
        result = subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "owner"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if expected:
            assert result.returncode
            assert expected in " ".join((result.stdout + result.stderr).split())
            assert not list(build_dir.rglob("*.o"))
        else:
            assert result.returncode == 0, result.stdout + result.stderr


def test_kernel_ownership_uses_the_requested_multi_config(tmp_path: Path) -> None:
    extra = """set(CMAKE_CONFIGURATION_TYPES "Debug;Release" CACHE STRING "" FORCE)
add_library(other STATIC other.cpp)
target_sources(other PRIVATE "$<$<CONFIG:Release>:${CMAKE_CURRENT_SOURCE_DIR}/owned.cpp>")
"""
    (tmp_path / "other.cpp").write_text("int other() { return 2; }\n")
    build_dir = configure_kernel_ownership_fixture(tmp_path, extra)
    subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja Multi-Config"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    for configuration in ("Debug", "Release"):
        result = subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "owner", "--config", configuration],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if configuration == "Debug":
            assert result.returncode == 0, result.stdout + result.stderr
        else:
            assert result.returncode
            assert "Kernel source has multiple owners" in result.stdout + result.stderr
            assert "configuration: Release" in result.stdout + result.stderr
            assert not list(build_dir.glob("CMakeFiles/owner.dir/Release/*.o"))


def test_external_target_cannot_hide_generator_selected_kernel(tmp_path: Path) -> None:
    external = tmp_path.parent / (tmp_path.name + "-external")
    external.mkdir()
    (external / "CMakeLists.txt").write_text(
        f'add_library(other STATIC "{tmp_path}/other.cpp" "$<1:{tmp_path}/owned.cpp>")\n'
    )
    (tmp_path / "other.cpp").write_text("int other() { return 2; }\n")
    build_dir = configure_kernel_ownership_fixture(
        tmp_path, f'add_subdirectory("{external}" external-build)'
    )
    subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    result = subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "other"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode
    assert "Kernel source has multiple owners" in result.stdout + result.stderr
    assert not list(build_dir.rglob("*.o"))


def test_missing_kernel_manifest_stops_direct_compilation(tmp_path: Path) -> None:
    build_dir = configure_kernel_ownership_fixture(tmp_path)
    subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    next(build_dir.glob("tllm_kernel_ownership-*.tsv")).unlink()
    result = subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "owner"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode
    assert "Missing kernel source-ownership manifest" in result.stdout + result.stderr
    assert not list(build_dir.rglob("*.o"))


def _write_kernel_helper(tmp_path: Path) -> None:
    module = (REPO_ROOT / "cpp/tensorrt_llm/kernels/kernelComponents.cmake").read_text()
    start = module.index("function(add_tllm_kernel_library target)")
    end = module.index("endfunction()", start) + len("endfunction()")
    architectures = REPO_ROOT / "cpp/cmake/modules/cuda_configuration.cmake"
    (tmp_path / "helper.cmake").write_text(
        f'include("{architectures.as_posix()}")\n' + module[start:end] + "\n"
    )


def test_kernel_helper_keeps_implementation_usage_private(tmp_path: Path) -> None:
    if not shutil.which("cmake") or not shutil.which("ninja"):
        pytest.skip("CMake and Ninja are required for kernel helper integration coverage")
    _write_kernel_helper(tmp_path)
    (tmp_path / "public.h").write_text("int component();\n")
    (tmp_path / "private.h").write_text("int implementation();\n")
    (tmp_path / "implementation.cpp").write_text("int implementation() { return 7; }\n")
    (tmp_path / "component.cpp").write_text(
        '#include "private.h"\n#ifndef PRIVATE_USAGE\n#error Missing private usage\n#endif\n'
        "#ifndef PRIVATE_KERNEL_OPTION\n#error Missing private kernel compile option\n#endif\n"
        "int component() { return implementation(); }\n"
    )
    (tmp_path / "consumer.cpp").write_text(
        '#include "public.h"\n#ifdef PRIVATE_USAGE\n#error Private usage leaked\n#endif\n'
        "#ifdef PRIVATE_KERNEL_OPTION\n#error Kernel compile option leaked\n#endif\n"
        "#ifndef PUBLIC_USAGE\n#error Missing public usage\n#endif\n"
        "int main() { return component() == 7 ? 0 : 1; }\n"
    )
    (tmp_path / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.27)
project(kernel_helper LANGUAGES CXX)
function(add_cuda_architectures)
endfunction()
add_library(common INTERFACE)
add_library(tllm::common_cuda ALIAS common)
add_library(public_headers INTERFACE)
target_compile_definitions(public_headers INTERFACE PUBLIC_USAGE)
add_library(implementation STATIC implementation.cpp)
target_compile_definitions(implementation INTERFACE PRIVATE_USAGE)
include(helper.cmake)
add_tllm_kernel_library(tllm_kernel_example DEFAULT_ARCHITECTURES SOURCES component.cpp
  COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CXX>:-DPRIVATE_KERNEL_OPTION>"
  LINK_LIBRARIES implementation PUBLIC_LINK_LIBRARIES public_headers)
add_executable(consumer consumer.cpp)
target_link_libraries(consumer PRIVATE tllm::kernel_example)
"""
    )
    build_dir = tmp_path / "build"
    subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "consumer"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    executable = "consumer.exe" if sys.platform == "win32" else "consumer"
    subprocess.run([str(build_dir / executable)], check=True, timeout=30)


@pytest.mark.parametrize(
    ("arguments", "diagnostic"),
    [
        ("SOURCES component.cpp", "choose DEFAULT_ARCHITECTURES or EXTRA_ARCHITECTURES"),
        (
            "DEFAULT_ARCHITECTURES EXTRA_ARCHITECTURES 89 SOURCES component.cpp",
            "architecture policies are mutually exclusive",
        ),
        ("DEFAULT_ARCHITECTURES", "explicit kernel sources are required"),
        ("DEFAULT_ARCHITECTURES SOURCES", "invalid or incomplete kernel arguments"),
        (
            "DEFAULT_ARCHITECTURES EXTRA_ARCHITECTURES SOURCES component.cpp",
            "invalid or incomplete kernel arguments",
        ),
        (
            "DEFAULT_ARCHITECTURES COMPILE_OPTIONS SOURCES component.cpp",
            "invalid or incomplete kernel arguments",
        ),
        (
            "DEFAULT_ARCHITECTURES UNKNOWN_OPTION SOURCES component.cpp",
            "invalid or incomplete kernel arguments",
        ),
    ],
)
def test_kernel_helper_rejects_ambiguous_or_incomplete_policy(
    tmp_path: Path, arguments: str, diagnostic: str
) -> None:
    if not shutil.which("cmake"):
        pytest.skip("CMake is required")
    _write_kernel_helper(tmp_path)
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.27)\nproject(invalid_policy LANGUAGES NONE)\n"
        f"include(helper.cmake)\nadd_tllm_kernel_library(tllm_kernel_invalid {arguments})\n"
    )
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(tmp_path / "build")],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode
    assert diagnostic in " ".join(result.stderr.split())


@pytest.mark.parametrize("requested", ["80", "89"])
def test_kernel_helper_architectures_and_product_opt_in(tmp_path: Path, requested: str) -> None:
    if not shutil.which("cmake"):
        pytest.skip("CMake is required")
    _write_kernel_helper(tmp_path)
    (tmp_path / "component.cpp").write_text("int component() { return 1; }\n")
    base = "80-real" if requested == "80" else "86-real"
    expected = base if requested == "80" else base + ";89-real"
    (tmp_path / "CMakeLists.txt").write_text(
        f'''cmake_minimum_required(VERSION 3.27)
project(kernel_policy LANGUAGES CXX)
set(CMAKE_CUDA_ARCHITECTURES "{base}")
set(CMAKE_CUDA_ARCHITECTURES_ORIG {requested})
set(CMAKE_CUDA_MIN_ARCHITECTURE_HAS_ACCEL 90)
add_library(common INTERFACE)
add_library(tllm::common_cuda ALIAS common)
include(helper.cmake)
add_tllm_kernel_library(tllm_kernel_product PRODUCT EXTRA_ARCHITECTURES 89 SOURCES component.cpp)
add_tllm_kernel_library(tllm_kernel_default DEFAULT_ARCHITECTURES SOURCES component.cpp)
add_tllm_kernel_library(tllm_kernel_other EXTRA_ARCHITECTURES 90 SOURCES component.cpp)
get_target_property(product_archs tllm_kernel_product CUDA_ARCHITECTURES)
get_target_property(default_archs tllm_kernel_default CUDA_ARCHITECTURES)
get_target_property(other_archs tllm_kernel_other CUDA_ARCHITECTURES)
if(NOT product_archs STREQUAL "{expected}" OR NOT default_archs STREQUAL "{base}"
   OR NOT other_archs STREQUAL "{base}" OR NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "{base}")
  message(FATAL_ERROR "Architecture policy changed coverage or leaked to another target")
endif()
if(NOT TLLM_KERNEL_PRODUCT_TARGETS STREQUAL "tllm_kernel_product")
  message(FATAL_ERROR "Only explicitly retained components may enter the product list")
endif()
'''
    )
    subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(tmp_path / "build")],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )


@pytest.mark.parametrize(
    "component,windows",
    [("cascade_attention", False), ("cascade_attention", True), ("moe_block_scale", False)],
)
def test_kernel_helper_special_callers_keep_platform_policy(
    tmp_path: Path, component: str, windows: bool
) -> None:
    if not shutil.which("cmake"):
        pytest.skip("CMake is required")
    _write_kernel_helper(tmp_path)
    module = (REPO_ROOT / "cpp/tensorrt_llm/kernels/kernelComponents.cmake").read_text()
    target = "tllm_kernel_" + component
    position = module.index(target, module.index("endfunction()"))
    start = (
        module.index("set(cascade_product_policy)")
        if component == "cascade_attention"
        else module.rfind("add_tllm_kernel_library(", 0, position)
    )
    end = module.index(")\n", position) + 1
    declaration = module[start:end]
    source = (
        "decoderMaskedMultiheadAttention/cascadeAttentionKernel.cu"
        if component == "cascade_attention"
        else "moe/trtllmGen/DevKernel.cu"
    )
    path = tmp_path / source
    path.parent.mkdir(parents=True)
    path.write_text("int kernel() { return 1; }\n")
    retained = windows or component == "moe_block_scale"
    option_check = (
        "get_target_property(options " + target + " COMPILE_OPTIONS)\n"
        'if(NOT "$<$<COMPILE_LANGUAGE:CUDA>:--split-compile=0>" IN_LIST options)\n'
        '  message(FATAL_ERROR "Missing private CUDA split-compile option")\nendif()\n'
        if component == "moe_block_scale"
        else ""
    )
    (tmp_path / "CMakeLists.txt").write_text(
        f'''cmake_minimum_required(VERSION 3.27)
project(kernel_special_policy LANGUAGES CXX)
set(WIN32 {"TRUE" if windows else "FALSE"})
set(CMAKE_CUDA_ARCHITECTURES 86-real)
set(CMAKE_CUDA_ARCHITECTURES_ORIG 89)
set(CMAKE_CUDA_MIN_ARCHITECTURE_HAS_ACCEL 90)
set_source_files_properties("{source}" PROPERTIES LANGUAGE CXX)
add_library(common INTERFACE)
add_library(tllm::common_cuda ALIAS common)
add_library(tllm::common_environment ALIAS common)
add_library(tllm::kernel_cutlass_headers ALIAS common)
include(helper.cmake)
{declaration}
get_target_property(archs {target} CUDA_ARCHITECTURES)
if(NOT archs STREQUAL "86-real")
  message(FATAL_ERROR "Special component unexpectedly gained native SM89")
endif()
if({"NOT" if retained else ""} "{target}" IN_LIST TLLM_KERNEL_PRODUCT_TARGETS)
  message(FATAL_ERROR "Incorrect platform-specific retention")
endif()
{option_check}
'''
    )
    subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(tmp_path / "build")],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )


@pytest.mark.parametrize("build_tests", [False, True])
def test_kernel_product_retention_preserves_exports_without_test_payload(
    tmp_path: Path, build_tests: bool
) -> None:
    if sys.platform != "linux" or not all(shutil.which(tool) for tool in ("cmake", "ninja", "nm")):
        pytest.skip("Linux, CMake, Ninja and nm are required for final-link coverage")
    _write_kernel_helper(tmp_path)
    for name, body in {
        "product.cpp": 'extern "C" int retainedProduct() { return 42; }\n',
        "used.cpp": 'extern "C" int utilityUsed() { return 7; }\n',
        "unused.cpp": 'extern "C" int utilityUnused() { return 8; }\n',
        "test_only.cpp": 'extern "C" int testOnly() { return 9; }\n',
        "facade.cpp": 'extern "C" int utilityUsed(); extern "C" int facade() { return utilityUsed(); }\n',
        "main.cpp": 'extern "C" int facade(); int main() { return facade() == 7 ? 0 : 1; }\n',
        "test_main.cpp": 'extern "C" int testOnly(); int main() { return testOnly() == 9 ? 0 : 1; }\n',
    }.items():
        (tmp_path / name).write_text(body)
    (tmp_path / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.27)
project(product_retention LANGUAGES CXX)
option(BUILD_TESTS "Build test-only component" OFF)
add_library(common INTERFACE)
add_library(tllm::common_cuda ALIAS common)
include(helper.cmake)
add_tllm_kernel_library(tllm_kernel_utility DEFAULT_ARCHITECTURES SOURCES used.cpp unused.cpp)
add_tllm_kernel_library(tllm_kernel_product PRODUCT DEFAULT_ARCHITECTURES SOURCES product.cpp
  LINK_LIBRARIES tllm::kernel_utility)
if(BUILD_TESTS)
  add_tllm_kernel_library(tllm_kernel_test_only DEFAULT_ARCHITECTURES SOURCES test_only.cpp)
  add_executable(testOnlySmoke test_main.cpp)
  target_link_libraries(testOnlySmoke PRIVATE tllm::kernel_test_only)
endif()
add_library(facade SHARED facade.cpp)
foreach(component IN LISTS TLLM_KERNEL_PRODUCT_TARGETS)
  target_link_libraries(facade PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,${component}>")
  set_property(TARGET facade PROPERTY LINK_LIBRARY_OVERRIDE_${component} WHOLE_ARCHIVE)
endforeach()
add_executable(facadeSmoke main.cpp)
target_link_libraries(facadeSmoke PRIVATE facade)
"""
    )
    build_dir = tmp_path / "build"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(tmp_path),
            "-B",
            str(build_dir),
            "-G",
            "Ninja",
            f"-DBUILD_TESTS={'ON' if build_tests else 'OFF'}",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    targets = ["facadeSmoke", *(["testOnlySmoke"] if build_tests else [])]
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", *targets],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    for target in targets:
        subprocess.run([str(build_dir / target)], check=True, timeout=30)
    symbols = subprocess.run(
        ["nm", "--defined-only", "-D", str(build_dir / "libfacade.so")],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    names = {line.split()[-1] for line in symbols.stdout.splitlines()}
    assert {"retainedProduct", "utilityUsed", "facade"} <= names
    assert names.isdisjoint({"utilityUnused", "testOnly"})


def test_delegation_names_build_definition_outside_source_directory(tmp_path: Path) -> None:
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend/optional.cpp").write_text("int optional() { return 0; }\n")
    (tmp_path / "backend_build").mkdir()
    (tmp_path / "backend_build/CMakeLists.txt").write_text(
        "add_library(backend_owner STATIC ../backend/optional.cpp)\n"
    )
    build_dir = configure_kernel_ownership_fixture(
        tmp_path,
        "add_subdirectory(backend_build)\nset(delegation DELEGATED_DIRECTORIES backend=backend_build)",
    )
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("shared_facade", [False, True])
def test_generated_fmha_objects_survive_private_object_consumer(
    tmp_path: Path, shared_facade: bool
) -> None:
    if not all(shutil.which(tool) for tool in ("cmake", "c++", "nm")):
        pytest.skip("CMake, a C++ compiler, and nm are required")
    backend = REPO_ROOT / "cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/CMakeLists.txt"
    arch_loop = backend.read_text().split("foreach(arch IN ITEMS", 1)[1]
    generated = tmp_path / "generated/fmha_v2_cu"
    generated.mkdir(parents=True)
    (generated / "stub_sm80.cu").write_text("int generatedValue() { return 17; }\n")
    (generated / "unused_sm80.cu").write_text("int unusedGeneratedValue() { return 23; }\n")
    (generated / "unused_sm90.cu").write_text("int unusedArchitectureValue() { return 29; }\n")
    (tmp_path / "context.cpp").write_text(
        "int generatedValue(); int contextValue() { return generatedValue(); }\n"
    )
    (tmp_path / "packed_mask.cpp").write_text("int packedMask() { return 7; }\n")
    (tmp_path / "orchestrator.cpp").write_text(
        "int contextValue(); int orchestrate() { return contextValue(); }\n"
    )
    (tmp_path / "facade.cpp").write_text(
        "int orchestrate(); int facade() { return orchestrate(); }\n"
    )
    entry = "facade" if shared_facade else "orchestrate"
    (tmp_path / "family.cpp").write_text(
        f"int {entry}(); int packedMask(); int family() {{ return {entry}() + packedMask(); }}\n"
    )
    (tmp_path / "main.cpp").write_text(
        "int family(); int main() { return family() == 24 ? 0 : 1; }\n"
    )
    cmake = r"""
cmake_minimum_required(VERSION 3.20)
project(forwarded_fmha LANGUAGES CXX)
function(tllm_disable_kernel_sources)
endfunction()
set(CMAKE_CUDA_ARCHITECTURES_ORIG 80 90)
set(CMAKE_CUDA_MIN_ARCHITECTURE_HAS_FAMILY 100)
set(TRTLLM_FMHA_GEN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/generated")
set_source_files_properties("${TRTLLM_FMHA_GEN_DIR}/fmha_v2_cu/stub_sm80.cu"
                           "${TRTLLM_FMHA_GEN_DIR}/fmha_v2_cu/unused_sm80.cu"
                           "${TRTLLM_FMHA_GEN_DIR}/fmha_v2_cu/unused_sm90.cu"
                           PROPERTIES LANGUAGE CXX)
function(set_cuda_architectures)
endfunction()
add_library(context_attention_src STATIC context.cpp packed_mask.cpp)
set_target_properties(context_attention_src PROPERTIES POSITION_INDEPENDENT_CODE ON)
@ARCH_LOOP@
add_library(orchestrator STATIC orchestrator.cpp)
set_target_properties(orchestrator PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(orchestrator PRIVATE context_attention_src)
add_library(family OBJECT family.cpp)
if(@SHARED_FACADE@)
  add_library(facade SHARED facade.cpp)
  target_link_libraries(facade PRIVATE orchestrator)
  target_link_libraries(family PRIVATE facade context_attention_src)
else()
  target_link_libraries(family PRIVATE orchestrator context_attention_src)
endif()
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE family)
""".replace("@ARCH_LOOP@", "foreach(arch IN ITEMS" + arch_loop).replace(
        "@SHARED_FACADE@", "TRUE" if shared_facade else "FALSE"
    )
    (tmp_path / "CMakeLists.txt").write_text(cmake)
    build_dir = tmp_path / "build"
    for command in (
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir)],
        ["cmake", "--build", str(build_dir), "--target", "consumer"],
        [str(build_dir / "consumer")],
    ):
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stdout + result.stderr
    consumer_symbols = subprocess.run(
        ["nm", "-C", str(build_dir / "consumer")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "packedMask()" in consumer_symbols
    assert "unusedGeneratedValue()" not in consumer_symbols
    assert "unusedArchitectureValue()" not in consumer_symbols
    if shared_facade:
        facade = next(build_dir.glob("*facade.*"))
        facade_symbols = subprocess.run(
            ["nm", "-C", str(facade)], capture_output=True, text=True, check=True
        ).stdout
        assert "generatedValue()" in facade_symbols
        assert "packedMask()" not in facade_symbols
        assert "unusedGeneratedValue()" not in facade_symbols
        assert "unusedArchitectureValue()" not in facade_symbols


def test_extracted_kernel_families_preserve_product_archive_selection(tmp_path: Path) -> None:
    if sys.platform == "linux" and not shutil.which("readelf"):
        pytest.skip("readelf is required to inspect shared-library dependencies")
    if not all(shutil.which(tool) for tool in ("cmake", "ninja", "c++", "nm")):
        pytest.skip("CMake, Ninja, a C++ compiler, and nm are required")
    kernels = (REPO_ROOT / "cpp/tensorrt_llm/kernels/CMakeLists.txt").read_text()
    selection = kernels.split("include(kernelComponents.cmake)", 1)[1].split("# Marlin", 1)[0]
    facade = (REPO_ROOT / "cpp/tensorrt_llm/CMakeLists.txt").read_text()
    retention = "foreach(component IN LISTS TLLM_FACADE_COMPONENT_TARGETS)"
    retention += facade.split(retention, 1)[1].split("endforeach()", 1)[0] + "endforeach()"
    libraries = (
        "set(TRTLLM_LINK_LIBS" + facade.split("set(TRTLLM_LINK_LIBS", 1)[1].split(")", 1)[0] + ")"
    )
    compatibility_link = "target_link_libraries("
    compatibility_link += (
        facade.split("# Link kernel_src", 1)[1].split(compatibility_link, 1)[1].split(")", 1)[0]
        + ")"
    )
    for name, source in {
        "forced_backend": "int forcedBackend() { return 19; }",
        "facade_consumer": "int product(); int main() { return product() == 7 ? 0 : 1; }",
        "explicit": "int explicitlyRetained() { return 1; }",
        "needed": "int neededKernel() { return 7; }",
        "unused": "int unusedKernel() { return 3; }",
        "product": "int neededKernel(); int product() { return neededKernel(); }",
        "consumer": "int neededKernel(); int main() { return neededKernel() == 7 ? 0 : 1; }",
    }.items():
        (tmp_path / f"{name}.cpp").write_text(source + "\n")
    (tmp_path / "kernelComponents.cmake").write_text(
        """add_library(explicit_component STATIC explicit.cpp)
set(TLLM_KERNEL_PRODUCT_TARGETS explicit_component)
"""
    )
    (tmp_path / "residualKernelComponents.cmake").write_text(
        "add_library(residual_component STATIC needed.cpp unused.cpp)\n"
        "list(APPEND TLLM_KERNEL_PRODUCT_TARGETS residual_component)\n"
        'if(CMAKE_SYSTEM_NAME STREQUAL "Linux")\n'
        "  target_link_libraries(residual_component INTERFACE\n"
        "    -Wl,--no-as-needed forced_backend -Wl,--as-needed)\n"
        "endif()\n"
    )
    (tmp_path / "CMakeLists.txt").write_text(
        f"""cmake_minimum_required(VERSION 3.27)
project(kernel_retention LANGUAGES CXX)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_library(forced_backend SHARED forced_backend.cpp)
function(configure_components)
include(kernelComponents.cmake)
{selection}
add_library(kernels_src INTERFACE)
target_link_libraries(kernels_src INTERFACE ${{residual_kernel_components}})
endfunction()
configure_components()
set(TLLM_FACADE_COMPONENT_TARGETS ${{TLLM_KERNEL_PRODUCT_TARGETS}})
set(SHARED_TARGET product)
add_library(product SHARED product.cpp)
{retention}
{libraries}
foreach(library IN LISTS TRTLLM_LINK_LIBS)
  if(NOT TARGET ${{library}})
    add_library(${{library}} INTERFACE)
  endif()
endforeach()
target_link_libraries(${{SHARED_TARGET}} PUBLIC ${{TRTLLM_LINK_LIBS}})
{compatibility_link}
add_executable(facade_consumer facade_consumer.cpp)
target_link_libraries(facade_consumer PRIVATE product)
add_executable(consumer consumer.cpp)
target_link_libraries(consumer PRIVATE residual_component)
"""
    )
    build_dir = tmp_path / "build"
    for command in (
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        ["cmake", "--build", str(build_dir)],
    ):
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
    product = next(build_dir.glob("*product.*"))
    symbols = subprocess.run(
        ["nm", "-C", "--defined-only", str(product)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout
    assert "explicitlyRetained()" in symbols
    assert "neededKernel()" in symbols
    assert "unusedKernel()" not in symbols
    executable = "consumer.exe" if sys.platform == "win32" else "consumer"
    subprocess.run([str(build_dir / executable)], check=True, timeout=30)
    facade_executable = "facade_consumer.exe" if sys.platform == "win32" else "facade_consumer"
    subprocess.run([str(build_dir / facade_executable)], check=True, timeout=30)
    if sys.platform == "linux":

        def needed(path: Path) -> str:
            return subprocess.check_output(["readelf", "-d", str(path)], text=True, timeout=30)

        assert "libforced_backend.so" in needed(product)
        assert "libforced_backend.so" not in needed(build_dir / facade_executable)
