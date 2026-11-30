# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

include_guard(GLOBAL)

# Choose DEFAULT_ARCHITECTURES or EXTRA_ARCHITECTURES explicitly. Extra native
# architectures are appended only when requested in the build's original SM set.
# COMPILE_OPTIONS are private; callers guard language-specific options
# themselves. PRODUCT opts into facade whole-archive retention. Ordinary utility
# dependencies can serve production through normal archive extraction without
# this opt-in. ON_DEMAND registers ordinary dependencies with kernels_src.
function(add_tllm_kernel_library target)
  set(options PRODUCT ON_DEMAND DEFAULT_ARCHITECTURES)
  set(multi_value_args SOURCES LINK_LIBRARIES PUBLIC_LINK_LIBRARIES
                       INCLUDE_DIRECTORIES EXTRA_ARCHITECTURES COMPILE_OPTIONS)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "${options}" "" "${multi_value_args}")
  if(ARG_UNPARSED_ARGUMENTS OR ARG_KEYWORDS_MISSING_VALUES)
    message(FATAL_ERROR "${target}: invalid or incomplete kernel arguments")
  endif()
  if(NOT ARG_SOURCES)
    message(FATAL_ERROR "${target}: explicit kernel sources are required")
  endif()
  if(ARG_DEFAULT_ARCHITECTURES AND ARG_EXTRA_ARCHITECTURES)
    message(
      FATAL_ERROR "${target}: architecture policies are mutually exclusive")
  endif()
  if(NOT ARG_DEFAULT_ARCHITECTURES AND NOT ARG_EXTRA_ARCHITECTURES)
    message(
      FATAL_ERROR
        "${target}: choose DEFAULT_ARCHITECTURES or EXTRA_ARCHITECTURES")
  endif()

  if(ARG_PRODUCT AND ARG_ON_DEMAND)
    message(
      FATAL_ERROR "${target}: PRODUCT and ON_DEMAND are mutually exclusive")
  endif()
  set(sources)
  foreach(source IN LISTS ARG_SOURCES)
    get_filename_component(absolute_source "${source}" ABSOLUTE BASE_DIR
                           "${CMAKE_CURRENT_SOURCE_DIR}")
    list(APPEND sources "${absolute_source}")
  endforeach()
  add_library(${target} STATIC ${sources})
  string(REGEX REPLACE "^tllm_" "tllm::" alias ${target})
  add_library(${alias} ALIAS ${target})
  target_link_libraries(
    ${target}
    PUBLIC tllm::common_cuda ${ARG_PUBLIC_LINK_LIBRARIES}
    PRIVATE ${ARG_LINK_LIBRARIES})
  target_include_directories(${target} PRIVATE ${ARG_INCLUDE_DIRECTORIES})
  target_compile_features(${target} PUBLIC cxx_std_20)
  target_compile_options(
    ${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
                      ${ARG_COMPILE_OPTIONS})
  set_target_properties(
    ${target}
    PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 20
               CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  if(ARG_EXTRA_ARCHITECTURES)
    add_cuda_architectures(${target} ${ARG_EXTRA_ARCHITECTURES})
  endif()

  set_property(TARGET ${target} PROPERTY TLLM_KERNEL_ON_DEMAND ${ARG_ON_DEMAND})
  if(ARG_PRODUCT)
    set(TLLM_KERNEL_PRODUCT_TARGETS
        ${TLLM_KERNEL_PRODUCT_TARGETS} ${target}
        PARENT_SCOPE)
  elseif(ARG_ON_DEMAND)
    set(TLLM_ON_DEMAND_KERNEL_TARGETS
        ${TLLM_ON_DEMAND_KERNEL_TARGETS} ${target}
        PARENT_SCOPE)
  endif()
endfunction()

function(tllm_link_kernel_aggregate target)
  target_link_libraries(${target} PUBLIC ${TLLM_ON_DEMAND_KERNEL_TARGETS}
                                         trtllm_gen_fmha_interface)
endfunction()

function(tllm_link_kernel_facade target)
  foreach(component IN LISTS TLLM_KERNEL_PRODUCT_TARGETS)
    set_property(TARGET ${component} PROPERTY TLLM_FACADE_COMPONENT TRUE)
    target_link_libraries(${target}
                          PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,${component}>)
    set_property(TARGET ${target} PROPERTY LINK_LIBRARY_OVERRIDE_${component}
                                           WHOLE_ARCHIVE)
  endforeach()
  target_link_libraries(
    ${target}
    PRIVATE kernels_src
    PUBLIC cutlass_src)
  if(USING_OSS_CUTLASS_LOW_LATENCY_GEMM)
    target_link_libraries(${target} PRIVATE tllm::kernel_low_latency_gemm)
  endif()
  if(USING_OSS_CUTLASS_FP4_GEMM)
    target_link_libraries(${target} PRIVATE tllm::kernel_fp4_gemm)
  endif()
endfunction()

# Interface providers keep aliases visible even when the selected backend is a
# directory-scoped imported target.
function(tllm_add_kernel_provider alias backend)
  string(REPLACE "::" "_" target "${alias}")
  add_library(${target} INTERFACE)
  target_link_libraries(${target} INTERFACE ${backend})
  add_library(${alias} ALIAS ${target})
endfunction()
