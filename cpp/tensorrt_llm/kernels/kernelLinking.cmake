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

include(
  "${CMAKE_CURRENT_LIST_DIR}/../../cmake/modules/tllm_kernel_library.cmake")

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
