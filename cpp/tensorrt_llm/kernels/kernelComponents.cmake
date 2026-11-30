#
# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION &
# AFFILIATES. All rights reserved. SPDX-License-Identifier: Apache-2.0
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
#

add_library(tllm_kernel_cutlass_headers INTERFACE)
add_library(tllm::kernel_cutlass_headers ALIAS tllm_kernel_cutlass_headers)
target_include_directories(
  tllm_kernel_cutlass_headers
  INTERFACE ${CMAKE_BINARY_DIR}/_deps/cutlass-src/include
            ${CMAKE_BINARY_DIR}/_deps/cutlass-src/tools/util/include
            ${PROJECT_SOURCE_DIR}/tensorrt_llm/cutlass_extensions/include)
target_link_libraries(tllm_kernel_cutlass_headers INTERFACE tllm::common_cuda)

# Choose DEFAULT_ARCHITECTURES or EXTRA_ARCHITECTURES explicitly. Extra native
# architectures are appended only when requested in the build's original SM set.
# COMPILE_OPTIONS are private; callers guard language-specific options
# themselves. PRODUCT opts into facade whole-archive retention. Ordinary utility
# dependencies can serve production through normal archive extraction without
# this opt-in.
function(add_tllm_kernel_library target)
  set(options PRODUCT DEFAULT_ARCHITECTURES)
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

  set(sources)
  foreach(source IN LISTS ARG_SOURCES)
    list(APPEND sources "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/${source}")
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

  if(ARG_PRODUCT)
    set(TLLM_KERNEL_PRODUCT_TARGETS
        ${TLLM_KERNEL_PRODUCT_TARGETS} ${target}
        PARENT_SCOPE)
  endif()
endfunction()

if(ENABLE_MULTI_DEVICE)
  add_tllm_kernel_library(
    tllm_kernel_custom_all_reduce
    PRODUCT
    EXTRA_ARCHITECTURES
    89
    SOURCES
    customAllReduceKernels.cu
    LINK_LIBRARIES
    tllm::common_environment)
endif()

add_tllm_kernel_library(tllm_kernel_rms_norm PRODUCT EXTRA_ARCHITECTURES 89
                        SOURCES rmsnormKernels.cu)

add_tllm_kernel_library(
  tllm_kernel_all_reduce_fusion
  PRODUCT
  EXTRA_ARCHITECTURES
  89
  SOURCES
  communicationKernels/allReduceFusionKernels.cu
  communicationKernels/allReduceWorkspace.cu
  LINK_LIBRARIES
  tllm::common_environment
  tllm::runtime_ipc)

if(NOT USING_OSS_CUTLASS_ALLREDUCE_GEMM)
  add_library(tllm_kernel_gemm_all_reduce INTERFACE)
  add_library(tllm::kernel_gemm_all_reduce ALIAS tllm_kernel_gemm_all_reduce)
  target_link_libraries(tllm_kernel_gemm_all_reduce
                        INTERFACE ${INTERNAL_CUTLASS_KERNELS_TARGET})
endif()

add_tllm_kernel_library(tllm_kernel_logits PRODUCT EXTRA_ARCHITECTURES 89
                        SOURCES logitsBitmask.cu)

add_tllm_kernel_library(
  tllm_kernel_nvfp4_cold_page
  PRODUCT
  EXTRA_ARCHITECTURES
  89
  SOURCES
  nvfp4ColdPageKernels.cu
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(
  tllm_kernel_unfused_attention
  PRODUCT
  EXTRA_ARCHITECTURES
  89
  SOURCES
  attentionMask.cu
  gptKernels.cu
  unfusedAttentionKernels.cu
  unfusedAttentionKernels/unfusedAttentionKernels_2_bf16_bf16.cu
  unfusedAttentionKernels/unfusedAttentionKernels_2_bf16_fp4.cu
  unfusedAttentionKernels/unfusedAttentionKernels_2_bf16_fp8.cu
  unfusedAttentionKernels/unfusedAttentionKernels_2_bf16_int8.cu
  unfusedAttentionKernels/unfusedAttentionKernels_2_float_float.cu
  unfusedAttentionKernels/unfusedAttentionKernels_2_float_fp8.cu
  unfusedAttentionKernels/unfusedAttentionKernels_2_float_int8.cu
  unfusedAttentionKernels/unfusedAttentionKernels_2_half_fp4.cu
  unfusedAttentionKernels/unfusedAttentionKernels_2_half_fp8.cu
  unfusedAttentionKernels/unfusedAttentionKernels_2_half_half.cu
  unfusedAttentionKernels/unfusedAttentionKernels_2_half_int8.cu
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(
  tllm_kernel_sparse_attention PRODUCT EXTRA_ARCHITECTURES 89 SOURCES
  sparseAttentionKernels.cu)

add_tllm_kernel_library(
  tllm_kernel_mla
  PRODUCT
  EXTRA_ARCHITECTURES
  89
  SOURCES
  mlaKernels.cu
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(
  tllm_kernel_mla_chunked_prefill
  PRODUCT
  EXTRA_ARCHITECTURES
  89
  SOURCES
  mlaChunkedPrefill.cu
  LINK_LIBRARIES
  tllm::kernel_cutlass_headers)

add_tllm_kernel_library(
  tllm_kernel_moe_communication
  PRODUCT
  EXTRA_ARCHITECTURES
  89
  SOURCES
  moe/communication/fusedMoeCommKernels.cu
  LINK_LIBRARIES
  tllm::common_environment
  CUDA::cuda_driver)

add_tllm_kernel_library(
  tllm_kernel_moe_load_balance
  PRODUCT
  EXTRA_ARCHITECTURES
  89
  SOURCES
  moe/loadBalance/moeLoadBalanceKernels.cu
  LINK_LIBRARIES
  tllm::common_environment)

if(USING_OSS_CUTLASS_MOE_GEMM)
  add_tllm_kernel_library(
    tllm_kernel_moe_lora
    PRODUCT
    EXTRA_ARCHITECTURES
    89
    SOURCES
    moe/cutlass/moe_lora_pointer_expand.cu
    moe/cutlass/moe_lora_problem_builder.cu
    moe/cutlass/moe_lora_slot_expand.cu
    LINK_LIBRARIES
    tllm::kernel_cutlass_headers)
endif()

add_tllm_kernel_library(
  tllm_kernel_attention_mask
  PRODUCT
  EXTRA_ARCHITECTURES
  89
  SOURCES
  trtllmGenKernels/fmha/prepareCustomMask.cu
  LINK_LIBRARIES
  trtllm_gen_fmha_interface
  tllm::kernel_cutlass_headers)

add_tllm_kernel_library(
  tllm_kernel_cuda_core_gemm
  PRODUCT
  EXTRA_ARCHITECTURES
  89
  SOURCES
  cudaCoreGemm/cudaCoreGemm.cu
  LINK_LIBRARIES
  tllm::common_environment
  PUBLIC_LINK_LIBRARIES
  tllm::kernel_cutlass_headers)

add_tllm_kernel_library(
  tllm_kernel_gemm_utilities
  PRODUCT
  EXTRA_ARCHITECTURES
  89
  SOURCES
  cutlass_kernels/cutlass_heuristic.cpp
  cutlass_kernels/cutlass_preprocessors.cpp
  PUBLIC_LINK_LIBRARIES
  tllm::kernel_cutlass_headers)

list(APPEND TLLM_KERNEL_PRODUCT_TARGETS trtllm_gen_fp8_block_scale_moe_routing)

# Block-scale kernels use the configured SM set and unrestricted NVCC split
# compilation.
add_tllm_kernel_library(
  tllm_kernel_moe_block_scale
  PRODUCT
  DEFAULT_ARCHITECTURES
  COMPILE_OPTIONS
  "$<$<COMPILE_LANGUAGE:CUDA>:--split-compile=0>"
  SOURCES
  moe/trtllmGen/DevKernel.cu
  LINK_LIBRARIES
  tllm::kernel_cutlass_headers)

# Cascade follows the decoder SM set. Linux shard 0 retains it; Windows uses the
# facade.
set(cascade_product_policy)
if(WIN32)
  set(cascade_product_policy PRODUCT)
endif()
add_tllm_kernel_library(
  tllm_kernel_cascade_attention
  ${cascade_product_policy}
  DEFAULT_ARCHITECTURES
  SOURCES
  decoderMaskedMultiheadAttention/cascadeAttentionKernel.cu
  LINK_LIBRARIES
  tllm::common_environment)

if(WIN32)
  set(mmha_targets tllm::kernel_mmha_instantiations)
  list(APPEND TLLM_KERNEL_PRODUCT_TARGETS tllm_kernel_mmha_instantiations)
else()
  set(mmha_targets ${DECODER_SHARED_TARGET_0} ${DECODER_SHARED_TARGET_1})
endif()
add_tllm_kernel_library(
  tllm_kernel_mmha
  PRODUCT
  EXTRA_ARCHITECTURES
  89
  SOURCES
  decoderMaskedMultiheadAttention.cu
  LINK_LIBRARIES
  ${mmha_targets})

list(APPEND TLLM_KERNEL_PRODUCT_TARGETS trtllm_gen_fmha)

add_tllm_kernel_library(
  tllm_kernel_lora
  PRODUCT
  EXTRA_ARCHITECTURES
  89
  SOURCES
  groupGemm.cu
  splitkGroupGemm.cu
  lora/lora.cpp
  lora/loraGroupGEMMParamFillRowReorderFusion.cu
  PUBLIC_LINK_LIBRARIES
  tllm::common_cublas
  tllm::kernel_cutlass_headers
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(
  tllm_kernel_quantization
  PRODUCT
  EXTRA_ARCHITECTURES
  89
  SOURCES
  quantization.cu
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(tllm_kernel_pre_quant_scale PRODUCT EXTRA_ARCHITECTURES
                        89 SOURCES preQuantScaleKernel.cu)

add_library(tllm_kernel_moe_internal INTERFACE)
add_library(tllm::kernel_moe_internal ALIAS tllm_kernel_moe_internal)
target_link_libraries(
  tllm_kernel_moe_internal
  INTERFACE ${INTERNAL_CUTLASS_KERNELS_TARGET}
            CUDA::cuda_driver
            tllm::kernel_gemm_utilities
            tllm::kernel_fp8_block_scale_gemm
            tllm::kernel_lora
            tllm::kernel_pre_quant_scale
            tllm::common_environment)
if(NOT USING_OSS_CUTLASS_MOE_GEMM)
  add_library(tllm::kernel_moe ALIAS tllm_kernel_moe_internal)
endif()
