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

include(kernelLinking.cmake)

add_library(tllm_kernel_mhc_sm103 STATIC $<TARGET_OBJECTS:mhcSm103Kernels_src>)
add_library(tllm::kernel_mhc_sm103 ALIAS tllm_kernel_mhc_sm103)
set_property(TARGET tllm_kernel_mhc_sm103 PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET tllm_kernel_mhc_sm103 PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS
                                                   ON)
target_link_libraries(tllm_kernel_mhc_sm103 PUBLIC tllm::common_cuda)
list(APPEND TLLM_KERNEL_PRODUCT_TARGETS tllm_kernel_mhc_sm103)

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
  moe/loadBalance/adaptiveEplbKernels.cu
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

# Block-scale kernels use the configured architectures and unrestricted split
# compilation.
add_tllm_kernel_library(
  tllm_kernel_moe_block_scale
  PRODUCT
  DEFAULT_ARCHITECTURES
  COMPILE_OPTIONS
  "$<$<COMPILE_LANGUAGE:CUDA>:--split-compile=0>"
  SOURCES
  moe/trtllmGen/DevKernel.cu
  PUBLIC_LINK_LIBRARIES
  tllm::kernel_cutlass_headers)

# Linux shard 0 retains cascade. The Windows facade retains its static archive.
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
  # Cascade is owned by decoder_attention_0, which exports it to consumers.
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

set(low_latency_provider ${INTERNAL_CUTLASS_KERNELS_TARGET})
set(fp4_provider ${INTERNAL_CUTLASS_KERNELS_TARGET})
if(USING_OSS_CUTLASS_LOW_LATENCY_GEMM)
  set(low_latency_provider low_latency_gemm_src)
endif()
if(USING_OSS_CUTLASS_FP4_GEMM)
  set(fp4_provider fp4_gemm_src)
endif()
tllm_add_kernel_provider(tllm::kernel_low_latency_gemm ${low_latency_provider})
tllm_add_kernel_provider(tllm::kernel_fp4_gemm ${fp4_provider})
