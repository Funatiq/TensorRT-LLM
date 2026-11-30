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
include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/modules/tllm_build_graph.cmake")

function(_tllm_kernel_source_path source base output)
  get_filename_component(absolute "${source}" ABSOLUTE BASE_DIR "${base}")
  if(EXISTS "${absolute}")
    file(REAL_PATH "${absolute}" absolute)
  endif()
  set(${output}
      "${absolute}"
      PARENT_SCOPE)
endfunction()

function(tllm_disable_kernel_sources)
  cmake_parse_arguments(PARSE_ARGV 0 ARG "" "REASON" "SOURCES")
  if(ARG_UNPARSED_ARGUMENTS
     OR ARG_KEYWORDS_MISSING_VALUES
     OR NOT ARG_REASON
     OR NOT ARG_SOURCES)
    message(FATAL_ERROR "Disabled kernel sources require SOURCES and REASON")
  endif()
  foreach(source IN LISTS ARG_SOURCES)
    _tllm_kernel_source_path("${source}" "${CMAKE_CURRENT_SOURCE_DIR}" absolute)
    set_property(GLOBAL APPEND PROPERTY TLLM_KERNEL_DISABLED_SOURCES
                                        "${absolute}")
  endforeach()
endfunction()

function(tllm_allow_kernel_source_variant)
  cmake_parse_arguments(PARSE_ARGV 0 ARG "" "BASE_TARGET;VARIANT_TARGET;REASON"
                        "SOURCES")
  if(ARG_UNPARSED_ARGUMENTS
     OR ARG_KEYWORDS_MISSING_VALUES
     OR NOT ARG_BASE_TARGET
     OR NOT ARG_VARIANT_TARGET
     OR NOT ARG_REASON
     OR NOT ARG_SOURCES
     OR ARG_BASE_TARGET STREQUAL ARG_VARIANT_TARGET)
    message(
      FATAL_ERROR "Kernel variants require distinct targets, SOURCES and REASON"
    )
  endif()
  foreach(argument BASE_TARGET VARIANT_TARGET)
    if(NOT TARGET "${ARG_${argument}}")
      message(FATAL_ERROR "Unknown kernel variant target: ${ARG_${argument}}")
    endif()
    get_target_property(aliased "${ARG_${argument}}" ALIASED_TARGET)
    if(aliased)
      set(ARG_${argument} "${aliased}")
    endif()
  endforeach()
  if(ARG_BASE_TARGET STREQUAL ARG_VARIANT_TARGET)
    message(
      FATAL_ERROR "A kernel variant must use a distinct implementation target")
  endif()
  foreach(source IN LISTS ARG_SOURCES)
    _tllm_kernel_source_path("${source}" "${CMAKE_CURRENT_SOURCE_DIR}" absolute)
    set_property(
      GLOBAL APPEND
      PROPERTY
        TLLM_KERNEL_VARIANTS
        "${absolute}\t${ARG_BASE_TARGET}\t${ARG_VARIANT_TARGET}\t${ARG_REASON}")
  endforeach()
endfunction()

function(_tllm_kernel_collect_targets directory output directories_output)
  get_property(
    targets
    DIRECTORY "${directory}"
    PROPERTY BUILDSYSTEM_TARGETS)
  get_property(
    children
    DIRECTORY "${directory}"
    PROPERTY SUBDIRECTORIES)
  file(REAL_PATH "${directory}" canonical_directory)
  set(directories "${canonical_directory}")
  foreach(child IN LISTS children)
    _tllm_kernel_collect_targets("${child}" child_targets child_directories)
    list(APPEND targets ${child_targets})
    list(APPEND directories ${child_directories})
  endforeach()
  set(${output}
      "${targets}"
      PARENT_SCOPE)
  set(${directories_output}
      "${directories}"
      PARENT_SCOPE)
endfunction()

# GENERATED_SOURCES declares expected absolute output paths, even before they
# exist. DISABLED_SOURCES may use configuration expressions yielding paths (or
# an empty string); all other checked-in C++/CUDA files require a compilation
# owner.
function(tllm_check_kernel_source_ownership)
  cmake_parse_arguments(
    PARSE_ARGV 0 ARG "" ""
    "TARGETS;DELEGATED_DIRECTORIES;DISABLED_SOURCES;GENERATED_SOURCES")
  if(ARG_UNPARSED_ARGUMENTS
     OR ARG_KEYWORDS_MISSING_VALUES
     OR NOT ARG_TARGETS)
    message(FATAL_ERROR "Kernel ownership audit requires explicit targets")
  endif()
  get_property(registered GLOBAL PROPERTY TLLM_KERNEL_OWNERSHIP_ROOT)
  if(registered)
    message(
      FATAL_ERROR "Kernel ownership audit is already registered: ${registered}")
  endif()
  file(REAL_PATH "${CMAKE_CURRENT_SOURCE_DIR}" root)
  set_property(GLOBAL PROPERTY TLLM_KERNEL_OWNERSHIP_ROOT "${root}")
  foreach(argument TARGETS DELEGATED_DIRECTORIES DISABLED_SOURCES
                   GENERATED_SOURCES)
    set_property(GLOBAL PROPERTY TLLM_KERNEL_OWNERSHIP_${argument}
                                 "${ARG_${argument}}")
  endforeach()
  # Run after sibling targets and test-only instrumentation variants are
  # defined.
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL
                 _tllm_finalize_kernel_source_ownership)
endfunction()

function(_tllm_finalize_kernel_source_ownership)
  get_property(root GLOBAL PROPERTY TLLM_KERNEL_OWNERSHIP_ROOT)
  foreach(argument TARGETS DELEGATED_DIRECTORIES DISABLED_SOURCES
                   GENERATED_SOURCES)
    get_property(ARG_${argument} GLOBAL
                 PROPERTY TLLM_KERNEL_OWNERSHIP_${argument})
  endforeach()
  get_property(disabled GLOBAL PROPERTY TLLM_KERNEL_DISABLED_SOURCES)
  list(APPEND disabled ${ARG_DISABLED_SOURCES})
  get_property(variants GLOBAL PROPERTY TLLM_KERNEL_VARIANTS)
  _tllm_kernel_collect_targets("${CMAKE_SOURCE_DIR}" all_targets
                               all_directories)

  # Delegation identifies the build responsible for selection; it never removes
  # sources from the inventory. The evaluated audit checks every target's
  # owners.
  foreach(delegation IN LISTS ARG_DELEGATED_DIRECTORIES)
    string(REPLACE "=" ";" parts "${delegation}")
    list(LENGTH parts count)
    if(count GREATER 2)
      message(FATAL_ERROR "Invalid kernel delegation: ${delegation}")
    endif()
    list(GET parts 0 directory)
    set(build_directory "${directory}")
    if(count EQUAL 2)
      list(GET parts 1 build_directory)
    endif()
    file(REAL_PATH "${root}/${build_directory}" build_directory)
    if(NOT EXISTS "${build_directory}/CMakeLists.txt")
      message(FATAL_ERROR "Missing delegated kernel build: ${directory}")
    endif()
    if(NOT build_directory IN_LIST all_directories)
      message(
        FATAL_ERROR "Delegated kernel build was not configured: ${directory}")
    endif()
  endforeach()

  # This inventory is validation input, never a compilation source list.
  file(GLOB_RECURSE inventory CONFIGURE_DEPENDS "${root}/*.cpp" "${root}/*.cu")
  set(sources)
  foreach(source IN LISTS inventory)
    cmake_path(IS_PREFIX CMAKE_BINARY_DIR "${source}" NORMALIZE in_build)
    if(in_build AND NOT CMAKE_BINARY_DIR STREQUAL root)
      continue()
    endif()
    file(REAL_PATH "${source}" absolute)
    list(APPEND sources "${absolute}")
  endforeach()
  set(manifest "root\t${root}\n")
  foreach(source IN LISTS ARG_GENERATED_SOURCES)
    if(NOT source MATCHES "\\$<")
      _tllm_kernel_source_path("${source}" "${root}" source)
      list(APPEND sources "${source}")
    endif()
    string(APPEND manifest "generated\t${source}\n")
  endforeach()
  list(REMOVE_DUPLICATES sources)
  foreach(source IN LISTS sources)
    string(APPEND manifest "inventory\t${source}\n")
  endforeach()
  set(dynamic FALSE)
  foreach(source IN LISTS disabled)
    string(APPEND manifest "disabled\t${source}\n")
    if(source MATCHES "\\$<")
      set(dynamic TRUE)
    else()
      _tllm_kernel_source_path("${source}" "${root}" source)
      if(NOT source IN_LIST sources)
        file(RELATIVE_PATH display "${root}" "${source}")
        message(
          FATAL_ERROR
            "Disabled kernel source is not in the inventory: ${display}")
      endif()
      string(SHA256 key "${source}")
      set(disabled_${key} TRUE)
    endif()
  endforeach()
  foreach(variant IN LISTS variants)
    string(APPEND manifest "variant\t${variant}\n")
    string(REPLACE "\t" ";" fields "${variant}")
    list(GET fields 0 source)
    list(GET fields 1 base)
    list(GET fields 2 variant_target)
    string(SHA256 key "${source}")
    list(APPEND allowed_${key} "${base}" "${variant_target}")
  endforeach()

  foreach(target IN LISTS all_targets)
    get_target_property(source_directory "${target}" SOURCE_DIR)
    get_target_property(type "${target}" TYPE)
    if(type STREQUAL "INTERFACE_LIBRARY")
      get_target_property(interface_sources "${target}" INTERFACE_SOURCES)
      if(interface_sources)
        set(dynamic TRUE)
      endif()
      continue()
    endif()
    cmake_path(IS_PREFIX root "${source_directory}" NORMALIZE kernel_target)
    if(kernel_target OR target IN_LIST ARG_TARGETS)
      string(APPEND manifest "target\t${target}\n")
    endif()
    get_target_property(target_sources "${target}" SOURCES)
    foreach(source IN LISTS target_sources)
      if(source MATCHES "^\\$<TARGET_OBJECTS:[^>]+>$")
        continue()
      elseif(source MATCHES "\\$<")
        set(dynamic TRUE)
        continue()
      elseif(NOT source MATCHES "\\.(cpp|cu)$")
        continue()
      endif()
      get_source_file_property(header_only "${source}" TARGET_DIRECTORY
                               "${target}" HEADER_FILE_ONLY)
      if(header_only)
        continue()
      endif()
      get_source_file_property(generated "${source}" TARGET_DIRECTORY
                               "${target}" GENERATED)
      if(generated)
        get_target_property(base_directory "${target}" BINARY_DIR)
      else()
        set(base_directory "${source_directory}")
      endif()
      _tllm_kernel_source_path("${source}" "${base_directory}" absolute)
      if(NOT absolute IN_LIST sources)
        continue()
      endif()
      string(SHA256 key "${absolute}")
      list(APPEND owners_${key} "${target}")
    endforeach()
  endforeach()
  foreach(source IN LISTS sources)
    string(SHA256 key "${source}")
    file(RELATIVE_PATH display "${root}" "${source}")
    if(disabled_${key} AND owners_${key})
      message(
        FATAL_ERROR
          "Disabled kernel source has an owner: ${display}: ${owners_${key}}")
    elseif(
      NOT dynamic
      AND NOT disabled_${key}
      AND NOT owners_${key})
      message(
        FATAL_ERROR
          "Kernel source has no explicit owner: ${display}. Add it to the appropriate component SOURCES list."
      )
    else()
      list(REMOVE_DUPLICATES owners_${key})
      list(LENGTH owners_${key} owner_count)
      set(sorted_owners "${owners_${key}}")
      list(SORT sorted_owners)
      list(REMOVE_DUPLICATES allowed_${key})
      list(SORT allowed_${key})
      if(owner_count GREATER 1 AND NOT "${sorted_owners}" STREQUAL
                                   "${allowed_${key}}")
        list(JOIN owners_${key} ", " owner_names)
        message(
          FATAL_ERROR
            "Kernel source has multiple owners: ${display}: ${owner_names}")
      endif()
    endif()
  endforeach()
  file(
    GENERATE
    OUTPUT "${CMAKE_BINARY_DIR}/tllm_kernel_ownership-$<CONFIG>.tsv"
    CONTENT "${manifest}")
  if(NOT TARGET check-build-graph)
    tllm_add_build_graph_targets()
  endif()
  # The File API reply exists after generation. Gate compilation, including
  # targets outside the kernel directory that select kernel sources indirectly.
  foreach(target IN LISTS all_targets)
    get_target_property(type "${target}" TYPE)
    if(type MATCHES "^(STATIC|OBJECT|SHARED|MODULE)_LIBRARY$|^EXECUTABLE$")
      add_dependencies("${target}" check-build-graph)
    endif()
  endforeach()
endfunction()
