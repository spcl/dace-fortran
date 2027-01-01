# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
# ============================================================================
# CMakeLists.txt  --  hlfir_bridge
# ============================================================================
# Build targets:
#   hlfir_bridge_core     --  static lib  (trace/extract)
#   hlfir_bridge_passes   --  static lib  (MLIR passes)
#   hlfir_bridge          --  Python ext  (nanobind; links both above)
#
# MLIR linking strategy (cf. pixel-druid.com/articles/how-to-link-against-mlir-with-cmake):
#   Debian/Ubuntu MLIR cmake configs are often broken (missing tool binaries
#   cause CMake export-set errors), so find_package(MLIR) is used only on a
#   prefix that has no monolithic libMLIR.  Otherwise find_package(LLVM)  --
#   which always works  --  locates MLIR headers and libraries through LLVM's
#   install prefix.  MLIR is always co-installed alongside LLVM.
# ============================================================================

cmake_minimum_required(VERSION 3.18)

# --- LLVM version ------------------------------------------------------------
# -DLLVM_VERSION pins a major; empty means "probe LLVM_SUPPORTED_VERSIONS and take
# the first one installed".  Keep this list in sync with llvm_toolchain.py's
# SUPPORTED_LLVM_VERSIONS and with llvm_compat.h's LLVM_VERSION_MAJOR arms.
set(LLVM_SUPPORTED_VERSIONS "22;23" CACHE STRING "LLVM major versions the bridge supports, in preference order")
set(LLVM_VERSION "" CACHE STRING "LLVM major version to use (empty: auto-detect)")

# Debian/Ubuntu ship flang-new-<major>/flang-<major>; spack and upstream installs
# ship only unversioned flang-new/flang, which have to self-identify.
function(_flang_reported_major out_var binary)
    execute_process(COMMAND "${binary}" --version OUTPUT_VARIABLE _out ERROR_QUIET)
    string(REGEX MATCH "flang(-new)? version ([0-9]+)" _match "${_out}")
    set(${out_var} "${CMAKE_MATCH_2}" PARENT_SCOPE)
endfunction()

function(_find_flang_for out_bin out_version)
    set(_versions "${LLVM_SUPPORTED_VERSIONS}")
    if(LLVM_VERSION)
        set(_versions "${LLVM_VERSION}")
    endif()
    foreach(_v IN LISTS _versions)
        unset(_probe CACHE)
        find_program(_probe NAMES flang-new-${_v} flang-${_v})
        if(NOT _probe)
            unset(_probe CACHE)
            find_program(_probe NAMES flang-new flang)
            if(_probe)
                _flang_reported_major(_major "${_probe}")
                if(NOT _major STREQUAL _v)
                    set(_probe "_probe-NOTFOUND")
                endif()
            endif()
        endif()
        if(_probe)
            set(${out_bin} "${_probe}" PARENT_SCOPE)
            set(${out_version} "${_v}" PARENT_SCOPE)
            return()
        endif()
    endforeach()
    set(${out_bin} "" PARENT_SCOPE)
    set(${out_version} "" PARENT_SCOPE)
endfunction()

# A caller that already resolved the toolchain pins it with -DFLANG_BIN.  Probing again here is
# what let two detectors disagree: this file overwrites LLVM_VERSION with whatever IT found, so a
# build told to use one major could compile against another's MLIR and fail at dlopen.
if(FLANG_BIN)
    set(_FLANG_BIN "${FLANG_BIN}")
    _flang_reported_major(_FLANG_VERSION "${FLANG_BIN}")
    if(LLVM_VERSION AND _FLANG_VERSION AND NOT _FLANG_VERSION STREQUAL LLVM_VERSION)
        message(FATAL_ERROR "FLANG_BIN (${FLANG_BIN}) is LLVM ${_FLANG_VERSION}, but LLVM_VERSION="
                            "${LLVM_VERSION} was requested.  Pass a matching pair, or neither.")
    endif()
else()
    _find_flang_for(_FLANG_BIN _FLANG_VERSION)
endif()
if(_FLANG_VERSION)
    set(LLVM_VERSION "${_FLANG_VERSION}")
elseif(NOT LLVM_VERSION)
    # No flang on PATH: fall back to the newest supported major so LLVM_DIR /
    # the distro paths below still get a version to substitute.
    list(GET LLVM_SUPPORTED_VERSIONS -1 LLVM_VERSION)
    message(STATUS "No flang found for LLVM ${LLVM_SUPPORTED_VERSIONS}; assuming ${LLVM_VERSION}")
endif()

# --- Discover LLVM prefix from flang -----------------------------------------
set(_LLVM_PREFIX "" CACHE PATH "LLVM installation prefix (auto-detected)")

if(NOT _LLVM_PREFIX AND _FLANG_BIN)
    get_filename_component(_FLANG_REAL "${_FLANG_BIN}" REALPATH)
    get_filename_component(_FLANG_BINDIR "${_FLANG_REAL}" DIRECTORY)
    get_filename_component(_LLVM_PREFIX "${_FLANG_BINDIR}" DIRECTORY)
    message(STATUS "Derived LLVM ${LLVM_VERSION} prefix from ${_FLANG_BIN}: ${_LLVM_PREFIX}")
endif()

# --- Default compilers -------------------------------------------------------
# Prefer the clang shipped in the same prefix as the LLVM we link against, under
# either the versioned (distro) or unversioned (spack/upstream) name.
macro(_default_compiler lang envvar stem)
    if(NOT DEFINED CMAKE_${lang}_COMPILER AND NOT DEFINED ENV{${envvar}})
        unset(_found CACHE)
        if(_LLVM_PREFIX)
            find_program(_found NAMES ${stem}-${LLVM_VERSION} ${stem} PATHS "${_LLVM_PREFIX}/bin" NO_DEFAULT_PATH)
        endif()
        if(NOT _found)
            unset(_found CACHE)
            find_program(_found NAMES ${stem}-${LLVM_VERSION})
        endif()
        if(_found)
            set(CMAKE_${lang}_COMPILER "${_found}" CACHE FILEPATH "")
        endif()
        unset(_found CACHE)
    endif()
endmacro()
_default_compiler(C CC clang)
_default_compiler(CXX CXX clang++)

if(NOT DEFINED CMAKE_Fortran_COMPILER AND NOT DEFINED ENV{FC})
    if(_FLANG_BIN)
        set(CMAKE_Fortran_COMPILER "${_FLANG_BIN}" CACHE FILEPATH "")
    endif()
endif()

project(hlfir_bridge C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# --- LLVM (the only find_package we use) -------------------------------------
if(NOT LLVM_DIR)
    if(_LLVM_PREFIX AND EXISTS "${_LLVM_PREFIX}/lib/cmake/llvm/LLVMConfig.cmake")
        set(LLVM_DIR "${_LLVM_PREFIX}/lib/cmake/llvm" CACHE PATH "")
    else()
        message(FATAL_ERROR "No LLVMConfig.cmake next to flang ${_FLANG_BIN} (prefix '${_LLVM_PREFIX}'); "
                            "put an LLVM ${LLVM_VERSION} flang on PATH or pass -DLLVM_DIR.")
    endif()
endif()

find_package(LLVM REQUIRED CONFIG)
if(NOT LLVM_VERSION_MAJOR IN_LIST LLVM_SUPPORTED_VERSIONS)
    message(FATAL_ERROR "LLVM ${LLVM_PACKAGE_VERSION} in ${LLVM_DIR} is unsupported; "
        "the bridge builds against LLVM ${LLVM_SUPPORTED_VERSIONS}.")
endif()
# Every component has to be the same major.  flang emits the HLFIR that MLIR then parses, so a
# flang of one major against an MLIR of another is not a version skew that shows up at build time
# -- it links, and then misparses or fails to dlopen.
if(_FLANG_VERSION AND NOT _FLANG_VERSION STREQUAL LLVM_VERSION_MAJOR)
    message(FATAL_ERROR "Mixed LLVM majors: flang ${_FLANG_BIN} is ${_FLANG_VERSION}, but "
                        "${LLVM_DIR} is LLVM ${LLVM_PACKAGE_VERSION}.  Point LLVM_DIR and "
                        "FLANG_BIN at one install.")
endif()
set(LLVM_VERSION "${LLVM_VERSION_MAJOR}")
message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION} in ${LLVM_DIR}")

# Same major, different install: legal, but flang and MLIR then differ by point release, which is
# a skew nothing downstream can detect.  Say so rather than let it pass unremarked.
if(DEFINED LLVM_INSTALL_PREFIX AND _LLVM_PREFIX AND NOT _LLVM_PREFIX STREQUAL LLVM_INSTALL_PREFIX)
    message(WARNING "flang comes from ${_LLVM_PREFIX} but LLVM/MLIR from ${LLVM_INSTALL_PREFIX}; "
                    "both are LLVM ${LLVM_VERSION_MAJOR}, but they are different installs.")
endif()
message(STATUS "LLVM include dirs: ${LLVM_INCLUDE_DIRS}")
message(STATUS "LLVM library dir:  ${LLVM_LIBRARY_DIR}")

list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(AddLLVM)

# Debian builds LLVM with RTTI, upstream/spack default to without.  Subclassing an
# MLIR class from an -frtti translation unit against an -fno-rtti LLVM leaves the
# base's typeinfo undefined at import time, so the MLIR-facing libraries follow
# whatever the prefix was built with.  The nanobind module cannot: nanobind's own
# headers use typeid.  Hence installPassTracer lives in the passes library.
if(LLVM_ENABLE_RTTI)
    set(BRIDGE_MLIR_RTTI_FLAGS "")
else()
    set(BRIDGE_MLIR_RTTI_FLAGS -fno-rtti)
endif()

# --- MLIR --------------------------------------------------------------------
# A monolithic libMLIR tells the two prefix shapes apart.  Debian ships one and
# splits the cmake config across packages so that including it is a hard error,
# not a QUIET miss -- its export set names tool binaries the packages omit; MLIR
# is located through the LLVM prefix there.  A source or spack install has no
# dylib but a working MLIRConfig.cmake, and the static component closure has to
# come from that package: its imported targets pre-empt the manual ones below.
# Search the prefix ONLY: a dylib from the system path can belong to a different
# point release than the prefix's static libs, which links and then misbehaves.
#
# find_library alone is not enough.  It matches the unversioned development
# symlink, which a spack or source install frequently omits -- it ships
# libLLVM.so.21.1 and nothing else.  Missing the dylib is not a cosmetic miss:
# the static branch further down then links LLVM into this module while the same
# dylib still arrives through DT_NEEDED on the flang libraries, and a global that
# exists in both copies has its destructor run twice.  Observed as a SIGABRT in
# llvm::TensorSpec::~TensorSpec() out of exit().
macro(find_mono_lib out)
    find_library(${out} NAMES ${ARGN} PATHS "${LLVM_LIBRARY_DIR}" NO_DEFAULT_PATH)
    if(NOT ${out})
        foreach(_base ${ARGN})
            file(GLOB _versioned "${LLVM_LIBRARY_DIR}/lib${_base}.so.*")
            list(SORT _versioned)
            if(_versioned)
                list(GET _versioned 0 ${out})
                break()
            endif()
        endforeach()
    endif()
endmacro()

find_mono_lib(MLIR_MONO_LIB MLIR)
if(NOT MLIR_MONO_LIB)
    find_package(MLIR CONFIG QUIET HINTS "${LLVM_LIBRARY_DIR}/cmake/mlir")
endif()
if(NOT MLIR_FOUND)
    set(MLIR_INCLUDE_DIRS "${LLVM_INCLUDE_DIRS}" CACHE PATH "MLIR include dirs")
endif()
message(STATUS "MLIR cmake package: ${MLIR_FOUND}")

# Helper: find one MLIR (or Flang) library and create an imported target.
# Usage: find_mlir_lib(MLIRIR) -> creates target MLIRIR if libMLIRIR.a exists.
macro(find_mlir_lib name)
    if(NOT TARGET ${name})
        find_library(_${name}_LIB ${name} HINTS ${LLVM_LIBRARY_DIR} NO_DEFAULT_PATH)
        if(_${name}_LIB)
            add_library(${name} STATIC IMPORTED)
            set_target_properties(${name} PROPERTIES IMPORTED_LOCATION "${_${name}_LIB}")
        else()
            message(WARNING "Cannot find lib${name} in ${LLVM_LIBRARY_DIR}")
        endif()
        unset(_${name}_LIB CACHE)
    endif()
endmacro()

# The MLIR libraries we actually use.
set(_MLIR_LIBS
    MLIRIR MLIRParser MLIRSupport
    MLIRPass MLIRTransforms
    MLIRFuncDialect MLIRArithDialect MLIRSCFDialect
    MLIRControlFlowToSCF
    MLIROptLib
)
foreach(_lib ${_MLIR_LIBS})
    find_mlir_lib(${_lib})
endforeach()

# Monolithic shared libs (Debian ships these; handles transitive deps).
# Debian names it libLLVM-<major>.so and drops it on the default link path; spack
# and upstream keep it in the LLVM prefix, sometimes as a plain libLLVM.so -- so
# resolve a full path rather than emitting a bare -lLLVM-<major>.
# Search the prefix ONLY, for the reason given at the MLIR_MONO_LIB probe above.
find_mono_lib(LLVM_MONO_LIB LLVM-${LLVM_VERSION_MAJOR} LLVM)
# What the bridge finally links for MLIR/LLVM.  Two shapes:
#   * dylib prefix (Debian): the two monolithic libs resolve everything;
#   * static-only prefix (source / spack builds): no dylib exists, so the whole
#     archive set stands in for it.  The flang dialect libs are pulled with
#     --whole-archive ahead of these, and they reference far more of MLIR than
#     the components this bridge names itself, so nothing narrower resolves.
if(MLIR_MONO_LIB)
    set(MLIR_LINK_LIBS "${MLIR_MONO_LIB}")
else()
    file(GLOB MLIR_LINK_LIBS "${LLVM_LIBRARY_DIR}/libMLIR*.a")
endif()
if(LLVM_MONO_LIB)
    set(LLVM_LINK_LIBS "${LLVM_MONO_LIB}")
elseif(MLIR_LINK_LIBS)
    file(GLOB LLVM_LINK_LIBS "${LLVM_LIBRARY_DIR}/libLLVM*.a")
else()
    set(LLVM_LINK_LIBS "LLVM-${LLVM_VERSION_MAJOR}")
endif()
# A monolithic libMLIR.so comes in two shapes, and only its DT_NEEDED entry tells them apart:
#   * shape 1, linked against the LLVM dylib (upstream/`LLVM_LINK_LLVM_DYLIB=ON`): libMLIR.so
#     NEEDs libLLVM.so and defines no llvm:: symbol of its own; and
#   * shape 2, built with `LLVM_LINK_LLVM_DYLIB=OFF`: libMLIR.so folds a *private* copy of LLVM
#     into itself and NEEDs nothing, so it already defines every llvm:: symbol.
# In shape 2 libLLVM.so resolves nothing that libMLIR.so has not already defined, yet linking it
# still adds a DT_NEEDED entry -- and since the dynamic linker binds each DSO's own defined globals
# first, LLVM's globals (e.g. the `std::vector<llvm::TensorSpec>` a static-local registers) end up
# constructed once per copy while both copies' exit destructors run over them.  The second free of
# the same block aborts as "double free or corruption" out of `__run_exit_handlers`, *after* the
# last Python statement and its output.  Hence --as-needed below: it keeps libLLVM.so when
# libMLIR.so really does leave llvm:: symbols undefined (shape 1) and drops it when they are
# already satisfied (shape 2), so neither layout double-owns LLVM.
#
# The probe below classifies the prefix into those two shapes and fails only where the build would
# actually be wrong:
#   * shape 1 without a resolvable libLLVM.so: fatal -- the static libLLVM*.a fallback would be
#     linked beside a shared MLIR that needs the dylib's symbols, duplicating every LLVM global;
#   * shape 2 without libLLVM.so: fine -- a self-contained libMLIR.so legitimately ships no separate
#     LLVM dylib, and there is nothing for --as-needed to drop.
# DT_NEEDED is read straight out of the .so with file(STRINGS): readelf is not required, and the
# dynamic section's entries are printable strings in the file image.
set(_mlir_needs_llvm FALSE)
if(MLIR_MONO_LIB AND NOT LLVM_MONO_LIB)
    get_filename_component(_mlir_soname "${MLIR_MONO_LIB}" NAME)
    file(STRINGS "${MLIR_MONO_LIB}" _mlir_needed REGEX "libLLVM[^/]*\\.so")
    if(_mlir_needed)
        set(_mlir_needs_llvm TRUE)
    endif()
    message(STATUS "libMLIR.so (${_mlir_soname}) DT_NEEDED LLVM entry: ${_mlir_needs_llvm}")
endif()
if(MLIR_MONO_LIB AND NOT LLVM_MONO_LIB AND _mlir_needs_llvm)
    message(FATAL_ERROR
            "Found a monolithic MLIR (${MLIR_MONO_LIB}) that NEEDs an LLVM dylib, but no libLLVM.so "
            "is resolvable in ${LLVM_LIBRARY_DIR}.  Linking static libLLVM*.a beside a shared MLIR "
            "that leaves llvm:: symbols to the dylib duplicates LLVM's globals and aborts at exit.  "
            "Point LLVM_DIR at a prefix that ships an LLVM dylib (libLLVM.so, libLLVM.so.<ver>, or "
            "libLLVM-${LLVM_VERSION_MAJOR}.so).")
endif()

list(LENGTH MLIR_LINK_LIBS _n_mlir_link)
list(LENGTH LLVM_LINK_LIBS _n_llvm_link)
message(STATUS "MLIR link: ${_n_mlir_link} lib(s) (${MLIR_MONO_LIB}), "
               "LLVM link: ${_n_llvm_link} lib(s) (${LLVM_MONO_LIB})")

# --- Flang dialect libraries --------------------------------------------------
set(FLANG_DIALECT_LIBS
    HLFIRDialect FIRDialect FIRDialectSupport FIRSupport
    FIRBuilder FIRAnalysis CUFDialect CUFAttrs
    # ---- flang transforms / codegen ---------------------------------
    # Needed so the bridge can run ``fir-polymorphic-op``, which
    # statically devirtualises ``fir.dispatch`` / ``fir.select_type``
    # ops whose target is resolvable at compile time.  Surviving
    # dispatches after the conversion are caught loudly by our own
    # ``hlfir-reject-polymorphism`` pass.  The user-visible benefit:
    # CLASS-typed code that doesn't actually USE polymorphism (every
    # call site has a static target) lowers cleanly.
    #
    # The cascade of libs here is dictated by what
    # PolymorphicOpConversion.cpp actually references.  Each one is
    # noted with the symbol that pulls it in:
    #   FIRTransforms       fir::createPolymorphicOpConversion
    #   FIRCodeGenDialect   fir.cg.XDeclareOp (used by select_type
    #                                          -> cf branch lowering)
    #   FIRCodeGen          fir::LLVMTypeConverter::convertBoxTypeAsStruct
    #   FortranSupport      Fortran::common::getFlangFullVersion (codegen
    #                                                              produced-by metadata)
    #   FIROpenACCSupport   fir::acc::registerTransformationalAttrs
    #   FIROpenMPSupport    fir::omp::registerTransformationalAttrs
    #                       (both are defensive dialect registrations
    #                       FIRCodeGen.a calls unconditionally; the
    #                       bridge doesn't use OpenACC or OpenMP, this
    #                       is purely transitive linker-cleanup.)
    FIRTransforms FIRCodeGenDialect FIRCodeGen FortranSupport
    FIROpenACCSupport FIROpenMPSupport
)

# The ``mif`` (multi-image FIR / coarray) dialect: FIRTransforms.a references
# its op TypeIDs, so the module fails to dlopen without it.
list(APPEND FLANG_DIALECT_LIBS MIFDialect)

foreach(_lib ${FLANG_DIALECT_LIBS})
    find_mlir_lib(${_lib})
endforeach()

# --- Flang include dir --------------------------------------------------------
if(NOT FLANG_INCLUDE_DIR)
    set(FLANG_INCLUDE_DIR "${LLVM_INCLUDE_DIRS}")
endif()

# --- Python + nanobind --------------------------------------------------------
find_package(Python 3.8 REQUIRED COMPONENTS Interpreter Development.Module)

execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import nanobind; print(nanobind.cmake_dir())"
    OUTPUT_VARIABLE NB_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE NB_STATUS)
if(NOT NB_STATUS EQUAL 0)
    message(FATAL_ERROR "nanobind not found.  Install with: pip install nanobind")
endif()
list(APPEND CMAKE_PREFIX_PATH "${NB_CMAKE_DIR}")
find_package(nanobind CONFIG REQUIRED)

# --- Common include paths -----------------------------------------------------
include_directories(
    ${CMAKE_SOURCE_DIR}
    ${LLVM_INCLUDE_DIRS}
    ${MLIR_INCLUDE_DIRS}
    ${FLANG_INCLUDE_DIR}
)
add_compile_definitions(FLANG_LITTLE_ENDIAN=1)
separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_compile_definitions(${LLVM_DEFINITIONS_LIST})

# --- Core: trace + extraction -------------------------------------------------
add_library(hlfir_bridge_core STATIC
    bridge/trace_utils.cpp
    bridge/extract_vars.cpp
    bridge/extract_ast.cpp
    bridge/ast/expressions.cpp
    bridge/ast/assigns.cpp
    bridge/ast/elementals.cpp
    bridge/ast/control_flow.cpp
    bridge/ast/dispatch.cpp
)
target_link_libraries(hlfir_bridge_core PUBLIC
    MLIRIR MLIRParser MLIRSupport MLIRFuncDialect MLIRArithDialect
)
target_compile_options(hlfir_bridge_core PRIVATE ${BRIDGE_MLIR_RTTI_FLAGS})

# --- Passes library -----------------------------------------------------------
add_library(hlfir_bridge_passes STATIC
    passes/Passes.cpp
    passes/PropagateShapes.cpp
    passes/VersionShapeScalars.cpp
    passes/RebaseInlinedDummies.cpp
    passes/InlineAll.cpp
    passes/LowerFirSelectCase.cpp
    passes/LowerFirLogicalOps.cpp
    passes/LowerArithMinMax.cpp
    passes/EraseComponentNullInit.cpp
    passes/FlattenStructs.cpp
    passes/RaggedAos.cpp
    passes/RecordCallerDeallocations.cpp
    passes/FlattenGlobalScalarReads.cpp
    passes/EliminateDoubleBufferToggle.cpp
    passes/DefaultIntent.cpp
    passes/VerifyNoUnresolvedCalls.cpp
    passes/FoldElementAliases.cpp
    passes/DropStubCalls.cpp
    passes/LowerAllocateSource.cpp
    passes/FoldCopyInOut.cpp
    passes/ExpandVectorSubscriptGather.cpp
    passes/ExpandVectorSubscriptScatter.cpp
    passes/RejectPolymorphism.cpp
    passes/RewritePointerAssigns.cpp
    passes/RewriteSequenceAssociation.cpp
    passes/LiftReductionOperands.cpp
    passes/LiftAllocArrayOfRecords.cpp
    passes/LiftAosPointerRecords.cpp
    passes/PruneUnreachable.cpp
    passes/MarshalExternalStructs.cpp
    passes/UnwrapEvalInMem.cpp
    passes/StripErrorHelpers.cpp
    passes/StripRuntimeIo.cpp
    passes/StripCharacterRuntime.cpp
    passes/PreserveMutableGlobals.cpp
    passes/MarkBoundsRemapViews.cpp
    passes/FoldAssumedRankQueries.cpp
    passes/PruneNeverAllocatedMemberDeref.cpp
    passes/FoldConstantScalars.cpp
)
target_link_libraries(hlfir_bridge_passes PUBLIC
    hlfir_bridge_core
    MLIRPass MLIRTransforms
    MLIRControlFlowToSCF
)
target_compile_options(hlfir_bridge_passes PRIVATE ${BRIDGE_MLIR_RTTI_FLAGS})

# --- Python extension ---------------------------------------------------------
nanobind_add_module(hlfir_bridge NB_STATIC bridge/bridge.cpp)
# --as-needed around the monolithic pair: it is what keeps a second LLVM copy out of the process
# when libMLIR.so already carries every llvm:: symbol (see the DT_NEEDED discussion above).  The
# group keeps libMLIR.so/libLLVM.so mutually resolvable for the shape where both are needed.  Its
# scope covers every library inside the group (benign for the static archives there); the intent is
# only to drop a redundant libLLVM dylib per the DT_NEEDED discussion.
# NOTE: ``--as-needed`` / ``--start-group`` are ELF/GNU-ld (and lld) idioms, not portable linker
# flags.  That is not a new restriction here: this file is already ELF-only (``--start-group`` and
# the ``lib<name>.so.*`` searches above), so the contract is explicit rather than implied.
target_link_libraries(hlfir_bridge PRIVATE
    hlfir_bridge_core
    hlfir_bridge_passes
    -Wl,--whole-archive
    ${FLANG_DIALECT_LIBS}
    -Wl,--no-whole-archive
    -Wl,--as-needed
    -Wl,--start-group
    ${MLIR_LINK_LIBS}
    ${LLVM_LINK_LIBS}
    -Wl,--end-group
    -Wl,--no-as-needed
)
set_target_properties(hlfir_bridge PROPERTIES
    INSTALL_RPATH "${LLVM_LIBRARY_DIR}"
    BUILD_WITH_INSTALL_RPATH TRUE)

# --- Install ------------------------------------------------------------------
install(TARGETS hlfir_bridge      LIBRARY DESTINATION .)
