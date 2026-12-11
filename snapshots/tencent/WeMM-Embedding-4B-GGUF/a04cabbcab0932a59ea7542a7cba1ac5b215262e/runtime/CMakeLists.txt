cmake_minimum_required(VERSION 3.16)
project(wemm_embedding_gguf_runtime LANGUAGES C CXX)

include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

set(llama_revision "88aaf325a7026ac1127d0897394b0a3d6413dc2a")
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
if(UNIX)
    set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
endif()

FetchContent_Declare(llama_cpp
    URL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/${llama_revision}"
    DOWNLOAD_NAME "llama.cpp-${llama_revision}.tar.gz"
    URL_HASH SHA256=20c307e54cd299aab1b5dacd4fdd5d8ccd18c2120281836b97fd761b181730ad
)
FetchContent_MakeAvailable(llama_cpp)

add_executable(wemm-gguf-embed worker.cpp)
target_compile_features(wemm-gguf-embed PRIVATE cxx_std_17)
target_link_libraries(wemm-gguf-embed PRIVATE llama ggml)
set_target_properties(wemm-gguf-embed PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

if(UNIX)
    add_executable(wemm-native-embed native_worker.cpp)
    target_compile_features(wemm-native-embed PRIVATE cxx_std_17)
    target_include_directories(wemm-native-embed PRIVATE "${llama_cpp_SOURCE_DIR}/vendor")
    target_link_libraries(wemm-native-embed PRIVATE mtmd llama ggml ggml-base)
    set_target_properties(wemm-native-embed PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

file(WRITE "${CMAKE_BINARY_DIR}/gguf-pythonpath.txt" "${llama_cpp_SOURCE_DIR}/gguf-py\n")
