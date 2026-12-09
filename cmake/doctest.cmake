# doctest 2.4.12 (MIT), fetched once and verified against its pinned SHA-256
set(COHEAR_DOCTEST_DIR "${PROJECT_SOURCE_DIR}/build/third_party/doctest"
    CACHE PATH "Directory where doctest.h is cached")
set(doctest_header "${COHEAR_DOCTEST_DIR}/doctest.h")
set(doctest_hash 94029a7d32da24a56249658147dbd2b33ff0b9ed665295cbbaf19aafff5b0ced)

if(EXISTS "${doctest_header}")
    file(SHA256 "${doctest_header}" actual_hash)
endif()
if(NOT EXISTS "${doctest_header}" OR NOT actual_hash STREQUAL doctest_hash)
    file(DOWNLOAD "https://raw.githubusercontent.com/doctest/doctest/v2.4.12/doctest/doctest.h"
        "${doctest_header}" EXPECTED_HASH SHA256=${doctest_hash} TLS_VERIFY ON STATUS status)
    list(GET status 0 status_code)
    if(NOT status_code EQUAL 0)
        message(FATAL_ERROR "doctest could not be fetched: ${status}")
    endif()
endif()

add_library(cohear_doctest INTERFACE)
target_include_directories(cohear_doctest SYSTEM INTERFACE "${COHEAR_DOCTEST_DIR}")
target_compile_definitions(cohear_doctest INTERFACE DOCTEST_CONFIG_SUPER_FAST_ASSERTS DOCTEST_CONFIG_USE_STD_HEADERS)
