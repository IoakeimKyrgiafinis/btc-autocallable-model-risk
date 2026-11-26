cmake_minimum_required(VERSION 3.20)
project(qlib VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(QLIB_BUILD_TESTS "Build the GoogleTest suite" ON)
option(QLIB_BUILD_PYTHON "Build the pybind11 module (needs pybind11 + Python dev)" ON)
if(APPLE)
  set(_qlib_native_default OFF)
else()
  set(_qlib_native_default ON)
endif()
option(QLIB_NATIVE "Optimise for the host CPU (-march=native)" ${_qlib_native_default})

find_package(Eigen3 REQUIRED NO_MODULE) # 3.4 or 5.x
find_package(OpenMP)

add_library(qlib STATIC
  src/math/normal.cpp
  src/math/sobol.cpp
  src/math/brownian_bridge.cpp
  src/pricing/black_scholes.cpp
  src/pricing/barrier_analytic.cpp
  src/pricing/heston.cpp
  src/vol/ssvi_surface.cpp
  src/vol/ssvi_calibrator.cpp
  src/vol/local_vol.cpp
  src/calib/heston_calibrator.cpp
  src/pde/barrier_pde.cpp
  src/mc/payoffs.cpp
  src/mc/lsv.cpp
  src/mc/mc_engine.cpp
  src/risk/exotic_risk.cpp
)
target_include_directories(qlib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(qlib PUBLIC Eigen3::Eigen)
if(OpenMP_CXX_FOUND)
  target_link_libraries(qlib PUBLIC OpenMP::OpenMP_CXX)
endif()

if(MSVC)
  target_compile_options(qlib PRIVATE /W4 /permissive-)
else()
  target_compile_options(qlib PRIVATE -Wall -Wextra -Wpedantic)
  if(QLIB_NATIVE)
    target_compile_options(qlib PUBLIC -march=native)
  endif()
endif()

# Command-line desk demo (no Python needed).
add_executable(desk_demo examples/desk_demo.cpp)
target_link_libraries(desk_demo PRIVATE qlib)

if(QLIB_BUILD_TESTS)
  find_package(GTest REQUIRED)
  enable_testing()
  add_executable(qlib_tests
    tests/test_black_scholes.cpp
    tests/test_barrier.cpp
    tests/test_sobol_bridge.cpp
    tests/test_ssvi.cpp
    tests/test_heston.cpp
    tests/test_mc.cpp
    tests/test_risk.cpp
  )
  target_link_libraries(qlib_tests PRIVATE qlib GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(qlib_tests DISCOVERY_TIMEOUT 60)
endif()

if(QLIB_BUILD_PYTHON)
  find_package(Python COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG)
  if(pybind11_FOUND AND Python_FOUND)
    pybind11_add_module(_qlib bindings/py_bindings.cpp)
    target_link_libraries(_qlib PRIVATE qlib)
    message(STATUS "Building Python module _qlib for ${Python_EXECUTABLE}")
  else()
    message(WARNING "pybind11 or Python not found: skipping the Python module.")
  endif()
endif()
