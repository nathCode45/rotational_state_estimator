# The following lines of boilerplate have to be in your project's
# CMakeLists in this exact order for cmake to work correctly
cmake_minimum_required(VERSION 3.16)

# Default the chip target to ESP32-C6 (override with `idf.py set-target <chip>`)
set(IDF_TARGET esp32c6 CACHE STRING "ESP-IDF target chip")

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(rotational_state_estimator)
