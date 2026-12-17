cmake_minimum_required(VERSION 3.20)

project(drhen VERSION 0.2 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Tipo de build" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

function(drhen_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

# --- Core neuronal: sin dependencias gráficas. ---
add_library(drhen_core STATIC
    src/network.cpp
    src/neuron_types.cpp
    src/topology.cpp
)
target_include_directories(drhen_core PUBLIC include)
drhen_warnings(drhen_core)

# --- Simulación y agente: también funcionan sin ventana gráfica. ---
add_library(drhen_sim STATIC
    src/gridworld.cpp
    src/skill_world.cpp
    src/agent.cpp
    src/experiment.cpp
)
target_link_libraries(drhen_sim PUBLIC drhen_core)
drhen_warnings(drhen_sim)

# --- Neural Architecture Lab: arquitecturas, codificación, tareas y experimentos. ---
add_library(drhen_archlab STATIC
    src/lab/coding.cpp
    src/lab/brain.cpp
    src/lab/mlp_brain.cpp
    src/lab/event_engine.cpp
    src/lab/architectures.cpp
    src/lab/tasks.cpp
    src/lab/experiment_manager.cpp
)
find_package(Threads REQUIRED)
target_link_libraries(drhen_archlab PUBLIC drhen_sim Threads::Threads)
drhen_warnings(drhen_archlab)

add_executable(drhen_arch_lab apps/drhen_arch_lab.cpp)
target_link_libraries(drhen_arch_lab PRIVATE drhen_archlab)
drhen_warnings(drhen_arch_lab)

# Control transformer (TinyGPT, cabecera propia en include/drhen/tf/).
add_executable(drhen_tf_nextchar apps/drhen_tf_nextchar.cpp)
target_link_libraries(drhen_tf_nextchar PRIVATE drhen_archlab)
drhen_warnings(drhen_tf_nextchar)

add_executable(drhen_seq_bench apps/drhen_seq_bench.cpp)
find_package(Threads REQUIRED)
target_link_libraries(drhen_seq_bench PRIVATE drhen_archlab Threads::Threads)
drhen_warnings(drhen_seq_bench)

# Paso 2 de la rama SSM: SSM selectivo frente a TinyGPT y GRU (v9.1).
add_executable(drhen_ssm_bench apps/drhen_ssm_bench.cpp)
target_link_libraries(drhen_ssm_bench PRIVATE drhen_archlab Threads::Threads)
target_include_directories(drhen_ssm_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
drhen_warnings(drhen_ssm_bench)

add_executable(drhen_ssm_bench_v2 apps/drhen_ssm_bench_v2.cpp)
target_link_libraries(drhen_ssm_bench_v2 PRIVATE drhen_archlab Threads::Threads)
target_include_directories(drhen_ssm_bench_v2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
drhen_warnings(drhen_ssm_bench_v2)

# Generación incremental y kernels de entrenamiento SSM (v9.3 experimental).
add_executable(drhen_ssm_gen_bench apps/drhen_ssm_gen_bench.cpp)
target_link_libraries(drhen_ssm_gen_bench PRIVATE drhen_archlab Threads::Threads)
target_include_directories(drhen_ssm_gen_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
drhen_warnings(drhen_ssm_gen_bench)

add_executable(drhen_ssm_train_kernel_bench apps/drhen_ssm_train_kernel_bench.cpp)
target_link_libraries(drhen_ssm_train_kernel_bench PRIVATE drhen_archlab Threads::Threads)
target_include_directories(drhen_ssm_train_kernel_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
drhen_warnings(drhen_ssm_train_kernel_bench)

add_executable(drhen_ssm_parallel_train_bench apps/drhen_ssm_parallel_train_bench.cpp)
target_link_libraries(drhen_ssm_parallel_train_bench PRIVATE drhen_archlab Threads::Threads)
target_include_directories(drhen_ssm_parallel_train_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
drhen_warnings(drhen_ssm_parallel_train_bench)

add_executable(drhen_cl_bench apps/drhen_cl_bench.cpp)
target_link_libraries(drhen_cl_bench PRIVATE Threads::Threads)
target_include_directories(drhen_cl_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
drhen_warnings(drhen_cl_bench)

add_executable(drhen_cl_stress apps/drhen_cl_stress.cpp)
target_link_libraries(drhen_cl_stress PRIVATE Threads::Threads)
target_include_directories(drhen_cl_stress PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
drhen_warnings(drhen_cl_stress)

add_executable(drhen_identity_bench apps/drhen_identity_bench.cpp)
target_include_directories(drhen_identity_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
drhen_warnings(drhen_identity_bench)

add_executable(drhen_regulator_bench apps/drhen_regulator_bench.cpp)
target_link_libraries(drhen_regulator_bench PRIVATE Threads::Threads)
target_include_directories(drhen_regulator_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
drhen_warnings(drhen_regulator_bench)

add_executable(drhen_cost_bench apps/drhen_cost_bench.cpp)
target_link_libraries(drhen_cost_bench PRIVATE drhen_archlab)
drhen_warnings(drhen_cost_bench)

add_executable(drhen_train apps/drhen_train.cpp)
target_link_libraries(drhen_train PRIVATE drhen_sim)
drhen_warnings(drhen_train)

find_package(Threads REQUIRED)
add_executable(drhen_bench apps/drhen_bench.cpp)
target_link_libraries(drhen_bench PRIVATE drhen_sim Threads::Threads)
drhen_warnings(drhen_bench)

add_executable(drhen_lab apps/drhen_lab.cpp)
target_link_libraries(drhen_lab PRIVATE drhen_sim)
drhen_warnings(drhen_lab)

add_executable(drhen_profile apps/drhen_profile.cpp)
target_link_libraries(drhen_profile PRIVATE drhen_sim)
if(WIN32)
    target_link_libraries(drhen_profile PRIVATE psapi)
endif()
drhen_warnings(drhen_profile)

# --- Perfilador episódico: trayectoria persistente en SkillWorld. ---
add_executable(drhen_episode_profile apps/drhen_episode_profile.cpp)
target_link_libraries(drhen_episode_profile PRIVATE drhen_sim)
if(WIN32)
    target_link_libraries(drhen_episode_profile PRIVATE psapi)
    target_compile_definitions(drhen_episode_profile PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
drhen_warnings(drhen_episode_profile)

# --- Visualizador basado en el stack gráfico de PaperyEngine. ---
if(WIN32 AND MSVC)
    option(DRHEN_BUILD_VISUALIZER "Compilar el visualizador SFML + Dear ImGui" ON)
else()
    option(DRHEN_BUILD_VISUALIZER "Compilar el visualizador SFML + Dear ImGui" OFF)
endif()

if(DRHEN_BUILD_VISUALIZER)
    if(NOT WIN32 OR NOT MSVC)
        message(FATAL_ERROR "El paquete gráfico incluido está preparado para Windows x64 con MSVC. El núcleo headless sigue siendo portable.")
    endif()
    if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
        message(FATAL_ERROR "El visualizador requiere una configuración x64; las bibliotecas SFML incluidas son de 64 bits.")
    endif()

    set(DRHEN_SFML_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/ThirdParties/SFML-3.1.0" CACHE PATH
        "Raíz del SDK de SFML 3.1.0 (debe contener include, lib y bin)")
    set(DRHEN_IMGUI_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/ThirdParties/imgui" CACHE PATH
        "Carpeta de fuentes de Dear ImGui (rama docking)")
    set(DRHEN_IMGUI_SFML_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/ThirdParties/imgui-sfml" CACHE PATH
        "Carpeta de ImGui-SFML")

    foreach(required_path
            "${DRHEN_SFML_ROOT}/include/SFML/Graphics.hpp"
            "${DRHEN_SFML_ROOT}/lib/sfml-system.lib"
            "${DRHEN_SFML_ROOT}/lib/sfml-window.lib"
            "${DRHEN_SFML_ROOT}/lib/sfml-graphics.lib"
            "${DRHEN_SFML_ROOT}/bin/sfml-system-3.dll"
            "${DRHEN_IMGUI_ROOT}/imgui.cpp"
            "${DRHEN_IMGUI_SFML_ROOT}/imgui-SFML.cpp")
        if(NOT EXISTS "${required_path}")
            message(FATAL_ERROR "No se encontró dependencia requerida: ${required_path}")
        endif()
    endforeach()

    function(drhen_import_sfml target stem)
        add_library(${target} SHARED IMPORTED GLOBAL)
        set_target_properties(${target} PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${DRHEN_SFML_ROOT}/include"
            IMPORTED_CONFIGURATIONS "DEBUG;RELEASE"
            IMPORTED_IMPLIB_DEBUG "${DRHEN_SFML_ROOT}/lib/${stem}-d.lib"
            IMPORTED_LOCATION_DEBUG "${DRHEN_SFML_ROOT}/bin/${stem}-d-3.dll"
            IMPORTED_IMPLIB_RELEASE "${DRHEN_SFML_ROOT}/lib/${stem}.lib"
            IMPORTED_LOCATION_RELEASE "${DRHEN_SFML_ROOT}/bin/${stem}-3.dll"
            MAP_IMPORTED_CONFIG_RELWITHDEBINFO Release
            MAP_IMPORTED_CONFIG_MINSIZEREL Release
        )
    endfunction()

    drhen_import_sfml(SFML::System sfml-system)
    drhen_import_sfml(SFML::Window sfml-window)
    drhen_import_sfml(SFML::Graphics sfml-graphics)
    set_property(TARGET SFML::Window APPEND PROPERTY INTERFACE_LINK_LIBRARIES SFML::System)
    set_property(TARGET SFML::Graphics APPEND PROPERTY INTERFACE_LINK_LIBRARIES "SFML::Window;SFML::System;opengl32")

    add_library(drhen_imgui STATIC
        "${DRHEN_IMGUI_ROOT}/imgui.cpp"
        "${DRHEN_IMGUI_ROOT}/imgui_draw.cpp"
        "${DRHEN_IMGUI_ROOT}/imgui_tables.cpp"
        "${DRHEN_IMGUI_ROOT}/imgui_widgets.cpp"
        "${DRHEN_IMGUI_ROOT}/imgui_demo.cpp"
        "${DRHEN_IMGUI_SFML_ROOT}/imgui-SFML.cpp"
    )
    target_include_directories(drhen_imgui PUBLIC
        "${DRHEN_IMGUI_ROOT}"
        "${DRHEN_IMGUI_SFML_ROOT}"
        "${DRHEN_SFML_ROOT}/include"
    )
    target_link_libraries(drhen_imgui PUBLIC SFML::Graphics SFML::Window SFML::System)
    target_compile_definitions(drhen_imgui PUBLIC IMGUI_SFML_STATIC)

    add_executable(drhen_visualizer apps/drhen_visualizer.cpp)
    target_link_libraries(drhen_visualizer PRIVATE drhen_sim drhen_imgui SFML::Graphics SFML::Window SFML::System opengl32)
    target_compile_definitions(drhen_visualizer PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    drhen_warnings(drhen_visualizer)

    # Copia las DLL de la configuración correspondiente junto al ejecutable.
    add_custom_command(TARGET drhen_visualizer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:SFML::System>" "$<TARGET_FILE_DIR:drhen_visualizer>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:SFML::Window>" "$<TARGET_FILE_DIR:drhen_visualizer>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:SFML::Graphics>" "$<TARGET_FILE_DIR:drhen_visualizer>"
        VERBATIM
    )
endif()

# --- Pruebas del núcleo y del laboratorio. ---
include(CTest)
if(BUILD_TESTING)
    foreach(name core_tests env_tests learning_tests skill_world_tests inference_tests delay_tests arch_lab_tests tf_tests ssm_tests ssm_step_tests hyena_tests hyena_stack_tests)
        add_executable(${name} tests/${name}.cpp)
        target_link_libraries(${name} PRIVATE drhen_archlab)
        target_compile_definitions(${name} PRIVATE DRHEN_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        drhen_warnings(${name})
        add_test(NAME ${name} COMMAND ${name})
    endforeach()
    set_tests_properties(learning_tests PROPERTIES LABELS "slow" TIMEOUT 300)
    foreach(skill_task navigate avoid collect_return moving_hazard)
        add_test(NAME episode_profile_${skill_task}
            COMMAND ${CMAKE_COMMAND}
                -DPROFILE_EXE=$<TARGET_FILE:drhen_episode_profile>
                -DMODEL_FILE=${CMAKE_CURRENT_SOURCE_DIR}/reports/model_a.bin
                -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/episode_profile_${skill_task}
                -DTASK=${skill_task}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/episode_profile_smoke.cmake)
    endforeach()
endif()

# --- Experimentos de investigacion (Hyena, pila congelada, 3DSC): opcionales, solo cabeceras. ---
option(DRHEN_BUILD_EXPERIMENTS "Compilar experimentos Hyena/3DSC" ON)
if(DRHEN_BUILD_EXPERIMENTS)
    add_subdirectory(experimentos)
endif()
