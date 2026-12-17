if(NOT DEFINED PROFILE_EXE OR NOT DEFINED MODEL_FILE OR NOT DEFINED OUTPUT_DIR OR NOT DEFINED TASK)
    message(FATAL_ERROR "Faltan PROFILE_EXE, MODEL_FILE, OUTPUT_DIR o TASK")
endif()
file(REMOVE_RECURSE "${OUTPUT_DIR}")
execute_process(
    COMMAND "${PROFILE_EXE}" "${MODEL_FILE}"
        --episodes 2 --task "${TASK}" --max-steps 20
        --out "${OUTPUT_DIR}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE stdout
    ERROR_VARIABLE stderr
)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "drhen_episode_profile falló para ${TASK}:\n${stdout}\n${stderr}")
endif()
foreach(name skill_episodes.csv skill_decisions.csv skill_episode_summary.json summary.md)
    if(NOT EXISTS "${OUTPUT_DIR}/${name}")
        message(FATAL_ERROR "No se generó ${name} para ${TASK}")
    endif()
    file(SIZE "${OUTPUT_DIR}/${name}" size)
    if(size LESS 8)
        message(FATAL_ERROR "El archivo ${name} está vacío o incompleto para ${TASK}")
    endif()
endforeach()
file(READ "${OUTPUT_DIR}/skill_episode_summary.json" json_text)
string(FIND "${json_text}" "drhen.skill_episode_profile.v1" schema_position)
if(schema_position EQUAL -1)
    message(FATAL_ERROR "El JSON de ${TASK} no contiene el schema esperado")
endif()
message(STATUS "Episodic profiler smoke OK: ${TASK}")
