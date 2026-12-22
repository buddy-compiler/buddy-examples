add_custom_target(fastdepth-fp32
  COMMAND python -B first_forward.py
  WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}"
  VERBATIM
  )