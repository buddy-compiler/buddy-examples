add_custom_target(matrix-game-4-city-racing-verify
  COMMAND bash "${CMAKE_CURRENT_LIST_DIR}/run.sh" verify
  COMMENT "Verify the pinned Matrix-Game City Racing resources"
  VERBATIM)
