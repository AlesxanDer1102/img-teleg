Feature: Divergent edit variants
  For each photo the agent proposes several clearly different editorial
  readings, not the same look with slightly different numbers.

  Scenario: A photo yields the requested number of validated variants
    Given a photo context of a "retrato" at "golden_hour"
    When the agent generates a recipe with 3 variants
    Then the recipe contains 3 variants
    And every variant has a unique name
    And every variant parameter is inside its validated range

  Scenario: The model answer is accepted even when wrapped in a markdown fence
    Given a photo context of a "retrato" at "golden_hour"
    And the model wraps its answer in a markdown code fence
    When the agent generates a recipe with 3 variants
    Then the recipe contains 3 variants

  Scenario: An unparseable model answer is reported as a domain error
    Given a photo context of a "retrato" at "golden_hour"
    And the model answers with prose instead of JSON
    When the agent generates a recipe with 3 variants
    Then a recipe error is raised
