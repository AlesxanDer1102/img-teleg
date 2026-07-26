Feature: Recipe parameter validation
  Raw model output is never applied to a photo. Every numeric parameter is
  clamped against config/recipe_ranges.yaml first, so a hallucinated or
  malformed value cannot destroy an image.

  Scenario: An out-of-range parameter is clamped to the global bound
    Given a scene classified as "paisaje"
    When the model returns a variant with exposure 4.0
    Then the validated exposure is 0.5

  Scenario: A scene-specific range overrides the global range
    Given a scene classified as "retrato"
    When the model returns a variant with saturation 0.35
    Then the validated saturation is 0.2

  Scenario: A missing parameter falls back to a neutral value inside its range
    Given a scene classified as "retrato"
    When the model returns a variant with exposure 0.1
    Then every parameter of the range table is present
    And the validated skin_smoothing is 0.1

  Scenario: A non-numeric parameter falls back instead of crashing the pipeline
    Given a scene classified as "paisaje"
    When the model returns a variant with exposure "mucho"
    Then the validated exposure is 0.0

  Scenario: Descriptive fields survive validation untouched
    Given a scene classified as "paisaje"
    When the model returns a variant with exposure 0.1
    Then the variant keeps its name and rationale
