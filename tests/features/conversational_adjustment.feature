Feature: Conversational adjustment of a chosen variant
  Once variants are on screen the user refines one in plain language. That
  refinement must be cheap: no second vision call, no second RAW decode.

  Scenario: Adjusting a variant reuses the decoded RAW and the existing analysis
    Given an editing session with rendered variants
    When the user asks to make "natural" warmer
    Then a new render of "natural" is produced
    And the scene was analysed exactly once
    And the RAW file was decoded exactly once

  Scenario: The adjusted parameters are validated like any other recipe
    Given an editing session with rendered variants
    And the model answers the adjustment with an out-of-range exposure
    When the user asks to make "natural" warmer
    Then the stored exposure of "natural" is 0.5

  Scenario: Adjusting before rendering is refused instead of crashing
    Given an editing session that has not rendered yet
    When the user asks to make "natural" warmer
    Then the session reports that nothing has been rendered
