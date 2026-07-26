Feature: Pairing the DNG and JPEG that arrive as separate documents
  Expert RAW sends two files. The bot must only start editing when it holds
  a matching pair, and must not cross photos when several arrive in a row.

  Scenario: A DNG followed by its JPEG forms a pair
    Given an empty pairing buffer
    When "IMG_0001.dng" arrives
    And "IMG_0001.jpg" arrives
    Then a pair is released for "IMG_0001"

  Scenario: A lone DNG waits for its sibling
    Given an empty pairing buffer
    When "IMG_0001.dng" arrives
    Then no pair is released

  Scenario: Interleaved photos are matched by basename, not by arrival order
    Given an empty pairing buffer
    When "IMG_0001.dng" arrives
    And "IMG_0002.dng" arrives
    And "IMG_0002.jpg" arrives
    Then a pair is released for "IMG_0002"
    And "IMG_0001" is still waiting

  Scenario: An unsupported extension is ignored
    Given an empty pairing buffer
    When "notas.txt" arrives
    Then the file is rejected as unsupported
