Feature: Platform export
  The final file must match the target platform exactly, and a smart crop
  must never slice a detected face out of the frame.

  Scenario Outline: Each platform preset produces its exact pixel size
    Given a rendered image of 3000 by 2000 pixels
    When it is exported for "<platform>"
    Then the exported file is <width> by <height> pixels

    Examples:
      | platform           | width | height |
      | instagram_feed     | 1080  | 1350   |
      | instagram_portrait | 1080  | 1440   |
      | instagram_square   | 1080  | 1080   |
      | instagram_story    | 1080  | 1920   |
      | tiktok             | 1080  | 1920   |

  Scenario: A source smaller than the preset is exported at its own size
    Given a rendered image of 800 by 800 pixels
    When it is exported for "instagram_square"
    Then the exported file is 800 by 800 pixels

  Scenario: A face near the edge stays inside the square crop
    Given a rendered image of 3000 by 2000 pixels
    And a detected face at relative position 0.1 0.4 sized 0.1 by 0.2
    When it is cropped to a 1 by 1 frame
    Then the face is fully inside the cropped frame

  Scenario: An unknown platform is refused
    Given a rendered image of 3000 by 2000 pixels
    When it is exported for "myspace"
    Then an unknown platform error is raised
