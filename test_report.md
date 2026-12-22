# Boundary and regression test report

Run `pytest -v` to generate the actual test outcomes. The tests check:
- Valid prediction shape and allowed Wine class membership.
- A single numeric regression prediction.
- Duplicate input consistency.
- Empty prediction input rejection.
- Numeric predictions for zero and negative distances.

Do not mark tests as passed until they have been executed in your environment.
