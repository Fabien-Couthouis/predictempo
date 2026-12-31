# rte-tempo-2026-thresholds Specification

## Purpose

Defines the versioned JSON schema, validation rules, and calendar eligibility constraints for the RTE 2026–2027 Tempo / *Période de Pointe (PP)* threshold framework shared between Python counterfactual backtesting and the TypeScript mobile decision engine.

## Requirements

### Requirement: Versioned RTE 2026-2027 threshold and guide-curve artifact
The system SHALL store the RTE 2026–2027 decision parameters in a versioned JSON artifact (`data/reference/thresholds_2026_2027.json`) encoding base MW thresholds by winter date/day and remaining (or consumed) stock, the daily guide curve $S_{\text{guide}}(j)$, and the spring adjustment coefficients ($\lambda_1$, $\lambda_2$) producing `seuil_ajuste`.

#### Scenario: Schema validation of thresholds_2026_2027.json
- **WHEN** the threshold validator checks `data/reference/thresholds_2026_2027.json`
- **THEN** it verifies coverage of every winter day from November 1 to March 31 across all valid red-day stock levels `0..22`
- **AND** confirms that all MW thresholds are positive finite numbers and guide-curve values increase monotonically from `0` to `22`

#### Scenario: Adjusted threshold evaluation against guide curve
- **WHEN** evaluating `seuil_ajuste` for date `j` and consumed red-day stock `S(j)`
- **THEN** a stock deficit relative to $S_{\text{guide}}(j)$ ($\Delta S < 0$) lowers the effective MW threshold while a stock surplus ($\Delta S > 0$) raises it according to the parameterized RTE formula

### Requirement: Monthly cumulative red-day tunnels
The reference configuration SHALL encode the mandatory RTE 2026 cumulative red-day bounds measured from November 1 at the end of each winter month: November `0..3`, December `6..6` (exact), January `13..19`, February `20..22`, and March `22..22` (total annual quota of 22 red days).

#### Scenario: Monthly tunnel bounds lookup
- **WHEN** downstream Python or TypeScript engines query cumulative stock bounds for a winter month
- **THEN** the configuration returns `[min_cumul, max_cumul]` matching `Nov=[0,3]`, `Dec=[6,6]`, `Jan=[13,19]`, `Feb=[20,22]`, and `Mar=[22,22]`

### Requirement: RTE 2026 red-day calendar exclusions
The eligibility evaluator SHALL classify a date as ineligible for a Tempo red day if it falls outside November 1–March 31, on a Saturday or Sunday, on an official French metropolitan public holiday (*jour férié*), on December 24, or on December 31, and SHALL enforce the maximum streak of 5 consecutive red days.

#### Scenario: December 24 and December 31 exclusion on weekdays
- **WHEN** December 24 or December 31 falls on a non-holiday weekday (such as Thursday, December 24, 2026 and Thursday, December 31, 2026)
- **THEN** the eligibility evaluator marks both dates as ineligible (`is_eligible_red_day = false`)

#### Scenario: French winter public holidays and weekends
- **WHEN** evaluating November 1, November 11, December 25, January 1, Easter Monday (when in March), or any Saturday/Sunday
- **THEN** the eligibility evaluator marks the date as ineligible (`is_eligible_red_day = false`)

### Requirement: Versioned RTE 2026-2027 White-day linear threshold configuration
`data/reference/thresholds_2026_2027.json` SHALL include a `white_thresholds` object encoding the official RTE 2026–2027 White-day parameters (`annual_quota = 43`, `combined_quota = 65`, `season_start_mm_dd = "09-01"`, `excluded_weekday = 6`, and linear coefficients `A = 92100` MW, `B = 225` MW/day, `C = 375` MW/day) evaluated as `seuil_blanc(j, s_rem) = A - B * j - C * s_rem`, validated against `data/raw/rte/tableauseuils_tempoblanc_2627.xlsx`.

#### Scenario: Exact parity against official RTE White threshold workbook
- **WHEN** the threshold builder/validator checks `white_thresholds` against `tableauseuils_tempoblanc_2627.xlsx`
- **THEN** `A - B * j - C * s_rem` matches every numeric cell across all 365 dates (`2026-09-01`..`2027-08-31`) and stock columns `stock_65..stock_1` with zero discrepancies
- **AND** `annual_quota == 43` and `combined_quota == 65` are validated as positive integers

#### Scenario: White threshold increases as combined stock is consumed
- **WHEN** evaluating `seuil_blanc` on November 15 (`j = 76`) with `2` white and `0` red days consumed (`s_rem = 63`)
- **THEN** the evaluator returns `51375` MW (`92100 - 225 * 76 - 375 * 63`)
- **AND** consuming one additional red or white day (`s_rem = 62`) raises the threshold by `375` MW to `51750` MW

### Requirement: RTE 2026 White-day calendar eligibility and forced end-of-season clearing
The White-day eligibility evaluator SHALL classify a date in September 1 – August 31 as eligible (`is_eligible_white_day = true`) if and only if it is not a Sunday, permitting Saturdays, non-Sunday French public holidays, December 24, December 31, and arbitrary consecutive White streaks, while enforcing the 43-day White annual quota and end-of-season forced clearing (`Vidage`) when remaining White quota equals or exceeds remaining non-Sundays through August 31.

#### Scenario: Saturdays, non-Sunday public holidays, and Dec 24/31 are White-eligible
- **WHEN** evaluating a Saturday, a non-Sunday public holiday (e.g., November 11, December 25, January 1, Easter Monday), December 24, or December 31
- **THEN** `is_eligible_white_day` returns `true`
- **AND** any Sunday returns `is_eligible_white_day = false`

#### Scenario: White quota exhaustion overrides remaining combined stock
- **WHEN** `43` White days have already been consumed in the current Tempo season while Red days remain unspent (`s_rem > 0`)
- **THEN** any non-Red day is deterministically classified as Blue (not White)

#### Scenario: End-of-season forced clearing (Vidage)
- **WHEN** a non-Sunday date near the end of August has remaining non-Sunday days through August 31 (inclusive) less than or equal to the remaining White quota (`43 - white_consumed`)
- **THEN** the White rule forces a White draw regardless of predicted residual load
