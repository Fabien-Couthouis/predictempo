# tempo-season-state Specification
## Purpose

Retrieves, computes, and caches the live Tempo season state (cumulative red days since November 1, current-month red days, active consecutive red-day streak, and official today/tomorrow colors) in the mobile application to initialize deterministic RTE 2026 rules and Monte Carlo stock simulations.

## Requirements

### Requirement: Full Tempo season counter and streak computation
The Tempo retriever service SHALL fetch the current Tempo season's daily history in a single batch query (`GET /api/joursTempo?periode=<YYYY-YYYY>`, backed up by `GET /api/stats`) and derive: (1) `todayColor`, (2) `tomorrowColor` (`UNKNOWN` when not yet published), (3) `seasonRedDaysCount` consumed since November 1, (4) `seasonWhiteDaysCount` consumed since September 1 (`codeJour = 2`), (5) `monthRedDaysCount` consumed in the reference month, and (6) `consecutiveRedDays` ending on the latest contiguous red workday.

#### Scenario: Mid-winter season state with unpublished tomorrow color
- **WHEN** the API returns season days from September 1 up to December 30 with `6` red days and `19` white days consumed and `tomorrow` (`codeJour = 0`) not yet published
- **THEN** the service returns `seasonRedDaysCount = 6`, `seasonWhiteDaysCount = 19`, `monthRedDaysCount` equal to December's red-day count, `tomorrowColor = TempoColor.UNKNOWN`, and the exact trailing consecutive red-day streak

#### Scenario: Official tomorrow red day increments state for J+2..J+5
- **WHEN** RTE has published `tomorrowColor = TempoColor.RED` (after ~11:00 CET)
- **THEN** the season state exposes `tomorrowColor = TempoColor.RED` so downstream `J+2..J+5` simulations start with `seasonRedDaysCount + 1` and an incremented consecutive streak

#### Scenario: Official tomorrow white day increments white stock for J+2..J+5
- **WHEN** RTE has published `tomorrowColor = TempoColor.WHITE` (after ~11:00 CET)
- **THEN** `seasonWhiteDaysCount` reflects counts through `today` while downstream `J+2..J+5` simulations start with `seasonWhiteDaysCount + 1` (decrementing combined remaining stock `s_rem` by `1`) and reset `consecutiveRedDays = 0`

#### Scenario: Fallback /api/stats recovery includes white-day counter
- **WHEN** the primary `/api/joursTempo` request fails and the service falls back to `/api/stats`, `/today`, and `/tomorrow`
- **THEN** `seasonWhiteDaysCount` is derived from `joursBlancsConsommes` (or `43 - joursBlancsRestants`) clamped to `0..43` alongside `seasonRedDaysCount`

### Requirement: Date-aware and publication-aware cache invalidation
The Tempo retriever cache SHALL key entries by local `Europe/Paris` calendar date and invalidate `UNKNOWN` tomorrow-color entries across the daily ~11:00 CET publication window, and SHALL NOT permanently cache failed HTTP responses.

#### Scenario: App resumed after 11:00 CET publication or next calendar day
- **WHEN** `tomorrowColor` was previously cached as `UNKNOWN` before 11:00 CET and a new prediction check runs after 11:00 CET (or on a new calendar day)
- **THEN** the service bypasses the stale cache entry and fetches fresh Tempo data

#### Scenario: Transient network failure recovery
- **WHEN** a Tempo API request fails due to a transient network error
- **THEN** the error result is not persisted in cache so a subsequent retry performs a fresh network request
