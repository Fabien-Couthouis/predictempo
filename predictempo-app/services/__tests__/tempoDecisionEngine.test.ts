import fs from 'fs';
import path from 'path';
import {
    KnownTempoColor,
    Mulberry32,
    TempoColorDecisionReason,
    computeSeuilBlanc,
    evaluateSingleDayRte2026,
    formatDeterministicReasonFr,
    formatTempoColorReasonFr,
    nextStandardNormal,
    simulateRedDayProbabilities,
    simulateTempoColorProbabilities,
} from '../tempoDecisionEngine';
import bundledThresholds from '../../assets/config/thresholds_2026_2027.json';

interface GoldenVectorFile {
    version: string;
    tolerance: number;
    prng_sanity_check: {
        seed: number;
        first_5_uniforms: number[];
        first_5_normals: number[];
    };
    cases: {
        id: string;
        description: string;
        input: {
            reference_date: string;
            season_stock: number;
            consecutive_red_days: number;
            known_tomorrow_color: KnownTempoColor;
            predicted_peaks_mw: number[];
            sigma_by_horizon: number[];
            ar1_rho: number;
            n_trajectories: number;
            seed: number;
        };
        expected: {
            dates: string[];
            probabilities: number[];
            adjusted_thresholds_mw: (number | null)[];
        };
    }[];
    bivariate_cases: {
        id: string;
        description: string;
        input: {
            reference_date: string;
            season_red_stock: number;
            season_white_stock: number;
            consecutive_red_days: number;
            known_tomorrow_color: KnownTempoColor;
            predicted_peaks_mw: number[];
            predicted_means_6h6h_mw: number[];
            sigma_peak_by_horizon: number[];
            sigma_mean_by_horizon: number[];
            rho_peak: number;
            rho_mean: number;
            rho_peak_mean: number;
            n_trajectories: number;
            seed: number;
        };
        expected: {
            dates: string[];
            probabilities_blue: number[];
            probabilities_white: number[];
            probabilities_red: number[];
            adjusted_red_thresholds_mw: (number | null)[];
            white_thresholds_mw: (number | null)[];
            deterministic_layer0: boolean[];
            decision_reasons: TempoColorDecisionReason[];
        };
    }[];
}

const GOLDEN_PATH = path.resolve(__dirname, '../../../data/reference/mc_golden_vectors.json');
const golden: GoldenVectorFile = JSON.parse(fs.readFileSync(GOLDEN_PATH, 'utf-8'));

describe('tempoDecisionEngine', () => {
    it('matches Python Mulberry32 and Box-Muller PRNG sanity check within 1e-12', () => {
        const rngU = new Mulberry32(golden.prng_sanity_check.seed);
        for (const expectedU of golden.prng_sanity_check.first_5_uniforms) {
            expect(rngU.nextFloat()).toBeCloseTo(expectedU, 12);
        }

        const rngN = new Mulberry32(golden.prng_sanity_check.seed);
        for (const expectedN of golden.prng_sanity_check.first_5_normals) {
            expect(nextStandardNormal(() => rngN.nextFloat())).toBeCloseTo(expectedN, 12);
        }
    });

    it('matches all 11 Python mc_golden_vectors.json cases within 1e-6', () => {
        expect(golden.cases.length).toBeGreaterThanOrEqual(11);

        for (const c of golden.cases) {
            const res = simulateRedDayProbabilities({
                referenceDate: c.input.reference_date,
                predictedPeaksMw: c.input.predicted_peaks_mw,
                seasonStock: c.input.season_stock,
                consecutiveRedDays: c.input.consecutive_red_days,
                sigmaByHorizon: c.input.sigma_by_horizon,
                rho: c.input.ar1_rho,
                nTrajectories: c.input.n_trajectories,
                seed: c.input.seed,
                knownTomorrowColor: c.input.known_tomorrow_color,
            });

            expect(res.dates).toEqual(c.expected.dates);
            expect(res.adjustedThresholdsMw).toEqual(c.expected.adjusted_thresholds_mw);
            for (let i = 0; i < c.expected.probabilities.length; i++) {
                expect(Math.abs(res.probabilities[i] - c.expected.probabilities[i])).toBeLessThanOrEqual(
                    golden.tolerance
                );
            }
        }
    });

    it('enforces all Layer 0 deterministic overrides', () => {
        // Outside winter window (July)
        const july = evaluateSingleDayRte2026('2027-07-15', 99000, 0, 0);
        expect(july.isRed).toBe(false);
        expect(july.reason).toBe('ineligible_date');

        // Weekend
        const sat = evaluateSingleDayRte2026('2027-01-16', 99000, 10, 0);
        expect(sat.isRed).toBe(false);
        expect(sat.reason).toBe('ineligible_date');

        // Easter Monday 2027-03-29
        const easterMon = evaluateSingleDayRte2026('2027-03-29', 99000, 20, 0);
        expect(easterMon.isRed).toBe(false);
        expect(easterMon.reason).toBe('ineligible_date');

        // Dec 24 & Dec 31 exclusions
        expect(evaluateSingleDayRte2026('2026-12-24', 99000, 2, 0).reason).toBe('ineligible_date');
        expect(evaluateSingleDayRte2026('2026-12-31', 99000, 6, 0).reason).toBe('ineligible_date');

        // Monthly max reached (Nov max = 3, Dec max = 6)
        expect(evaluateSingleDayRte2026('2026-11-25', 99000, 3, 0).reason).toBe('monthly_max_reached');
        expect(evaluateSingleDayRte2026('2026-12-15', 99000, 6, 0).reason).toBe('monthly_max_reached');

        // Annual quota exhausted (22)
        expect(evaluateSingleDayRte2026('2027-02-15', 99000, 22, 0).reason).toBe('annual_quota_exhausted');

        // 5-consecutive-day cap
        const sixthDay = evaluateSingleDayRte2027Check();
        expect(sixthDay.isRed).toBe(false);
        expect(sixthDay.nextStreak).toBe(0);
        expect(sixthDay.reason).toBe('streak_cap_reached');

        // Forced monthly clearing at Dec end (stock=4, min Dec=6, Dec 30 only 1 day left -> forced)
        const forced = evaluateSingleDayRte2026('2026-12-30', 30000, 5, 0);
        expect(forced.isRed).toBe(true);
        expect(forced.nextStock).toBe(6);
        expect(forced.reason).toBe('forced_monthly_clearing');

        // Official WHITE tomorrow resets streak and keeps stock unchanged
        const officialWhite = evaluateSingleDayRte2026('2027-01-18', 95000, 14, 4, undefined, 'WHITE');
        expect(officialWhite.isRed).toBe(false);
        expect(officialWhite.nextStock).toBe(14);
        expect(officialWhite.nextStreak).toBe(0);
        expect(officialWhite.reason).toBe('official_known');
    });

    it('validates simulation inputs', () => {
        expect(() =>
            simulateRedDayProbabilities({
                referenceDate: '2027-01-10',
                predictedPeaksMw: [70000],
                seasonStock: 0,
                consecutiveRedDays: 0,
                sigmaByHorizon: [2500, 2700],
                rho: 0.65,
            })
        ).toThrow();

        expect(() =>
            simulateRedDayProbabilities({
                referenceDate: '2027-01-10',
                predictedPeaksMw: [70000],
                seasonStock: 23,
                consecutiveRedDays: 0,
                sigmaByHorizon: [2500],
                rho: 0.65,
            })
        ).toThrow();
    });

    it('surfaces deterministicLayer0 flags and explicit French reasons without misclassifying mild threshold days', () => {
        // 1) Mild 45 GW eligible workday -> P = 0.0, but threshold-driven (deterministicLayer0 = false)
        const mildRes = simulateRedDayProbabilities({
            referenceDate: '2027-01-10',
            predictedPeaksMw: [45000, 45000, 45000, 45000, 45000],
            seasonStock: 10,
            consecutiveRedDays: 0,
            sigmaByHorizon: [2421.25, 2656.03, 3086.09, 3540.57, 4198.6],
            rho: 0.5937,
            nTrajectories: 1000,
            seed: 42,
        });
        expect(mildRes.probabilities[0]).toBe(0.0);
        expect(mildRes.deterministicLayer0[0]).toBe(false);
        expect(mildRes.decisionReasons[0]).toBe('threshold');
        expect(formatDeterministicReasonFr('2027-01-11', mildRes.decisionReasons[0])).toBeNull();

        // 2) Dec 23 -> Dec 24 (excl), Dec 25 (holiday), Dec 26-27 (weekend), Dec 28 (eligible, stock=4 -> threshold-driven)
        const decRes = simulateRedDayProbabilities({
            referenceDate: '2026-12-23',
            predictedPeaksMw: [95000, 95000, 95000, 95000, 72000],
            seasonStock: 4,
            consecutiveRedDays: 0,
            sigmaByHorizon: [2421.25, 2656.03, 3086.09, 3540.57, 4198.6],
            rho: 0.5937,
            nTrajectories: 200,
            seed: 102,
        });
        expect(decRes.deterministicLayer0).toEqual([true, true, true, true, false]);
        expect(formatDeterministicReasonFr(decRes.dates[0], decRes.decisionReasons[0])).toBe(
            '24 / 31 déc. non éligible'
        );
        expect(formatDeterministicReasonFr(decRes.dates[1], decRes.decisionReasons[1])).toBe(
            'Jour férié non éligible'
        );
        expect(formatDeterministicReasonFr(decRes.dates[2], decRes.decisionReasons[2])).toBe(
            'Week-end non éligible'
        );

        // 3) 5-day streak cap + forced EOM clearing + quota exhausted + official tomorrow
        const streakRes = simulateRedDayProbabilities({
            referenceDate: '2027-01-10',
            predictedPeaksMw: [90000, 75000, 72000, 68000, 65000],
            seasonStock: 10,
            consecutiveRedDays: 5,
            sigmaByHorizon: [2421.25, 2656.03, 3086.09, 3540.57, 4198.6],
            rho: 0.5937,
            nTrajectories: 200,
            seed: 104,
        });
        expect(streakRes.deterministicLayer0[0]).toBe(true);
        expect(formatDeterministicReasonFr(streakRes.dates[0], streakRes.decisionReasons[0])).toBe(
            'Plafond de 5 jours rouges consécutifs'
        );

        const forcedRes = simulateRedDayProbabilities({
            referenceDate: '2026-12-28',
            predictedPeaksMw: [40000, 40000, 95000, 95000, 95000],
            seasonStock: 4,
            consecutiveRedDays: 0,
            sigmaByHorizon: [2421.25, 2656.03, 3086.09, 3540.57, 4198.6],
            rho: 0.5937,
            nTrajectories: 200,
            seed: 105,
        });
        expect(forcedRes.deterministicLayer0[0]).toBe(true);
        expect(formatDeterministicReasonFr(forcedRes.dates[0], forcedRes.decisionReasons[0])).toBe(
            'Apurement forcé de fin de mois'
        );

        expect(formatDeterministicReasonFr('2027-07-15', 'ineligible_date')).toBe(
            'Hors période rouge (nov.–mars)'
        );
        expect(formatDeterministicReasonFr('2027-02-15', 'annual_quota_exhausted')).toBe(
            'Quota annuel 22/22 atteint'
        );
        expect(formatDeterministicReasonFr('2026-11-25', 'monthly_max_reached')).toBe(
            'Quota mensuel atteint'
        );
        expect(formatDeterministicReasonFr('2027-01-18', 'official_known')).toBe(
            'Couleur officielle RTE'
        );
    });

    it('matches all bivariate 3-color mc_golden_vectors.json cases within 1e-6', () => {
        expect(golden.bivariate_cases.length).toBeGreaterThanOrEqual(9);

        for (const c of golden.bivariate_cases) {
            const res = simulateTempoColorProbabilities({
                referenceDate: c.input.reference_date,
                predictedPeaksMw: c.input.predicted_peaks_mw,
                predictedMeans6h6hMw: c.input.predicted_means_6h6h_mw,
                seasonRedStock: c.input.season_red_stock,
                seasonWhiteStock: c.input.season_white_stock,
                consecutiveRedDays: c.input.consecutive_red_days,
                sigmaPeakByHorizon: c.input.sigma_peak_by_horizon,
                sigmaMeanByHorizon: c.input.sigma_mean_by_horizon,
                rhoPeak: c.input.rho_peak,
                rhoMean: c.input.rho_mean,
                rhoPeakMean: c.input.rho_peak_mean,
                nTrajectories: c.input.n_trajectories,
                seed: c.input.seed,
                knownTomorrowColor: c.input.known_tomorrow_color,
            });

            expect(res.dates).toEqual(c.expected.dates);
            expect(res.adjustedRedThresholdsMw).toEqual(c.expected.adjusted_red_thresholds_mw);
            expect(res.whiteThresholdsMw).toEqual(c.expected.white_thresholds_mw);
            expect(res.deterministicLayer0).toEqual(c.expected.deterministic_layer0);
            expect(res.decisionReasons).toEqual(c.expected.decision_reasons);

            for (let i = 0; i < c.expected.dates.length; i++) {
                expect(
                    Math.abs(res.probabilitiesBlue[i] - c.expected.probabilities_blue[i])
                ).toBeLessThanOrEqual(golden.tolerance);
                expect(
                    Math.abs(res.probabilitiesWhite[i] - c.expected.probabilities_white[i])
                ).toBeLessThanOrEqual(golden.tolerance);
                expect(
                    Math.abs(res.probabilitiesRed[i] - c.expected.probabilities_red[i])
                ).toBeLessThanOrEqual(golden.tolerance);
                expect(
                    res.probabilitiesBlue[i] + res.probabilitiesWhite[i] + res.probabilitiesRed[i]
                ).toBeCloseTo(1.0, 12);
            }
        }
    });

    it('evaluates computeSeuilBlanc and formatTempoColorReasonFr accurately', () => {
        expect(computeSeuilBlanc(bundledThresholds as any, '2026-11-15', 63)).toBe(51375);
        expect(computeSeuilBlanc(bundledThresholds as any, '2026-11-15', 62)).toBe(51750);
        expect(computeSeuilBlanc(bundledThresholds as any, '2026-11-15', 0)).toBe(999999);
        expect(() => computeSeuilBlanc(bundledThresholds as any, '2026-11-15', 66)).toThrow();

        expect(formatTempoColorReasonFr('monte_carlo')).toBeNull();
        expect(formatTempoColorReasonFr('official_known')).toBe('Couleur officielle RTE');
        expect(formatTempoColorReasonFr('sunday_blue')).toBe('Dimanche (toujours bleu)');
        expect(formatTempoColorReasonFr('white_quota_exhausted')).toBe('Quota blanc 43/43 atteint');
        expect(formatTempoColorReasonFr('combined_quota_exhausted')).toBe('Quota combiné 65/65 atteint');
        expect(formatTempoColorReasonFr('forced_white_clearing')).toBe('Apurement forcé de fin de saison');
        expect(formatTempoColorReasonFr('forced_monthly_clearing')).toBe('Apurement forcé de fin de mois');
    });
});

function evaluateSingleDayRte2027Check() {
    return evaluateSingleDayRte2026('2027-01-11', 99000, 10, 5);
}
