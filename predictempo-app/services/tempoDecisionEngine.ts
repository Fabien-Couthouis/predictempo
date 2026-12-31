import bundledThresholds from '../assets/config/thresholds_2026_2027.json';
import {
    IsoDate,
    addDaysIso,
    countRemainingEligibleDaysInMonth,
    countRemainingNonSundaysInSeason,
    getDayOfWeek,
    getTempoDayIndex,
    isEligibleRedDay,
    isEligibleWhiteDay,
    isInWinterWindow,
    isPublicHoliday,
    isRte2026ExcludedDate,
    parseIsoDate,
} from './frenchCalendar';

export type KnownTempoColor = 'UNKNOWN' | 'BLUE' | 'WHITE' | 'RED';

export interface WhiteThresholdsConfig {
    source_workbook: string;
    annual_quota: number;
    combined_quota: number;
    season_start_mm_dd: string;
    excluded_weekday: number;
    coeff_a_mw: number;
    coeff_b_mw_per_day: number;
    coeff_c_mw_per_stock: number;
}

export interface RteThresholdsConfig {
    season: string;
    annual_quota: number;
    max_consecutive_red_days: number;
    excluded_mm_dd: string[];
    monthly_cumulative_tunnels: Record<string, number[]>;
    guide_curve: Record<string, number>;
    spring_params: {
        lambda_1: number;
        lambda_2: number;
        min_multiplier: number;
        max_multiplier: number;
    };
    j2_margin_multiplier?: number;
    base_thresholds_mw: Record<string, Record<string, number>>;
    white_thresholds: WhiteThresholdsConfig;
}

export type StepDecisionReason =
    | 'official_known'
    | 'ineligible_date'
    | 'annual_quota_exhausted'
    | 'monthly_max_reached'
    | 'streak_cap_reached'
    | 'forced_monthly_clearing'
    | 'threshold';

export interface StepDecision {
    isRed: boolean;
    nextStock: number;
    nextStreak: number;
    adjustedThresholdMw: number | null;
    reason: StepDecisionReason;
}

export interface MonteCarloResult {
    dates: IsoDate[];
    probabilities: number[];
    predictedPeaksMw: number[];
    adjustedThresholdsMw: (number | null)[];
    decisionReasons: StepDecisionReason[];
    deterministicLayer0: boolean[];
}

export interface SimulationInput {
    referenceDate: IsoDate;
    predictedPeaksMw: readonly number[];
    seasonStock: number;
    consecutiveRedDays: number;
    thresholds?: RteThresholdsConfig;
    sigmaByHorizon: readonly number[];
    rho: number;
    nTrajectories?: number;
    seed?: number | null;
    knownTomorrowColor?: KnownTempoColor | null;
}

export type TempoColorDecisionReason =
    | 'official_known'
    | 'sunday_blue'
    | 'white_quota_exhausted'
    | 'combined_quota_exhausted'
    | 'forced_white_clearing'
    | 'forced_monthly_clearing'
    | 'monte_carlo';

export interface TempoColorSimulationInput {
    referenceDate: IsoDate;
    predictedPeaksMw: readonly number[];
    predictedMeans6h6hMw: readonly number[];
    seasonRedStock: number;
    seasonWhiteStock: number;
    consecutiveRedDays: number;
    thresholds?: RteThresholdsConfig;
    sigmaPeakByHorizon: readonly number[];
    sigmaMeanByHorizon: readonly number[];
    rhoPeak: number;
    rhoMean: number;
    rhoPeakMean: number;
    nTrajectories?: number;
    seed?: number | null;
    knownTomorrowColor?: KnownTempoColor | null;
}

export interface TempoColorMonteCarloResult {
    dates: IsoDate[];
    probabilitiesBlue: number[];
    probabilitiesWhite: number[];
    probabilitiesRed: number[];
    predictedPeaksMw: number[];
    predictedMeans6h6hMw: number[];
    adjustedRedThresholdsMw: (number | null)[];
    whiteThresholdsMw: (number | null)[];
    deterministicLayer0: boolean[];
    decisionReasons: TempoColorDecisionReason[];
}

const DEFAULT_THRESHOLDS: RteThresholdsConfig = bundledThresholds as RteThresholdsConfig;

/**
 * Deterministic 32-bit PRNG matching Python `Mulberry32` bit-for-bit.
 */
export class Mulberry32 {
    private state: number;

    constructor(seed: number) {
        this.state = seed >>> 0;
    }

    nextFloat(): number {
        this.state = (this.state + 0x6d2b79f5) >>> 0;
        let t = this.state;
        t = Math.imul(t ^ (t >>> 15), t | 1) >>> 0;
        const inner = Math.imul(t ^ (t >>> 7), t | 61) >>> 0;
        t = (t ^ ((t + inner) >>> 0)) >>> 0;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296.0;
    }
}

/**
 * Box-Muller standard normal sample matching Python `next_standard_normal`.
 */
export function nextStandardNormal(nextUniform: () => number): number {
    let u1 = nextUniform();
    if (u1 < 1e-12) {
        u1 = 1e-12;
    }
    const u2 = nextUniform();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

export function getMonthlyTunnel(
    thresholds: RteThresholdsConfig,
    month: number
): [number, number] {
    const key = month < 10 ? `0${month}` : String(month);
    const bounds = thresholds.monthly_cumulative_tunnels[key];
    if (!bounds || bounds.length < 2) {
        throw new Error(`Month ${month} is not a winter Tempo month (11, 12, 1, 2, 3)`);
    }
    return [bounds[0], bounds[1]];
}

function toMmDd(isoOrMmDd: string): string {
    if (isoOrMmDd.length === 10 && isoOrMmDd[4] === '-') {
        return isoOrMmDd.slice(5, 10);
    }
    return isoOrMmDd;
}

/**
 * Evaluate RTE 2026-2027 spring-adjusted MW threshold `seuil_ajuste(j, s)`.
 */
export function computeSeuilAjuste(
    thresholds: RteThresholdsConfig,
    isoOrMmDd: string,
    consumedStock: number
): number {
    if (consumedStock < 0 || consumedStock > thresholds.annual_quota) {
        throw new Error(
            `consumedStock must be in 0..${thresholds.annual_quota}, got ${consumedStock}`
        );
    }
    const mmDd = toMmDd(isoOrMmDd);
    const row = thresholds.base_thresholds_mw[mmDd];
    if (!row) {
        throw new Error(`Missing base_thresholds_mw entry for ${mmDd}`);
    }
    const baseMw = row[String(consumedStock)];
    const sGuide = thresholds.guide_curve[mmDd];
    if (baseMw === undefined || sGuide === undefined) {
        throw new Error(`Missing threshold or guide curve for ${mmDd} stock=${consumedStock}`);
    }

    const deltaS = consumedStock - sGuide;
    const sign = deltaS > 0 ? 1.0 : deltaS < 0 ? -1.0 : 0.0;
    const { lambda_1, lambda_2, min_multiplier, max_multiplier } = thresholds.spring_params;
    let mult = 1.0 + lambda_1 * deltaS + lambda_2 * sign * deltaS * deltaS;
    if (mult < min_multiplier) mult = min_multiplier;
    if (mult > max_multiplier) mult = max_multiplier;
    return baseMw * mult;
}

/**
 * Evaluate RTE 2026-2027 White-day linear threshold `A - B * j - C * s_rem`.
 */
export function computeSeuilBlanc(
    thresholds: RteThresholdsConfig | WhiteThresholdsConfig,
    isoOrIndex: IsoDate | number,
    remainingCombinedStock: number
): number {
    const wt = 'white_thresholds' in thresholds ? thresholds.white_thresholds : thresholds;
    if (remainingCombinedStock < 0 || remainingCombinedStock > wt.combined_quota) {
        throw new Error(
            `remainingCombinedStock must be in 0..${wt.combined_quota}, got ${remainingCombinedStock}`
        );
    }
    if (remainingCombinedStock === 0) {
        return 999999.0;
    }
    const j = typeof isoOrIndex === 'number' ? isoOrIndex : getTempoDayIndex(isoOrIndex);
    return wt.coeff_a_mw - wt.coeff_b_mw_per_day * j - wt.coeff_c_mw_per_stock * remainingCombinedStock;
}

/**
 * Evaluate Layer 0 regulatory constraints and RTE 2026-2027 adjusted MW threshold for 1 day.
 */
export function evaluateSingleDayRte2026(
    targetDate: IsoDate,
    loadMw: number,
    seasonStock: number,
    consecutiveRedDays: number,
    thresholds: RteThresholdsConfig = DEFAULT_THRESHOLDS,
    knownColor?: KnownTempoColor | null
): StepDecision {
    if (knownColor && knownColor !== 'UNKNOWN') {
        const isRed = knownColor === 'RED';
        return {
            isRed,
            nextStock: seasonStock + (isRed ? 1 : 0),
            nextStreak: isRed ? consecutiveRedDays + 1 : 0,
            adjustedThresholdMw: null,
            reason: 'official_known',
        };
    }

    if (!isEligibleRedDay(targetDate)) {
        return {
            isRed: false,
            nextStock: seasonStock,
            nextStreak: 0,
            adjustedThresholdMw: null,
            reason: 'ineligible_date',
        };
    }

    const { month } = parseIsoDate(targetDate);
    const [minM, maxM] = getMonthlyTunnel(thresholds, month);
    const remElig = countRemainingEligibleDaysInMonth(targetDate, true);

    if (seasonStock >= thresholds.annual_quota) {
        return {
            isRed: false,
            nextStock: seasonStock,
            nextStreak: 0,
            adjustedThresholdMw: null,
            reason: 'annual_quota_exhausted',
        };
    }
    if (seasonStock >= maxM) {
        return {
            isRed: false,
            nextStock: seasonStock,
            nextStreak: 0,
            adjustedThresholdMw: null,
            reason: 'monthly_max_reached',
        };
    }
    if (consecutiveRedDays >= thresholds.max_consecutive_red_days) {
        return {
            isRed: false,
            nextStock: seasonStock,
            nextStreak: 0,
            adjustedThresholdMw: null,
            reason: 'streak_cap_reached',
        };
    }
    if (seasonStock + remElig <= minM) {
        return {
            isRed: true,
            nextStock: seasonStock + 1,
            nextStreak: consecutiveRedDays + 1,
            adjustedThresholdMw: null,
            reason: 'forced_monthly_clearing',
        };
    }

    const seuil = computeSeuilAjuste(thresholds, targetDate, seasonStock);
    const isRed = loadMw >= seuil;
    return {
        isRed,
        nextStock: seasonStock + (isRed ? 1 : 0),
        nextStreak: isRed ? consecutiveRedDays + 1 : 0,
        adjustedThresholdMw: seuil,
        reason: 'threshold',
    };
}

/**
 * Run N-trajectory AR(1) Monte Carlo stock-aware simulation for J+1..J+H.
 */
export function simulateRedDayProbabilities(input: SimulationInput): MonteCarloResult {
    const thresholds = input.thresholds ?? DEFAULT_THRESHOLDS;
    const nTrajectories = input.nTrajectories ?? 1000;
    const horizonCount = input.predictedPeaksMw.length;

    if (horizonCount === 0 || input.sigmaByHorizon.length !== horizonCount) {
        throw new Error(
            'predictedPeaksMw and sigmaByHorizon must be non-empty and equal length'
        );
    }
    if (input.rho < 0 || input.rho >= 1) {
        throw new Error(`rho must satisfy 0 <= rho < 1, got ${input.rho}`);
    }
    if (nTrajectories < 1) {
        throw new Error(`nTrajectories must be >= 1, got ${nTrajectories}`);
    }
    if (input.seasonStock < 0 || input.seasonStock > thresholds.annual_quota) {
        throw new Error(`seasonStock out of range: ${input.seasonStock}`);
    }

    const targetDates: IsoDate[] = [];
    for (let h = 1; h <= horizonCount; h++) {
        targetDates.push(addDaysIso(input.referenceDate, h));
    }

    const innovScale = Math.sqrt(1.0 - input.rho * input.rho);
    let nextUniform: () => number;
    if (input.seed === null) {
        nextUniform = () => Math.random();
    } else {
        const rng = new Mulberry32(input.seed ?? 42);
        nextUniform = () => rng.nextFloat();
    }

    const redCounts = new Array<number>(horizonCount).fill(0);
    const thresholdCounts = new Array<number>(horizonCount).fill(0);
    const reasonCounts: Map<StepDecisionReason, number>[] = Array.from(
        { length: horizonCount },
        () => new Map<StepDecisionReason, number>()
    );

    for (let traj = 0; traj < nTrajectories; traj++) {
        let simStock = Math.trunc(input.seasonStock);
        let simStreak = Math.trunc(input.consecutiveRedDays);
        let z = 0.0;

        for (let idx = 0; idx < horizonCount; idx++) {
            // Always draw from PRNG for stream invariance across Python & TypeScript
            const eps = nextStandardNormal(nextUniform);
            z = idx === 0 ? eps : input.rho * z + innovScale * eps;
            const simLoad = input.predictedPeaksMw[idx] + input.sigmaByHorizon[idx] * z;
            const known = idx === 0 ? input.knownTomorrowColor : null;

            const decision = evaluateSingleDayRte2026(
                targetDates[idx],
                simLoad,
                simStock,
                simStreak,
                thresholds,
                known
            );
            if (decision.isRed) {
                redCounts[idx] += 1;
            }
            if (decision.reason === 'threshold') {
                thresholdCounts[idx] += 1;
            }
            const countsMap = reasonCounts[idx];
            countsMap.set(decision.reason, (countsMap.get(decision.reason) ?? 0) + 1);
            simStock = decision.nextStock;
            simStreak = decision.nextStreak;
        }
    }

    const probabilities = redCounts.map((count) => count / nTrajectories);
    const deterministicLayer0 = probabilities.map(
        (prob, idx) => thresholdCounts[idx] === 0 && (prob === 0 || prob === 1)
    );
    const decisionReasons: StepDecisionReason[] = deterministicLayer0.map((isDet, idx) => {
        if (!isDet) {
            return 'threshold';
        }
        let bestReason: StepDecisionReason = 'threshold';
        let bestCount = -1;
        for (const [reason, count] of reasonCounts[idx].entries()) {
            if (reason !== 'threshold' && count > bestCount) {
                bestReason = reason;
                bestCount = count;
            }
        }
        return bestReason;
    });
    const adjustedThresholdsMw: (number | null)[] = targetDates.map((d) => {
        if (isEligibleRedDay(d) && input.seasonStock < thresholds.annual_quota) {
            return Math.round(computeSeuilAjuste(thresholds, d, input.seasonStock) * 100) / 100;
        }
        return null;
    });

    return {
        dates: targetDates,
        probabilities,
        predictedPeaksMw: [...input.predictedPeaksMw],
        adjustedThresholdsMw,
        decisionReasons,
        deterministicLayer0,
    };
}

/**
 * Format a deterministic Layer 0 or official RTE reason into a clear French UI label.
 * Returns `null` for model/threshold-driven days.
 */
export function formatDeterministicReasonFr(
    date: IsoDate,
    reason: StepDecisionReason
): string | null {
    switch (reason) {
        case 'threshold':
            return null;
        case 'official_known':
            return 'Couleur officielle RTE';
        case 'ineligible_date':
            if (!isInWinterWindow(date)) {
                return 'Hors période rouge (nov.–mars)';
            }
            if (getDayOfWeek(date) >= 5) {
                return 'Week-end non éligible';
            }
            if (isPublicHoliday(date)) {
                return 'Jour férié non éligible';
            }
            if (isRte2026ExcludedDate(date)) {
                return '24 / 31 déc. non éligible';
            }
            return 'Jour non éligible';
        case 'annual_quota_exhausted':
            return 'Quota annuel 22/22 atteint';
        case 'monthly_max_reached':
            return 'Quota mensuel atteint';
        case 'streak_cap_reached':
            return 'Plafond de 5 jours rouges consécutifs';
        case 'forced_monthly_clearing':
            return 'Apurement forcé de fin de mois';
    }
}

function clampCorrelation(rho: number): number {
    return Math.max(-0.999, Math.min(0.999, rho));
}

/**
 * Run N-trajectory correlated bivariate AR(1) 3-color Monte Carlo simulation for J+1..J+H.
 */
export function simulateTempoColorProbabilities(
    input: TempoColorSimulationInput
): TempoColorMonteCarloResult {
    const thresholds = input.thresholds ?? DEFAULT_THRESHOLDS;
    const wt = thresholds.white_thresholds;
    const nTrajectories = input.nTrajectories ?? 1000;
    const horizonCount = input.predictedPeaksMw.length;

    if (
        horizonCount === 0 ||
        input.predictedMeans6h6hMw.length !== horizonCount ||
        input.sigmaPeakByHorizon.length !== horizonCount ||
        input.sigmaMeanByHorizon.length !== horizonCount
    ) {
        throw new Error('All forecast and sigma sequences must be non-empty and equal length');
    }
    if (input.rhoPeak < 0 || input.rhoPeak >= 1 || input.rhoMean < 0 || input.rhoMean >= 1) {
        throw new Error(
            `AR(1) rhos must satisfy 0 <= rho < 1, got peak=${input.rhoPeak}, mean=${input.rhoMean}`
        );
    }
    if (input.rhoPeakMean <= -1 || input.rhoPeakMean >= 1) {
        throw new Error(`rhoPeakMean must satisfy -1 < rho < 1, got ${input.rhoPeakMean}`);
    }
    if (nTrajectories < 1) {
        throw new Error(`nTrajectories must be >= 1, got ${nTrajectories}`);
    }
    if (input.seasonRedStock < 0 || input.seasonRedStock > thresholds.annual_quota) {
        throw new Error(`seasonRedStock out of range: ${input.seasonRedStock}`);
    }
    if (input.seasonWhiteStock < 0 || input.seasonWhiteStock > wt.annual_quota) {
        throw new Error(`seasonWhiteStock out of range: ${input.seasonWhiteStock}`);
    }

    const targetDates: IsoDate[] = [];
    for (let h = 1; h <= horizonCount; h++) {
        targetDates.push(addDaysIso(input.referenceDate, h));
    }

    const rhoPm = clampCorrelation(input.rhoPeakMean);
    const cholM1 = Math.sqrt(1.0 - rhoPm * rhoPm);
    const innovScaleP = Math.sqrt(1.0 - input.rhoPeak * input.rhoPeak);
    const innovScaleM = Math.sqrt(1.0 - input.rhoMean * input.rhoMean);
    const rhoTilde = clampCorrelation(
        (rhoPm * (1.0 - input.rhoPeak * input.rhoMean)) / (innovScaleP * innovScaleM)
    );
    const cholMInnov = Math.sqrt(1.0 - rhoTilde * rhoTilde);

    let nextUniform: () => number;
    if (input.seed === null) {
        nextUniform = () => Math.random();
    } else {
        const rng = new Mulberry32(input.seed ?? 42);
        nextUniform = () => rng.nextFloat();
    }

    const blueCounts = new Array<number>(horizonCount).fill(0);
    const whiteCounts = new Array<number>(horizonCount).fill(0);
    const redCounts = new Array<number>(horizonCount).fill(0);

    const redQuota = thresholds.annual_quota;
    const whiteQuota = wt.annual_quota;
    const combinedQuota = wt.combined_quota;
    const maxStreak = thresholds.max_consecutive_red_days;

    const isRedElig = targetDates.map((d) => isEligibleRedDay(d));
    const isWhiteElig = targetDates.map((d) => isEligibleWhiteDay(d));
    const minMList = new Array<number>(horizonCount).fill(0);
    const maxMList = new Array<number>(horizonCount).fill(0);
    const remRedEligList = new Array<number>(horizonCount).fill(0);
    const remNonSundaysList = new Array<number>(horizonCount).fill(0);
    const seuilRedTable: number[][] = Array.from({ length: horizonCount }, () => []);
    const seuilWhiteTable: number[][] = Array.from({ length: horizonCount }, () => []);

    for (let idx = 0; idx < horizonCount; idx++) {
        const d = targetDates[idx];
        if (isRedElig[idx]) {
            const { month } = parseIsoDate(d);
            const [minM, maxM] = getMonthlyTunnel(thresholds, month);
            minMList[idx] = minM;
            maxMList[idx] = maxM;
            remRedEligList[idx] = countRemainingEligibleDaysInMonth(d, true);
            for (let s = 0; s <= redQuota; s++) {
                seuilRedTable[idx].push(computeSeuilAjuste(thresholds, d, s));
            }
        }
        if (isWhiteElig[idx]) {
            remNonSundaysList[idx] = countRemainingNonSundaysInSeason(d, true);
            const jIdx = getTempoDayIndex(d);
            for (let sRem = 0; sRem <= combinedQuota; sRem++) {
                seuilWhiteTable[idx].push(computeSeuilBlanc(wt, jIdx, sRem));
            }
        }
    }

    const knownT1 =
        input.knownTomorrowColor && input.knownTomorrowColor !== 'UNKNOWN'
            ? input.knownTomorrowColor
            : null;

    for (let traj = 0; traj < nTrajectories; traj++) {
        let simRedStock = Math.trunc(input.seasonRedStock);
        let simWhiteStock = Math.trunc(input.seasonWhiteStock);
        let simStreak = Math.trunc(input.consecutiveRedDays);
        let zP = 0.0;
        let zM = 0.0;

        for (let idx = 0; idx < horizonCount; idx++) {
            // Always draw both normals per step for cross-language PRNG stream invariance
            const epsP = nextStandardNormal(nextUniform);
            const epsM = nextStandardNormal(nextUniform);
            if (idx === 0) {
                zP = epsP;
                zM = rhoPm * epsP + cholM1 * epsM;
            } else {
                const uP = epsP;
                const uM = rhoTilde * epsP + cholMInnov * epsM;
                zP = input.rhoPeak * zP + innovScaleP * uP;
                zM = input.rhoMean * zM + innovScaleM * uM;
            }

            const simPeak = input.predictedPeaksMw[idx] + input.sigmaPeakByHorizon[idx] * zP;
            const simMean = input.predictedMeans6h6hMw[idx] + input.sigmaMeanByHorizon[idx] * zM;

            let color: 'BLUE' | 'WHITE' | 'RED';
            if (idx === 0 && knownT1 !== null) {
                color = knownT1;
            } else {
                let isRed = false;
                if (isRedElig[idx]) {
                    if (
                        simRedStock < redQuota &&
                        simRedStock < maxMList[idx] &&
                        simStreak < maxStreak
                    ) {
                        if (simRedStock + remRedEligList[idx] <= minMList[idx]) {
                            isRed = true;
                        } else if (simPeak >= seuilRedTable[idx][simRedStock]) {
                            isRed = true;
                        }
                    }
                }

                if (isRed) {
                    color = 'RED';
                } else if (!isWhiteElig[idx] || simWhiteStock >= whiteQuota) {
                    color = 'BLUE';
                } else if (remNonSundaysList[idx] <= whiteQuota - simWhiteStock) {
                    color = 'WHITE';
                } else {
                    const sRem = combinedQuota - (simRedStock + simWhiteStock);
                    if (sRem <= 0) {
                        color = 'BLUE';
                    } else if (simMean >= seuilWhiteTable[idx][sRem]) {
                        color = 'WHITE';
                    } else {
                        color = 'BLUE';
                    }
                }
            }

            if (color === 'RED') {
                redCounts[idx] += 1;
                simRedStock += 1;
                simStreak += 1;
            } else if (color === 'WHITE') {
                whiteCounts[idx] += 1;
                simWhiteStock += 1;
                simStreak = 0;
            } else {
                blueCounts[idx] += 1;
                simStreak = 0;
            }
        }
    }

    const invN = 1.0 / nTrajectories;
    const probabilitiesBlue = blueCounts.map((c) => c * invN);
    const probabilitiesWhite = whiteCounts.map((c) => c * invN);
    const probabilitiesRed = redCounts.map((c) => c * invN);

    const adjustedRedThresholdsMw: (number | null)[] = [];
    const whiteThresholdsMw: (number | null)[] = [];
    const deterministicLayer0: boolean[] = [];
    const decisionReasons: TempoColorDecisionReason[] = [];

    const refSRem = Math.max(
        0,
        Math.min(combinedQuota, combinedQuota - (input.seasonRedStock + input.seasonWhiteStock))
    );
    for (let idx = 0; idx < horizonCount; idx++) {
        const redTh =
            isRedElig[idx] && input.seasonRedStock < redQuota
                ? Math.round(seuilRedTable[idx][input.seasonRedStock] * 100) / 100
                : null;
        const whiteTh =
            isWhiteElig[idx] && input.seasonWhiteStock < whiteQuota && refSRem > 0
                ? Math.round(seuilWhiteTable[idx][refSRem] * 100) / 100
                : null;
        adjustedRedThresholdsMw.push(redTh);
        whiteThresholdsMw.push(whiteTh);

        const pb = probabilitiesBlue[idx];
        const pw = probabilitiesWhite[idx];
        const pr = probabilitiesRed[idx];
        let reason: TempoColorDecisionReason;
        let isDet: boolean;

        if (idx === 0 && knownT1 !== null) {
            reason = 'official_known';
            isDet = true;
        } else if (!isWhiteElig[idx]) {
            reason = 'sunday_blue';
            isDet = true;
        } else if (
            input.seasonWhiteStock >= whiteQuota &&
            (!isRedElig[idx] || input.seasonRedStock >= redQuota)
        ) {
            reason = 'white_quota_exhausted';
            isDet = true;
        } else if (pb === 1.0 && pr === 0.0 && pw === 0.0 && refSRem <= 0) {
            reason = 'combined_quota_exhausted';
            isDet = true;
        } else if (pw === 1.0 && remNonSundaysList[idx] <= whiteQuota - input.seasonWhiteStock) {
            reason = 'forced_white_clearing';
            isDet = true;
        } else if (
            pr === 1.0 &&
            isRedElig[idx] &&
            input.seasonRedStock + remRedEligList[idx] <= minMList[idx]
        ) {
            reason = 'forced_monthly_clearing';
            isDet = true;
        } else {
            reason = 'monte_carlo';
            isDet = false;
        }

        deterministicLayer0.push(isDet);
        decisionReasons.push(reason);
    }

    return {
        dates: targetDates,
        probabilitiesBlue,
        probabilitiesWhite,
        probabilitiesRed,
        predictedPeaksMw: [...input.predictedPeaksMw],
        predictedMeans6h6hMw: [...input.predictedMeans6h6hMw],
        adjustedRedThresholdsMw,
        whiteThresholdsMw,
        deterministicLayer0,
        decisionReasons,
    };
}

/**
 * Format a 3-color deterministic Layer 0 or official RTE reason into a clear French UI label.
 * Returns `null` for Monte Carlo threshold-driven days.
 */
export function formatTempoColorReasonFr(reason: TempoColorDecisionReason): string | null {
    switch (reason) {
        case 'monte_carlo':
            return null;
        case 'official_known':
            return 'Couleur officielle RTE';
        case 'sunday_blue':
            return 'Dimanche (toujours bleu)';
        case 'white_quota_exhausted':
            return 'Quota blanc 43/43 atteint';
        case 'combined_quota_exhausted':
            return 'Quota combiné 65/65 atteint';
        case 'forced_white_clearing':
            return 'Apurement forcé de fin de saison';
        case 'forced_monthly_clearing':
            return 'Apurement forcé de fin de mois';
    }
}
