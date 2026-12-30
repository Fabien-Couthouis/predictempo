import { Asset } from 'expo-asset';
// eslint-disable-next-line import/no-unresolved
import { InferenceSession, Tensor } from 'onnxruntime-react-native';
import holidaysConfig from '../assets/config/holidays_fr.json';
import modelConfig from '../assets/config/model_config_v2.json';
import thresholdsConfig from '../assets/config/thresholds_2026_2027.json';
import {
    IsoDate,
    getDayOfWeek,
    getDayOfYear,
    getWinterSeason,
    getWinterStartYear,
    isBridgeDay,
    schoolHolidaysCount,
} from './frenchCalendar';
import { TempoColor, retrieveTempoSeasonState } from './redDaysRetriever';
import {
    KnownTempoColor,
    StepDecisionReason,
    formatDeterministicReasonFr,
    simulateRedDayProbabilities,
} from './tempoDecisionEngine';
import { WeatherFeatureRow, retrieveHourlyWeatherFeatures } from './weatherForecastRetriever';

const FORECAST_HORIZON_DAYS = 5;
const PREDICTION_CACHE_TTL_MS = 30 * 60 * 1000;
export const HIGH_RISK_THRESHOLD = 0.55;

export type RiskLevel = 'official' | 'low' | 'moderate' | 'high';
export type DayBadge = 'Officiel' | null;

export class OnnxModelNotFoundError extends Error {
    constructor(message: string) {
        super(message);
        this.name = 'OnnxModelNotFoundError';
    }
}

export class OnnxInferenceError extends Error {
    constructor(message: string) {
        super(message);
        this.name = 'OnnxInferenceError';
    }
}

export interface DayPrediction {
    date: IsoDate;
    probabilityRed: number;
    isRedPredicted: boolean;
    color: TempoColor;
    predictedPeakMw: number;
    adjustedThresholdMw: number | null;
    isOfficial: boolean;
    riskLevel: RiskLevel;
    badge: DayBadge;
    isDeterministicLayer0: boolean;
    decisionReason: StepDecisionReason;
    reasonLabel: string | null;
}

export interface PredictionBundle {
    referenceDate: IsoDate;
    todayColor: TempoColor;
    tomorrowColor: TempoColor;
    seasonRedDaysCount: number;
    monthRedDaysCount: number;
    consecutiveRedDays: number;
    decisionThreshold: number;
    predictions: DayPrediction[];
}

interface PredictionCacheEntry {
    key: string;
    fetchedAtMs: number;
    bundle: PredictionBundle;
}

let cachedSession: InferenceSession | null = null;
let predictionCache: PredictionCacheEntry | null = null;

async function loadModelAssetAndCreateSession(): Promise<InferenceSession> {
    if (cachedSession) {
        return cachedSession;
    }

    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const modelModule = require('../assets/neural_networks/lgbm_peak_residual_load_v2.onnx');
    const assets = await Asset.loadAsync(modelModule);
    const modelUri = assets[0]?.localUri;
    if (!modelUri) {
        throw new OnnxModelNotFoundError('Failed to resolve localUri for V2 ONNX model asset');
    }

    const session = await InferenceSession.create(modelUri, {
        executionProviders: ['cpu'],
    });
    cachedSession = session;
    return session;
}

/**
 * Look up installed French wind capacity (MW) for the Tempo winter season of `iso`,
 * falling back to the latest configured season for future winters.
 */
export function lookupInstalledWindCapacityMw(iso: IsoDate): number {
    const season = getWinterSeason(iso);
    const capMap = modelConfig.installed_wind_capacity_by_season_mw as Record<string, number>;
    if (typeof capMap[season] === 'number' && Number.isFinite(capMap[season])) {
        return capMap[season];
    }
    const sortedSeasons = Object.keys(capMap).sort();
    if (sortedSeasons.length === 0) {
        throw new OnnxInferenceError('model_config_v2.json missing installed_wind_capacity_by_season_mw');
    }
    return capMap[sortedSeasons[sortedSeasons.length - 1]];
}

/**
 * Assemble `[N, 1]` `float32` ONNX input tensors matching `session.inputNames` / `model_config_v2.json`.
 */
export function buildOnnxInputTensors(
    weatherRows: readonly WeatherFeatureRow[],
    inputNames: readonly string[]
): Record<string, Tensor> {
    if (weatherRows.length === 0) {
        throw new OnnxInferenceError('Cannot build ONNX tensors from empty weatherRows');
    }

    const perRowFeatures: Record<string, number>[] = weatherRows.map((row) => ({
        ...row.features,
        day_of_year: getDayOfYear(row.date),
        dayofweek: getDayOfWeek(row.date),
        school_holidays_count: schoolHolidaysCount(row.date, holidaysConfig),
        is_bridge_day: isBridgeDay(row.date) ? 1.0 : 0.0,
        installed_wind_capacity_mw: lookupInstalledWindCapacityMw(row.date),
        years_since_2017: getWinterStartYear(row.date) - modelConfig.trend_base_year,
    }));

    const tensors: Record<string, Tensor> = {};
    const nRows = perRowFeatures.length;

    for (const name of inputNames) {
        const values = new Float32Array(nRows);
        for (let r = 0; r < nRows; r++) {
            const val = perRowFeatures[r][name];
            if (typeof val !== 'number' || !Number.isFinite(val)) {
                throw new OnnxInferenceError(
                    `Missing or non-finite ONNX feature "${name}" for row ${r} (${weatherRows[r].date}): ${val}`
                );
            }
            values[r] = val;
        }
        tensors[name] = new Tensor('float32', values, [nRows, 1]);
    }

    return tensors;
}

function toKnownTempoColor(color: TempoColor): KnownTempoColor {
    switch (color) {
        case TempoColor.RED:
            return 'RED';
        case TempoColor.BLUE:
            return 'BLUE';
        case TempoColor.WHITE:
            return 'WHITE';
        default:
            return 'UNKNOWN';
    }
}

/**
 * Run the 3-layer V2 prediction pipeline:
 * 1. Live Tempo season state (`redDaysRetriever`)
 * 2. Hourly Open-Meteo weather + local V2 ONNX `peak_residual_load_mw` inference
 * 3. RTE 2026 Layer 0 overrides + 1,000-trajectory AR(1) Monte Carlo stock simulation
 */
export async function predictRedDays(now: Date = new Date()): Promise<PredictionBundle> {
    const seasonState = await retrieveTempoSeasonState(now);
    const cacheKey = `${seasonState.referenceDate}|${seasonState.tomorrowColor}|${seasonState.seasonRedDaysCount}|${seasonState.consecutiveRedDays}`;

    if (
        predictionCache &&
        predictionCache.key === cacheKey &&
        now.getTime() - predictionCache.fetchedAtMs >= 0 &&
        now.getTime() - predictionCache.fetchedAtMs < PREDICTION_CACHE_TTL_MS
    ) {
        return predictionCache.bundle;
    }

    const [weatherRows, session] = await Promise.all([
        retrieveHourlyWeatherFeatures(seasonState.referenceDate, FORECAST_HORIZON_DAYS),
        loadModelAssetAndCreateSession(),
    ]);

    if (weatherRows.length !== FORECAST_HORIZON_DAYS) {
        throw new OnnxInferenceError(
            `Expected ${FORECAST_HORIZON_DAYS} weather forecast rows, got ${weatherRows.length}`
        );
    }
    if (session.outputNames.length === 0) {
        throw new OnnxInferenceError('ONNX session has no output names');
    }

    const requiredInputs =
        session.inputNames.length > 0 ? session.inputNames : modelConfig.feature_columns;
    const inputTensors = buildOnnxInputTensors(weatherRows, requiredInputs);
    const fetches = await session.run(inputTensors);

    const outputName = session.outputNames.includes(modelConfig.output_name)
        ? modelConfig.output_name
        : session.outputNames[0];
    const outputTensor = fetches[outputName];
    if (!outputTensor || !outputTensor.data || outputTensor.data.length < FORECAST_HORIZON_DAYS) {
        throw new OnnxInferenceError(
            `Invalid ONNX output tensor "${outputName}" (length=${outputTensor?.data?.length ?? 0})`
        );
    }

    const predictedPeaksMw: number[] = [];
    for (let i = 0; i < FORECAST_HORIZON_DAYS; i++) {
        const mw = Number(outputTensor.data[i]);
        if (!Number.isFinite(mw)) {
            throw new OnnxInferenceError(`Non-finite ONNX peak prediction at index ${i}: ${mw}`);
        }
        predictedPeaksMw.push(mw);
    }

    const sigmaByHorizon = [1, 2, 3, 4, 5].map(
        (h) => (modelConfig.sigma_mw_by_horizon as Record<string, number>)[String(h)]
    );
    const seasonStock = Math.min(
        Math.max(0, seasonState.seasonRedDaysCount),
        thresholdsConfig.annual_quota
    );
    const knownTomorrowColor = toKnownTempoColor(seasonState.tomorrowColor);

    const mc = simulateRedDayProbabilities({
        referenceDate: seasonState.referenceDate,
        predictedPeaksMw,
        seasonStock,
        consecutiveRedDays: seasonState.consecutiveRedDays,
        sigmaByHorizon,
        rho: modelConfig.ar1_rho,
        nTrajectories: modelConfig.mc_trajectories,
        seed: 42,
        knownTomorrowColor,
    });

    const decisionThreshold = modelConfig.decision_threshold;
    const predictions: DayPrediction[] = mc.dates.map((dateStr, idx) => {
        const isOfficial = idx === 0 && seasonState.tomorrowColor !== TempoColor.UNKNOWN;
        const probabilityRed = mc.probabilities[idx];
        const isRedPredicted = isOfficial
            ? seasonState.tomorrowColor === TempoColor.RED
            : probabilityRed >= decisionThreshold;
        const color = isOfficial
            ? seasonState.tomorrowColor
            : isRedPredicted
              ? TempoColor.RED
              : TempoColor.BLUE_OR_WHITE;
        const isDeterministicLayer0 = mc.deterministicLayer0[idx];
        const decisionReason = mc.decisionReasons[idx];
        const badge: DayBadge = isOfficial ? 'Officiel' : null;
        const riskLevel: RiskLevel = isOfficial
            ? 'official'
            : probabilityRed >= HIGH_RISK_THRESHOLD
              ? 'high'
              : probabilityRed >= decisionThreshold
                ? 'moderate'
                : 'low';
        const reasonLabel = isOfficial
            ? 'Couleur officielle RTE'
            : isDeterministicLayer0
              ? formatDeterministicReasonFr(dateStr, decisionReason)
              : null;

        return {
            date: dateStr,
            probabilityRed,
            isRedPredicted,
            color,
            predictedPeakMw: mc.predictedPeaksMw[idx],
            adjustedThresholdMw: mc.adjustedThresholdsMw[idx],
            isOfficial,
            riskLevel,
            badge,
            isDeterministicLayer0,
            decisionReason,
            reasonLabel,
        };
    });

    const bundle: PredictionBundle = {
        referenceDate: seasonState.referenceDate,
        todayColor: seasonState.todayColor,
        tomorrowColor: seasonState.tomorrowColor,
        seasonRedDaysCount: seasonState.seasonRedDaysCount,
        monthRedDaysCount: seasonState.monthRedDaysCount,
        consecutiveRedDays: seasonState.consecutiveRedDays,
        decisionThreshold,
        predictions,
    };

    predictionCache = {
        key: cacheKey,
        fetchedAtMs: now.getTime(),
        bundle,
    };

    return bundle;
}

export function clearPredictionCache(): void {
    predictionCache = null;
    cachedSession = null;
}
