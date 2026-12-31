import { Asset } from 'expo-asset';
// eslint-disable-next-line import/no-unresolved
import { InferenceSession, Tensor } from 'onnxruntime-react-native';
import holidaysConfig from '../assets/config/holidays_fr.json';
import modelConfig from '../assets/config/model_config_v2.json';
import whiteModelConfig from '../assets/config/model_config_white.json';
import thresholdsConfig from '../assets/config/thresholds_2026_2027.json';
import {
    IsoDate,
    getDayOfWeek,
    getDayOfYear,
    getWinterSeason,
    getWinterStartYear,
    isBridgeDay,
    isPublicHoliday,
    schoolHolidaysCount,
} from './frenchCalendar';
import { TempoColor, retrieveTempoSeasonState } from './redDaysRetriever';
import {
    KnownTempoColor,
    TempoColorDecisionReason,
    formatTempoColorReasonFr,
    simulateTempoColorProbabilities,
} from './tempoDecisionEngine';
import { WeatherFeatureRow, retrieveHourlyWeatherFeatures } from './weatherForecastRetriever';

const FORECAST_HORIZON_DAYS = 5;
const PREDICTION_CACHE_TTL_MS = 30 * 60 * 1000;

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
    probabilityBlue: number;
    probabilityWhite: number;
    probabilityRed: number;
    isRedPredicted: boolean;
    color: TempoColor;
    predictedPeakMw: number;
    predictedMean6h6hMw: number;
    adjustedThresholdMw: number | null;
    whiteThresholdMw: number | null;
    isOfficial: boolean;
    riskLevel: RiskLevel;
    badge: DayBadge;
    isDeterministicLayer0: boolean;
    decisionReason: TempoColorDecisionReason;
    reasonLabel: string | null;
}

export interface PredictionBundle {
    referenceDate: IsoDate;
    todayColor: TempoColor;
    tomorrowColor: TempoColor;
    seasonRedDaysCount: number;
    seasonWhiteDaysCount: number;
    monthRedDaysCount: number;
    consecutiveRedDays: number;
    decisionThreshold: number;
    redModerateThreshold: number;
    redHighThreshold: number;
    whiteDecisionThreshold: number;
    predictions: DayPrediction[];
}

interface PredictionCacheEntry {
    key: string;
    fetchedAtMs: number;
    bundle: PredictionBundle;
}

let cachedPeakSession: InferenceSession | null = null;
let cachedWhiteSession: InferenceSession | null = null;
let predictionCache: PredictionCacheEntry | null = null;

async function loadOnnxSession(
    modelModule: number,
    label: string
): Promise<InferenceSession> {
    const assets = await Asset.loadAsync(modelModule);
    const modelUri = assets[0]?.localUri;
    if (!modelUri) {
        throw new OnnxModelNotFoundError(`Failed to resolve localUri for ${label} ONNX model asset`);
    }
    return InferenceSession.create(modelUri, {
        executionProviders: ['cpu'],
    });
}

async function loadPeakSession(): Promise<InferenceSession> {
    if (cachedPeakSession) {
        return cachedPeakSession;
    }
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const modelModule = require('../assets/neural_networks/lgbm_peak_residual_load_v2.onnx');
    cachedPeakSession = await loadOnnxSession(modelModule, 'peak');
    return cachedPeakSession;
}

async function loadWhiteSession(): Promise<InferenceSession> {
    if (cachedWhiteSession) {
        return cachedWhiteSession;
    }
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const modelModule = require('../assets/neural_networks/lgbm_mean_residual_load_6h6h_v2.onnx');
    cachedWhiteSession = await loadOnnxSession(modelModule, 'white');
    return cachedWhiteSession;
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

export function lookupInstalledSolarCapacityMw(iso: IsoDate): number {
    const season = getWinterSeason(iso);
    const capMap = whiteModelConfig.installed_solar_capacity_by_season_mw as Record<string, number>;
    if (typeof capMap[season] === 'number' && Number.isFinite(capMap[season])) {
        return capMap[season];
    }
    const sortedSeasons = Object.keys(capMap).sort();
    if (sortedSeasons.length === 0) {
        throw new OnnxInferenceError(
            'model_config_white.json missing installed_solar_capacity_by_season_mw'
        );
    }
    return capMap[sortedSeasons[sortedSeasons.length - 1]];
}

/**
 * Assemble `[N, 1]` `float32` ONNX input tensors matching `session.inputNames` / model configs.
 */
export function buildOnnxInputTensors(
    weatherRows: readonly WeatherFeatureRow[],
    inputNames: readonly string[]
): Record<string, Tensor> {
    if (weatherRows.length === 0) {
        throw new OnnxInferenceError('Cannot build ONNX tensors from empty weatherRows');
    }

    const perRowFeatures: Record<string, number>[] = weatherRows.map((row) => {
        const installedSolarMw = lookupInstalledSolarCapacityMw(row.date);
        const solar6h6h = row.features.nat_solar_6h6h_mean;
        const solarMwProxy =
            typeof solar6h6h === 'number' && Number.isFinite(solar6h6h)
                ? (solar6h6h * installedSolarMw) / 1000.0
                : Number.NaN;

        return {
            ...row.features,
            day_of_year: getDayOfYear(row.date),
            dayofweek: getDayOfWeek(row.date),
            is_public_holiday: isPublicHoliday(row.date) ? 1.0 : 0.0,
            school_holidays_count: schoolHolidaysCount(row.date, holidaysConfig),
            is_bridge_day: isBridgeDay(row.date) ? 1.0 : 0.0,
            installed_wind_capacity_mw: lookupInstalledWindCapacityMw(row.date),
            installed_solar_capacity_mw: installedSolarMw,
            years_since_2017: getWinterStartYear(row.date) - modelConfig.trend_base_year,
            nat_solar_mw_proxy: solarMwProxy,
        };
    });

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

function extractPredictedMw(
    fetches: Record<string, Tensor>,
    session: InferenceSession,
    expectedOutputName: string,
    label: string
): number[] {
    if (session.outputNames.length === 0) {
        throw new OnnxInferenceError(`${label} ONNX session has no output names`);
    }
    const outputName = session.outputNames.includes(expectedOutputName)
        ? expectedOutputName
        : session.outputNames[0];
    const outputTensor = fetches[outputName];
    if (!outputTensor || !outputTensor.data || outputTensor.data.length < FORECAST_HORIZON_DAYS) {
        throw new OnnxInferenceError(
            `Invalid ${label} ONNX output tensor "${outputName}" (length=${outputTensor?.data?.length ?? 0})`
        );
    }

    const values: number[] = [];
    for (let i = 0; i < FORECAST_HORIZON_DAYS; i++) {
        const mw = Number(outputTensor.data[i]);
        if (!Number.isFinite(mw)) {
            throw new OnnxInferenceError(
                `Non-finite ${label} ONNX prediction at index ${i}: ${mw}`
            );
        }
        values.push(mw);
    }
    return values;
}

/**
 * Run the 3-layer Tempo 3-color prediction pipeline:
 * 1. Live Tempo season state (`redDaysRetriever`)
 * 2. Hourly Open-Meteo weather + parallel local ONNX `peak` & `mean_6h6h` inference
 * 3. RTE 2026 Layer 0 overrides + 1,000-trajectory bivariate AR(1) Monte Carlo stock simulation
 */
export async function predictRedDays(now: Date = new Date()): Promise<PredictionBundle> {
    const seasonState = await retrieveTempoSeasonState(now);
    const cacheKey = `${seasonState.referenceDate}|${seasonState.tomorrowColor}|${seasonState.seasonRedDaysCount}|${seasonState.seasonWhiteDaysCount}|${seasonState.consecutiveRedDays}`;

    if (
        predictionCache &&
        predictionCache.key === cacheKey &&
        now.getTime() - predictionCache.fetchedAtMs >= 0 &&
        now.getTime() - predictionCache.fetchedAtMs < PREDICTION_CACHE_TTL_MS
    ) {
        return predictionCache.bundle;
    }

    const [weatherRows, peakSession, whiteSession] = await Promise.all([
        retrieveHourlyWeatherFeatures(seasonState.referenceDate, FORECAST_HORIZON_DAYS),
        loadPeakSession(),
        loadWhiteSession(),
    ]);

    if (weatherRows.length !== FORECAST_HORIZON_DAYS) {
        throw new OnnxInferenceError(
            `Expected ${FORECAST_HORIZON_DAYS} weather forecast rows, got ${weatherRows.length}`
        );
    }

    const peakInputs =
        peakSession.inputNames.length > 0 ? peakSession.inputNames : modelConfig.feature_columns;
    const whiteInputs =
        whiteSession.inputNames.length > 0
            ? whiteSession.inputNames
            : whiteModelConfig.feature_columns;

    const peakTensors = buildOnnxInputTensors(weatherRows, peakInputs);
    const whiteTensors = buildOnnxInputTensors(weatherRows, whiteInputs);

    const [peakFetches, whiteFetches] = await Promise.all([
        peakSession.run(peakTensors),
        whiteSession.run(whiteTensors),
    ]);

    const predictedPeaksMw = extractPredictedMw(
        peakFetches,
        peakSession,
        modelConfig.output_name,
        'peak'
    );
    const predictedMeans6h6hMw = extractPredictedMw(
        whiteFetches,
        whiteSession,
        whiteModelConfig.output_name,
        'white'
    );

    const sigmaPeakByHorizon = [1, 2, 3, 4, 5].map(
        (h) => (modelConfig.sigma_mw_by_horizon as Record<string, number>)[String(h)]
    );
    const sigmaMeanByHorizon = [1, 2, 3, 4, 5].map(
        (h) => (whiteModelConfig.sigma_mw_by_horizon as Record<string, number>)[String(h)]
    );
    const seasonRedStock = Math.min(
        Math.max(0, seasonState.seasonRedDaysCount),
        thresholdsConfig.annual_quota
    );
    const seasonWhiteStock = Math.min(
        Math.max(0, seasonState.seasonWhiteDaysCount),
        thresholdsConfig.white_thresholds.annual_quota
    );
    const knownTomorrowColor = toKnownTempoColor(seasonState.tomorrowColor);

    const mc = simulateTempoColorProbabilities({
        referenceDate: seasonState.referenceDate,
        predictedPeaksMw,
        predictedMeans6h6hMw,
        seasonRedStock,
        seasonWhiteStock,
        consecutiveRedDays: seasonState.consecutiveRedDays,
        sigmaPeakByHorizon,
        sigmaMeanByHorizon,
        rhoPeak: modelConfig.ar1_rho,
        rhoMean: whiteModelConfig.ar1_rho,
        rhoPeakMean: whiteModelConfig.rho_peak_mean,
        nTrajectories: whiteModelConfig.mc_trajectories,
        seed: 42,
        knownTomorrowColor,
    });

    const {
        red_moderate_threshold: redModerateThreshold,
        red_high_threshold: redHighThreshold,
        white_decision_threshold: whiteDecisionThreshold,
    } = whiteModelConfig.ui_thresholds;

    const predictions: DayPrediction[] = mc.dates.map((dateStr, idx) => {
        const isOfficial = idx === 0 && seasonState.tomorrowColor !== TempoColor.UNKNOWN;
        const probabilityBlue = mc.probabilitiesBlue[idx];
        const probabilityWhite = mc.probabilitiesWhite[idx];
        const probabilityRed = mc.probabilitiesRed[idx];
        const isDeterministicLayer0 = mc.deterministicLayer0[idx];
        const decisionReason = mc.decisionReasons[idx];

        const isRedPredicted = isOfficial
            ? seasonState.tomorrowColor === TempoColor.RED
            : probabilityRed >= redModerateThreshold;

        let color: TempoColor;
        if (isOfficial) {
            color = seasonState.tomorrowColor;
        } else if (isDeterministicLayer0) {
            if (probabilityRed >= 0.5) color = TempoColor.RED;
            else if (probabilityWhite >= 0.5) color = TempoColor.WHITE;
            else color = TempoColor.BLUE;
        } else if (probabilityRed >= redModerateThreshold) {
            color = TempoColor.RED;
        } else if (probabilityWhite >= whiteDecisionThreshold) {
            color = TempoColor.WHITE;
        } else {
            color = TempoColor.BLUE;
        }

        const badge: DayBadge = isOfficial ? 'Officiel' : null;
        const riskLevel: RiskLevel = isOfficial
            ? 'official'
            : probabilityRed >= redHighThreshold
              ? 'high'
              : probabilityRed >= redModerateThreshold
                ? 'moderate'
                : 'low';
        const reasonLabel = isOfficial
            ? 'Couleur officielle RTE'
            : isDeterministicLayer0
              ? formatTempoColorReasonFr(decisionReason)
              : null;

        return {
            date: dateStr,
            probabilityBlue,
            probabilityWhite,
            probabilityRed,
            isRedPredicted,
            color,
            predictedPeakMw: mc.predictedPeaksMw[idx],
            predictedMean6h6hMw: mc.predictedMeans6h6hMw[idx],
            adjustedThresholdMw: mc.adjustedRedThresholdsMw[idx],
            whiteThresholdMw: mc.whiteThresholdsMw[idx],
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
        seasonWhiteDaysCount: seasonState.seasonWhiteDaysCount,
        monthRedDaysCount: seasonState.monthRedDaysCount,
        consecutiveRedDays: seasonState.consecutiveRedDays,
        decisionThreshold: redModerateThreshold,
        redModerateThreshold,
        redHighThreshold,
        whiteDecisionThreshold,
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
    cachedPeakSession = null;
    cachedWhiteSession = null;
}
