import { Asset } from 'expo-asset';
// eslint-disable-next-line import/no-unresolved
import { InferenceSession } from 'onnxruntime-react-native';
import modelConfig from '../../assets/config/model_config_v2.json';
import whiteModelConfig from '../../assets/config/model_config_white.json';
import { addDaysIso } from '../frenchCalendar';
import { clearPredictionCache, predictRedDays } from '../onnxPrediction';
import { TempoColor, retrieveTempoSeasonState } from '../redDaysRetriever';
import { WeatherFeatureRow, retrieveHourlyWeatherFeatures } from '../weatherForecastRetriever';

jest.mock(
    '../../assets/neural_networks/lgbm_peak_residual_load_v2.onnx',
    () => 12345,
    { virtual: true }
);

jest.mock(
    '../../assets/neural_networks/lgbm_mean_residual_load_6h6h_v2.onnx',
    () => 67890,
    { virtual: true }
);

jest.mock('expo-asset', () => ({
    Asset: {
        loadAsync: jest.fn(),
    },
}));

jest.mock(
    'onnxruntime-react-native',
    () => {
        class MockTensor {
            type: string;
            data: Float32Array;
            dims: number[];
            constructor(type: string, data: Float32Array, dims: number[]) {
                this.type = type;
                this.data = data;
                this.dims = dims;
            }
        }
        return {
            Tensor: MockTensor,
            InferenceSession: {
                create: jest.fn(),
            },
        };
    },
    { virtual: true }
);

jest.mock('../redDaysRetriever', () => {
    const actual = jest.requireActual('../redDaysRetriever');
    return {
        ...actual,
        retrieveTempoSeasonState: jest.fn(),
    };
});

jest.mock('../weatherForecastRetriever', () => {
    const actual = jest.requireActual('../weatherForecastRetriever');
    return {
        ...actual,
        retrieveHourlyWeatherFeatures: jest.fn(),
    };
});

const mockedLoadAsync = Asset.loadAsync as jest.MockedFunction<typeof Asset.loadAsync>;
const mockedSessionCreate = InferenceSession.create as jest.MockedFunction<
    typeof InferenceSession.create
>;
const mockedRetrieveSeasonState = retrieveTempoSeasonState as jest.MockedFunction<
    typeof retrieveTempoSeasonState
>;
const mockedRetrieveWeather = retrieveHourlyWeatherFeatures as jest.MockedFunction<
    typeof retrieveHourlyWeatherFeatures
>;

function makeMockWeatherRows(refDate: string): WeatherFeatureRow[] {
    const derivedCols = new Set([
        'day_of_year',
        'dayofweek',
        'is_public_holiday',
        'school_holidays_count',
        'is_bridge_day',
        'installed_wind_capacity_mw',
        'installed_solar_capacity_mw',
        'years_since_2017',
        'nat_solar_mw_proxy',
    ]);
    const weatherCols = new Set([
        ...modelConfig.feature_columns.filter((c) => !derivedCols.has(c)),
        ...whiteModelConfig.feature_columns.filter((c) => !derivedCols.has(c)),
    ]);
    const rows: WeatherFeatureRow[] = [];
    for (let h = 1; h <= 5; h++) {
        const features: Record<string, number> = {};
        for (const col of weatherCols) {
            features[col] = col === 'nat_solar_6h6h_mean' ? 120.0 + h : 5.0 + h;
        }
        rows.push({ date: addDaysIso(refDate, h), features });
    }
    return rows;
}

describe('onnxPrediction', () => {
    beforeEach(() => {
        clearPredictionCache();
        jest.clearAllMocks();
        mockedLoadAsync.mockImplementation(async (mod: any) => {
            if (mod === 67890) {
                return [{ localUri: 'file:///mock/lgbm_white.onnx' }] as any;
            }
            return [{ localUri: 'file:///mock/lgbm_peak.onnx' }] as any;
        });
    });

    it('runs both 21-feature peak and 23-feature white ONNX models in parallel and outputs 3-color probabilities', async () => {
        expect(modelConfig.feature_columns).toHaveLength(21);
        expect(whiteModelConfig.feature_columns).toHaveLength(23);
        expect(whiteModelConfig.ui_thresholds).toEqual({
            red_moderate_threshold: 0.2,
            red_high_threshold: 0.5,
            white_decision_threshold: 0.45,
        });

        const refDate = '2027-01-10';
        const peakRunMock = jest.fn().mockResolvedValue({
            [modelConfig.output_name]: {
                data: new Float32Array([66000, 71000, 74000, 68000, 64000]),
            },
        });
        const whiteRunMock = jest.fn().mockResolvedValue({
            [whiteModelConfig.output_name]: {
                data: new Float32Array([52000, 56000, 58000, 54000, 50000]),
            },
        });
        mockedSessionCreate.mockImplementation(async (uri: any) => {
            if (String(uri).includes('white')) {
                return {
                    inputNames: whiteModelConfig.feature_columns,
                    outputNames: [whiteModelConfig.output_name],
                    run: whiteRunMock,
                } as any;
            }
            return {
                inputNames: modelConfig.feature_columns,
                outputNames: [modelConfig.output_name],
                run: peakRunMock,
            } as any;
        });
        mockedRetrieveSeasonState.mockResolvedValue({
            season: '2026-2027',
            referenceDate: refDate,
            todayColor: TempoColor.WHITE,
            tomorrowColor: TempoColor.UNKNOWN,
            seasonRedDaysCount: 10,
            seasonWhiteDaysCount: 20,
            monthRedDaysCount: 4,
            consecutiveRedDays: 0,
        });
        mockedRetrieveWeather.mockResolvedValue(makeMockWeatherRows(refDate));

        const bundle = await predictRedDays(new Date('2027-01-10T09:00:00.000Z'));

        expect(bundle.referenceDate).toBe(refDate);
        expect(bundle.seasonWhiteDaysCount).toBe(20);
        expect(bundle.redModerateThreshold).toBe(0.2);
        expect(bundle.redHighThreshold).toBe(0.5);
        expect(bundle.whiteDecisionThreshold).toBe(0.45);
        expect(bundle.predictions).toHaveLength(5);

        expect(peakRunMock).toHaveBeenCalledTimes(1);
        expect(whiteRunMock).toHaveBeenCalledTimes(1);

        const peakTensors = peakRunMock.mock.calls[0][0] as Record<string, any>;
        expect(Object.keys(peakTensors)).toEqual(modelConfig.feature_columns);
        expect(Object.keys(peakTensors)).toHaveLength(21);

        const whiteTensors = whiteRunMock.mock.calls[0][0] as Record<string, any>;
        expect(Object.keys(whiteTensors)).toEqual(whiteModelConfig.feature_columns);
        expect(Object.keys(whiteTensors)).toHaveLength(23);
        for (const col of whiteModelConfig.feature_columns) {
            const tensor = whiteTensors[col];
            expect(tensor.type).toBe('float32');
            expect(tensor.dims).toEqual([5, 1]);
            expect(tensor.data).toHaveLength(5);
            for (let i = 0; i < 5; i++) {
                expect(Number.isFinite(tensor.data[i])).toBe(true);
            }
        }
        // Check structural & solar features on J+1 (2027-01-11 = Monday)
        expect(peakTensors.day_of_year.data[0]).toBe(11);
        expect(peakTensors.dayofweek.data[0]).toBe(0);
        expect(peakTensors.years_since_2017.data[0]).toBe(9);
        expect(peakTensors.installed_wind_capacity_mw.data[0]).toBe(27000);
        expect(whiteTensors.is_public_holiday.data[0]).toBe(0);
        expect(whiteTensors.installed_solar_capacity_mw.data[0]).toBe(35000);
        expect(whiteTensors.nat_solar_6h6h_mean.data[0]).toBeCloseTo(121, 5);
        expect(whiteTensors.nat_solar_mw_proxy.data[0]).toBeCloseTo((121 * 35000) / 1000, 1);

        for (const p of bundle.predictions) {
            expect(p.probabilityBlue + p.probabilityWhite + p.probabilityRed).toBeCloseTo(1.0, 10);
            expect(Number.isFinite(p.predictedMean6h6hMw)).toBe(true);
        }
    });

    it('overrides J+1 deterministically when tomorrowColor is BLUE, WHITE, or RED and invalidates cache on white stock change', async () => {
        const refDate = '2027-01-17';
        const peakRunMock = jest.fn().mockResolvedValue({
            [modelConfig.output_name]: {
                data: new Float32Array([85000, 71000, 72000, 73000, 70000]),
            },
        });
        const whiteRunMock = jest.fn().mockResolvedValue({
            [whiteModelConfig.output_name]: {
                data: new Float32Array([62000, 56000, 55000, 54000, 52000]),
            },
        });
        mockedSessionCreate.mockImplementation(async (uri: any) => ({
            inputNames: String(uri).includes('white')
                ? whiteModelConfig.feature_columns
                : modelConfig.feature_columns,
            outputNames: [modelConfig.output_name],
            run: String(uri).includes('white') ? whiteRunMock : peakRunMock,
        }) as any);
        mockedRetrieveWeather.mockResolvedValue(makeMockWeatherRows(refDate));

        mockedRetrieveSeasonState.mockResolvedValue({
            season: '2026-2027',
            referenceDate: refDate,
            todayColor: TempoColor.RED,
            tomorrowColor: TempoColor.BLUE,
            seasonRedDaysCount: 14,
            seasonWhiteDaysCount: 22,
            monthRedDaysCount: 8,
            consecutiveRedDays: 4,
        });

        const blueBundle = await predictRedDays(new Date('2027-01-17T12:00:00.000Z'));
        expect(blueBundle.predictions[0].isOfficial).toBe(true);
        expect(blueBundle.predictions[0].color).toBe(TempoColor.BLUE);
        expect(blueBundle.predictions[0].probabilityBlue).toBe(1.0);
        expect(blueBundle.predictions[0].probabilityRed).toBe(0.0);
        expect(blueBundle.predictions[0].riskLevel).toBe('official');
        expect(blueBundle.predictions[0].reasonLabel).toBe('Couleur officielle RTE');

        // Switch tomorrowColor to WHITE
        mockedRetrieveSeasonState.mockResolvedValue({
            season: '2026-2027',
            referenceDate: refDate,
            todayColor: TempoColor.RED,
            tomorrowColor: TempoColor.WHITE,
            seasonRedDaysCount: 14,
            seasonWhiteDaysCount: 22,
            monthRedDaysCount: 8,
            consecutiveRedDays: 4,
        });

        const whiteBundle = await predictRedDays(new Date('2027-01-17T12:02:00.000Z'));
        expect(whiteBundle.predictions[0].color).toBe(TempoColor.WHITE);
        expect(whiteBundle.predictions[0].probabilityWhite).toBe(1.0);
        expect(whiteBundle.predictions[0].probabilityRed).toBe(0.0);

        // Changing seasonWhiteDaysCount invalidates cache
        mockedRetrieveSeasonState.mockResolvedValue({
            season: '2026-2027',
            referenceDate: refDate,
            todayColor: TempoColor.RED,
            tomorrowColor: TempoColor.RED,
            seasonRedDaysCount: 14,
            seasonWhiteDaysCount: 23,
            monthRedDaysCount: 8,
            consecutiveRedDays: 2,
        });

        const redBundle = await predictRedDays(new Date('2027-01-17T12:05:00.000Z'));
        expect(redBundle.predictions[0].color).toBe(TempoColor.RED);
        expect(redBundle.predictions[0].probabilityRed).toBe(1.0);
        expect(redBundle.predictions[0].isRedPredicted).toBe(true);
        expect(peakRunMock).toHaveBeenCalledTimes(3);
    });

    it('uses date-aware cache on hits and never caches inference errors', async () => {
        const refDate = '2027-01-10';
        const peakRunMock = jest
            .fn()
            .mockRejectedValueOnce(new Error('ONNX runtime failure'))
            .mockResolvedValueOnce({
                [modelConfig.output_name]: {
                    data: new Float32Array([65000, 66000, 67000, 68000, 69000]),
                },
            });
        const whiteRunMock = jest.fn().mockResolvedValue({
            [whiteModelConfig.output_name]: {
                data: new Float32Array([50000, 51000, 52000, 53000, 54000]),
            },
        });
        mockedSessionCreate.mockImplementation(async (uri: any) => ({
            inputNames: String(uri).includes('white')
                ? whiteModelConfig.feature_columns
                : modelConfig.feature_columns,
            outputNames: [modelConfig.output_name],
            run: String(uri).includes('white') ? whiteRunMock : peakRunMock,
        }) as any);
        mockedRetrieveSeasonState.mockResolvedValue({
            season: '2026-2027',
            referenceDate: refDate,
            todayColor: TempoColor.BLUE,
            tomorrowColor: TempoColor.UNKNOWN,
            seasonRedDaysCount: 10,
            seasonWhiteDaysCount: 20,
            monthRedDaysCount: 4,
            consecutiveRedDays: 0,
        });
        mockedRetrieveWeather.mockResolvedValue(makeMockWeatherRows(refDate));

        const t0 = new Date('2027-01-10T09:00:00.000Z');
        await expect(predictRedDays(t0)).rejects.toThrow('ONNX runtime failure');

        // Retry immediately: error was NOT cached, so inference runs again and succeeds
        const bundle1 = await predictRedDays(new Date('2027-01-10T09:01:00.000Z'));
        expect(bundle1.predictions).toHaveLength(5);
        expect(peakRunMock).toHaveBeenCalledTimes(2);

        // Subsequent call within 30 min TTL with identical state hits cache
        const bundle2 = await predictRedDays(new Date('2027-01-10T09:10:00.000Z'));
        expect(bundle2).toBe(bundle1);
        expect(peakRunMock).toHaveBeenCalledTimes(2);
    });
});
