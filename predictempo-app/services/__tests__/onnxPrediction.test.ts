import { Asset } from 'expo-asset';
// eslint-disable-next-line import/no-unresolved
import { InferenceSession } from 'onnxruntime-react-native';
import modelConfig from '../../assets/config/model_config_v2.json';
import { addDaysIso } from '../frenchCalendar';
import { clearPredictionCache, predictRedDays } from '../onnxPrediction';
import { TempoColor, retrieveTempoSeasonState } from '../redDaysRetriever';
import { WeatherFeatureRow, retrieveHourlyWeatherFeatures } from '../weatherForecastRetriever';

jest.mock(
    '../../assets/neural_networks/lgbm_peak_residual_load_v2.onnx',
    () => 12345,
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
    const weatherCols = modelConfig.feature_columns.filter(
        (c) =>
            ![
                'day_of_year',
                'dayofweek',
                'school_holidays_count',
                'is_bridge_day',
                'installed_wind_capacity_mw',
                'years_since_2017',
            ].includes(c)
    );
    const rows: WeatherFeatureRow[] = [];
    for (let h = 1; h <= 5; h++) {
        const features: Record<string, number> = {};
        for (const col of weatherCols) {
            features[col] = 5.0 + h;
        }
        rows.push({ date: addDaysIso(refDate, h), features });
    }
    return rows;
}

describe('onnxPrediction', () => {
    beforeEach(() => {
        clearPredictionCache();
        jest.clearAllMocks();
        mockedLoadAsync.mockResolvedValue([{ localUri: 'file:///mock/lgbm_v2.onnx' }] as any);
    });

    it('assembles all 21 [5, 1] float32 tensors matching model_config_v2.json and runs MC simulation', async () => {
        expect(modelConfig.feature_columns).toHaveLength(21);
        expect(modelConfig.ar1_rho).toBe(0.5937);
        expect(modelConfig.decision_threshold).toBe(0.2);

        const refDate = '2027-01-10';
        const runMock = jest.fn().mockResolvedValue({
            [modelConfig.output_name]: {
                data: new Float32Array([66000, 71000, 74000, 68000, 64000]),
            },
        });
        mockedSessionCreate.mockResolvedValue({
            inputNames: modelConfig.feature_columns,
            outputNames: [modelConfig.output_name],
            run: runMock,
        } as any);
        mockedRetrieveSeasonState.mockResolvedValue({
            season: '2026-2027',
            referenceDate: refDate,
            todayColor: TempoColor.WHITE,
            tomorrowColor: TempoColor.UNKNOWN,
            seasonRedDaysCount: 10,
            monthRedDaysCount: 4,
            consecutiveRedDays: 0,
        });
        mockedRetrieveWeather.mockResolvedValue(makeMockWeatherRows(refDate));

        const bundle = await predictRedDays(new Date('2027-01-10T09:00:00.000Z'));

        expect(bundle.referenceDate).toBe(refDate);
        expect(bundle.decisionThreshold).toBe(modelConfig.decision_threshold);
        expect(bundle.predictions).toHaveLength(5);

        expect(runMock).toHaveBeenCalledTimes(1);
        const inputTensors = runMock.mock.calls[0][0] as Record<string, any>;
        expect(Object.keys(inputTensors)).toEqual(modelConfig.feature_columns);
        expect(Object.keys(inputTensors)).toHaveLength(21);
        expect(Object.keys(inputTensors).some((k) => k.endsWith('_PARIS'))).toBe(false);
        for (const col of modelConfig.feature_columns) {
            const tensor = inputTensors[col];
            expect(tensor.type).toBe('float32');
            expect(tensor.dims).toEqual([5, 1]);
            expect(tensor.data).toHaveLength(5);
            for (let i = 0; i < 5; i++) {
                expect(Number.isFinite(tensor.data[i])).toBe(true);
            }
        }
        // Check structural & calendar features on J+1 (2027-01-11 = Monday)
        expect(inputTensors.day_of_year.data[0]).toBe(11);
        expect(inputTensors.dayofweek.data[0]).toBe(0);
        expect(inputTensors.years_since_2017.data[0]).toBe(9);
        expect(inputTensors.installed_wind_capacity_mw.data[0]).toBe(27000);
    });

    it('overrides J+1 deterministically when tomorrowColor is published as BLUE or RED', async () => {
        const refDate = '2027-01-17';
        const runMock = jest.fn().mockResolvedValue({
            [modelConfig.output_name]: {
                data: new Float32Array([85000, 71000, 72000, 73000, 70000]),
            },
        });
        mockedSessionCreate.mockResolvedValue({
            inputNames: modelConfig.feature_columns,
            outputNames: [modelConfig.output_name],
            run: runMock,
        } as any);
        mockedRetrieveWeather.mockResolvedValue(makeMockWeatherRows(refDate));

        mockedRetrieveSeasonState.mockResolvedValue({
            season: '2026-2027',
            referenceDate: refDate,
            todayColor: TempoColor.RED,
            tomorrowColor: TempoColor.BLUE,
            seasonRedDaysCount: 14,
            monthRedDaysCount: 8,
            consecutiveRedDays: 4,
        });

        const blueBundle = await predictRedDays(new Date('2027-01-17T12:00:00.000Z'));
        expect(blueBundle.predictions[0].isOfficial).toBe(true);
        expect(blueBundle.predictions[0].color).toBe(TempoColor.BLUE);
        expect(blueBundle.predictions[0].probabilityRed).toBe(0.0);
        expect(blueBundle.predictions[0].isRedPredicted).toBe(false);
        expect(blueBundle.predictions[0].badge).toBe('Officiel');
        expect(blueBundle.predictions[0].riskLevel).toBe('official');
        expect(blueBundle.predictions[0].reasonLabel).toBe('Couleur officielle RTE');

        // Now tomorrowColor switches to RED -> cache key invalidates and J+1 becomes RED 1.0
        mockedRetrieveSeasonState.mockResolvedValue({
            season: '2026-2027',
            referenceDate: refDate,
            todayColor: TempoColor.RED,
            tomorrowColor: TempoColor.RED,
            seasonRedDaysCount: 14,
            monthRedDaysCount: 8,
            consecutiveRedDays: 2,
        });

        const redBundle = await predictRedDays(new Date('2027-01-17T12:05:00.000Z'));
        expect(redBundle.predictions[0].isOfficial).toBe(true);
        expect(redBundle.predictions[0].color).toBe(TempoColor.RED);
        expect(redBundle.predictions[0].probabilityRed).toBe(1.0);
        expect(redBundle.predictions[0].isRedPredicted).toBe(true);
        expect(redBundle.predictions[0].badge).toBe('Officiel');
        expect(redBundle.predictions[0].riskLevel).toBe('official');
        expect(redBundle.predictions[0].reasonLabel).toBe('Couleur officielle RTE');
    });

    it('uses date-aware cache on hits and never caches inference errors', async () => {
        const refDate = '2027-01-10';
        const runMock = jest
            .fn()
            .mockRejectedValueOnce(new Error('ONNX runtime failure'))
            .mockResolvedValueOnce({
                [modelConfig.output_name]: {
                    data: new Float32Array([65000, 66000, 67000, 68000, 69000]),
                },
            });
        mockedSessionCreate.mockResolvedValue({
            inputNames: modelConfig.feature_columns,
            outputNames: [modelConfig.output_name],
            run: runMock,
        } as any);
        mockedRetrieveSeasonState.mockResolvedValue({
            season: '2026-2027',
            referenceDate: refDate,
            todayColor: TempoColor.BLUE,
            tomorrowColor: TempoColor.UNKNOWN,
            seasonRedDaysCount: 10,
            monthRedDaysCount: 4,
            consecutiveRedDays: 0,
        });
        mockedRetrieveWeather.mockResolvedValue(makeMockWeatherRows(refDate));

        const t0 = new Date('2027-01-10T09:00:00.000Z');
        await expect(predictRedDays(t0)).rejects.toThrow('ONNX runtime failure');

        // Retry immediately: error was NOT cached, so inference runs again and succeeds
        const bundle1 = await predictRedDays(new Date('2027-01-10T09:01:00.000Z'));
        expect(bundle1.predictions).toHaveLength(5);
        expect(runMock).toHaveBeenCalledTimes(2);

        // Subsequent call within 30 min TTL with identical state hits cache
        const bundle2 = await predictRedDays(new Date('2027-01-10T09:10:00.000Z'));
        expect(bundle2).toBe(bundle1);
        expect(runMock).toHaveBeenCalledTimes(2);
    });
});
