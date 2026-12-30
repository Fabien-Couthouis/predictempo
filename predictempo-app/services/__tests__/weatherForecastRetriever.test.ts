import { fetchWeatherApi } from 'openmeteo';
import citiesConfig from '../../assets/config/cities.json';
import { addDaysIso, getParisTimeParts } from '../frenchCalendar';
import {
    FetchWeatherError,
    retrieveHourlyWeatherFeatures,
} from '../weatherForecastRetriever';

jest.mock('openmeteo', () => ({
    fetchWeatherApi: jest.fn(),
}));

const mockedFetchWeatherApi = fetchWeatherApi as jest.MockedFunction<typeof fetchWeatherApi>;

function buildMockHourlyResponse(
    startDate: string,
    totalDays: number,
    tempForDayHour: (dateStr: string, hour: number) => number,
    windForDayHour: (dateStr: string, hour: number) => number
) {
    const startSec = Math.floor(Date.parse(`${startDate}T00:00:00+01:00`) / 1000);
    const totalHours = totalDays * 24;
    const endSec = startSec + totalHours * 3600;
    const temps = new Float32Array(totalHours);
    const winds = new Float32Array(totalHours);

    for (let i = 0; i < totalHours; i++) {
        const ts = startSec + i * 3600;
        const paris = getParisTimeParts(new Date(ts * 1000));
        temps[i] = tempForDayHour(paris.dateStr, paris.hour);
        winds[i] = windForDayHour(paris.dateStr, paris.hour);
    }

    return {
        hourly: () => ({
            time: () => BigInt(startSec),
            timeEnd: () => BigInt(endSec),
            interval: () => 3600,
            variables: (idx: number) => ({
                valuesArray: () => (idx === 0 ? temps : winds),
            }),
        }),
    };
}

describe('weatherForecastRetriever', () => {
    beforeEach(() => {
        jest.clearAllMocks();
    });

    it('queries all 11 cities including REIMS and RENNES with best_match, past_days=3, forecast_days=6', async () => {
        const refDate = '2027-01-10';
        const startDate = addDaysIso(refDate, -3);
        const dayIndex = (d: string) => {
            for (let k = -3; k <= 5; k++) {
                if (addDaysIso(refDate, k) === d) return k;
            }
            return 0;
        };

        mockedFetchWeatherApi.mockResolvedValue(
            citiesConfig.cities.map(() =>
                buildMockHourlyResponse(
                    startDate,
                    9,
                    (d) => dayIndex(d) * 10,
                    (d) => 20 + dayIndex(d)
                )
            ) as any
        );

        const rows = await retrieveHourlyWeatherFeatures(refDate, 5);
        expect(rows).toHaveLength(5);

        expect(mockedFetchWeatherApi).toHaveBeenCalledTimes(1);
        const [, params] = mockedFetchWeatherApi.mock.calls[0];
        expect((params as any).latitude).toHaveLength(11);
        expect((params as any).longitude).toHaveLength(11);
        expect((params as any).hourly).toEqual(['temperature_2m', 'wind_speed_100m']);
        expect((params as any).past_days).toBe(3);
        expect((params as any).forecast_days).toBe(6);
        expect((params as any).timezone).toBe('Europe/Paris');
        expect((params as any).models).toBeUndefined();

        // Verify zero 1-day shift:
        // J+1 (dayIndex=1 -> temp=10) must NOT receive J's weather (dayIndex=0 -> temp=0).
        // J+1's 3-day inertia lags must be J (0), J-1 (-10), J-2 (-20) -> mean = -10.
        expect(rows[0].date).toBe('2027-01-11');
        expect(rows[0].features.nat_temp_morning).toBeCloseTo(10, 5);
        expect(rows[0].features.nat_temp_evening).toBeCloseTo(10, 5);
        expect(rows[0].features.nat_temp_mean_lag1).toBeCloseTo(0, 5);
        expect(rows[0].features.nat_temp_mean_lag2).toBeCloseTo(-10, 5);
        expect(rows[0].features.nat_temp_mean_lag3).toBeCloseTo(-20, 5);
        expect(rows[0].features.nat_temp_mean_3d_lag).toBeCloseTo(-10, 5);
        expect(rows[0].features.nat_cold_wave_delta).toBeCloseTo(20, 5);

        // Verify J+5 (dayIndex=5 -> temp=50, wind=25) and REIMS/RENNES presence with zero NaNs
        expect(rows[4].date).toBe('2027-01-15');
        expect(rows[4].features.temp_morning_REIMS).toBeCloseTo(50, 5);
        expect(rows[4].features.wind_evening_RENNES).toBeCloseTo(25, 5);
        for (const row of rows) {
            expect(Object.keys(row.features)).toHaveLength(70);
            for (const val of Object.values(row.features)) {
                expect(Number.isFinite(val)).toBe(true);
            }
        }
    });

    it('handles March DST spring-forward 23-hour day cleanly', async () => {
        // 2027-03-28 is Europe/Paris spring-forward day (23 hours)
        const refDate = '2027-03-26';
        const startDate = addDaysIso(refDate, -3);

        mockedFetchWeatherApi.mockResolvedValue(
            citiesConfig.cities.map(() =>
                buildMockHourlyResponse(startDate, 9, () => 8.5, () => 15.0)
            ) as any
        );

        const rows = await retrieveHourlyWeatherFeatures(refDate, 5);
        expect(rows.map((r) => r.date)).toEqual([
            '2027-03-27',
            '2027-03-28',
            '2027-03-29',
            '2027-03-30',
            '2027-03-31',
        ]);
        expect(rows[1].features.nat_temp_evening).toBeCloseTo(8.5, 5);
    });

    it('throws FetchWeatherError when J+4/J+5 contain NaN values', async () => {
        const refDate = '2027-01-10';
        const startDate = addDaysIso(refDate, -3);

        mockedFetchWeatherApi.mockResolvedValue(
            citiesConfig.cities.map(() =>
                buildMockHourlyResponse(
                    startDate,
                    9,
                    (d) => (d === '2027-01-14' || d === '2027-01-15' ? Number.NaN : 5.0),
                    () => 10.0
                )
            ) as any
        );

        await expect(retrieveHourlyWeatherFeatures(refDate, 5)).rejects.toThrow(FetchWeatherError);
    });
});
