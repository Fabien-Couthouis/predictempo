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
    windForDayHour: (dateStr: string, hour: number) => number,
    solarForDayHour: (dateStr: string, hour: number) => number = () => 120.0
) {
    const startSec = Math.floor(Date.parse(`${startDate}T00:00:00+01:00`) / 1000);
    const totalHours = totalDays * 24;
    const endSec = startSec + totalHours * 3600;
    const temps = new Float32Array(totalHours);
    const winds = new Float32Array(totalHours);
    const solars = new Float32Array(totalHours);

    for (let i = 0; i < totalHours; i++) {
        const ts = startSec + i * 3600;
        const paris = getParisTimeParts(new Date(ts * 1000));
        temps[i] = tempForDayHour(paris.dateStr, paris.hour);
        winds[i] = windForDayHour(paris.dateStr, paris.hour);
        solars[i] = solarForDayHour(paris.dateStr, paris.hour);
    }

    return {
        hourly: () => ({
            time: () => BigInt(startSec),
            timeEnd: () => BigInt(endSec),
            interval: () => 3600,
            variables: (idx: number) => ({
                valuesArray: () => (idx === 0 ? temps : idx === 1 ? winds : solars),
            }),
        }),
    };
}

describe('weatherForecastRetriever', () => {
    beforeEach(() => {
        jest.clearAllMocks();
    });

    it('queries all 11 cities including REIMS and RENNES with best_match, past_days=3, forecast_days=7', async () => {
        const refDate = '2027-01-10';
        const startDate = addDaysIso(refDate, -3);
        const dayIndex = (d: string) => {
            for (let k = -3; k <= 6; k++) {
                if (addDaysIso(refDate, k) === d) return k;
            }
            return 0;
        };

        mockedFetchWeatherApi.mockResolvedValue(
            citiesConfig.cities.map(() =>
                buildMockHourlyResponse(
                    startDate,
                    10,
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
        expect((params as any).hourly).toEqual([
            'temperature_2m',
            'wind_speed_100m',
            'shortwave_radiation',
        ]);
        expect((params as any).past_days).toBe(3);
        expect((params as any).forecast_days).toBe(7);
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
            expect(Object.keys(row.features)).toHaveLength(73);
            for (const val of Object.values(row.features)) {
                expect(Number.isFinite(val)).toBe(true);
            }
        }
    });

    it('computes exact J+5 06:00..05:59 D+1 6h-6h window with solar_weight and zero nulls', async () => {
        const refDate = '2027-01-10';
        const startDate = addDaysIso(refDate, -3);
        const j5Date = addDaysIso(refDate, 5); // 2027-01-15
        const j6Date = addDaysIso(refDate, 6); // 2027-01-16

        mockedFetchWeatherApi.mockResolvedValue(
            citiesConfig.cities.map((city) =>
                buildMockHourlyResponse(
                    startDate,
                    10,
                    (d, h) => {
                        if (d === j5Date && h >= 6) return 10.0;
                        if (d === j6Date && h < 6) return 2.0;
                        return 0.0;
                    },
                    (d, h) => {
                        if (d === j5Date && h >= 6) return 20.0;
                        if (d === j6Date && h < 6) return 4.0;
                        return 10.0;
                    },
                    (d, h) => {
                        const base = city.id === 'BORDEAUX' || city.id === 'TOULOUSE' ? 400.0 : 100.0;
                        if (d === j5Date && h >= 6) return base;
                        if (d === j6Date && h < 6) return 0.0;
                        return 50.0;
                    }
                )
            ) as any
        );

        const rows = await retrieveHourlyWeatherFeatures(refDate, 5);
        const j5Row = rows[4];
        expect(j5Row.date).toBe(j5Date);
        // 18h of 10.0 + 6h of 2.0 = (180 + 12) / 24 = 8.0
        expect(j5Row.features.nat_temp_6h6h_mean).toBeCloseTo(8.0, 5);
        // 18h of 20.0 + 6h of 4.0 = (360 + 24) / 24 = 16.0
        expect(j5Row.features.nat_wind_6h6h_mean).toBeCloseTo(16.0, 5);
        // BORDEAUX (0.22) + TOULOUSE (0.20) = 0.42 at 400 * 18/24 = 300; others (0.58) at 100 * 18/24 = 75 -> 0.42*300 + 0.58*75 = 169.5
        expect(j5Row.features.nat_solar_6h6h_mean).toBeCloseTo(169.5, 5);
    });

    it('handles March DST spring-forward 23-hour day cleanly', async () => {
        // 2027-03-28 is Europe/Paris spring-forward day (23 hours)
        const refDate = '2027-03-26';
        const startDate = addDaysIso(refDate, -3);

        mockedFetchWeatherApi.mockResolvedValue(
            citiesConfig.cities.map(() =>
                buildMockHourlyResponse(startDate, 10, () => 8.5, () => 15.0)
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
                    10,
                    (d) => (d === '2027-01-14' || d === '2027-01-15' ? Number.NaN : 5.0),
                    () => 10.0
                )
            ) as any
        );

        await expect(retrieveHourlyWeatherFeatures(refDate, 5)).rejects.toThrow(FetchWeatherError);
    });
});
