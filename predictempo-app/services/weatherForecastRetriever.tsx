import { fetchWeatherApi } from 'openmeteo';
import citiesConfig from '../assets/config/cities.json';
import modelConfig from '../assets/config/model_config_v2.json';
import { IsoDate, addDaysIso, formatParisDate, getParisTimeParts } from './frenchCalendar';

const API_URL = 'https://api.open-meteo.com/v1/forecast';
const MORNING_PEAK_HOURS = [8, 9, 10] as const;
const EVENING_PEAK_HOURS = [18, 19, 20] as const;
const MIN_VALID_HOURS_PER_DAY = 23;

export class UndefinedCityError extends Error {
    constructor(message: string) {
        super(message);
        this.name = 'UndefinedCityError';
    }
}

export class FetchWeatherError extends Error {
    constructor(message: string) {
        super(message);
        this.name = 'FetchWeatherError';
    }
}

export interface CitySpec {
    id: string;
    name: string;
    latitude: number;
    longitude: number;
    v1_active?: boolean;
    load_weight: number;
    wind_weight: number;
    solar_weight: number;
}

export interface HourlyCitySeries {
    cityId: string;
    timestampsUtcSec: number[];
    temperature2m: ArrayLike<number>;
    windSpeed100m: ArrayLike<number>;
    shortwaveRadiation: ArrayLike<number>;
}

export interface WeatherFeatureRow {
    date: IsoDate;
    features: Record<string, number>;
}

interface CityDailyMetrics {
    tempMorning: number;
    tempEvening: number;
    tempMean: number;
    windMorning: number;
    windEvening: number;
    windMean: number;
}

interface CityTempo6hMetrics {
    temp6h6hMean: number;
    wind6h6hMean: number;
    solar6h6hMean: number;
}

interface CityAggregatedSeries {
    daily: Map<IsoDate, CityDailyMetrics>;
    tempo6h: Map<IsoDate, CityTempo6hMetrics>;
}

interface NationalDailyMetrics {
    natTempMorning: number;
    natTempEvening: number;
    natTempMean: number;
    natWindMorning: number;
    natWindEvening: number;
    natWindMean: number;
}

function meanOf(values: number[]): number {
    let sum = 0;
    for (let i = 0; i < values.length; i++) {
        sum += values[i];
    }
    return sum / values.length;
}

function buildRequiredDates(referenceDate: IsoDate, nDaysToPredict: number): IsoDate[] {
    const dates: IsoDate[] = [];
    // J+1 needs 3-day thermal inertia from [J-2, J-1, J]
    for (let offset = -2; offset <= nDaysToPredict; offset++) {
        dates.push(addDaysIso(referenceDate, offset));
    }
    return dates;
}

function aggregateSingleCity(
    series: HourlyCitySeries,
    requiredDates: readonly IsoDate[],
    forecastDates: readonly IsoDate[]
): CityAggregatedSeries {
    const n = series.timestampsUtcSec.length;
    if (
        n === 0 ||
        series.temperature2m.length < n ||
        series.windSpeed100m.length < n ||
        series.shortwaveRadiation.length < n
    ) {
        throw new FetchWeatherError(
            `Incomplete hourly arrays for city ${series.cityId}: len=${n}`
        );
    }

    const buckets = new Map<IsoDate, Map<number, { temp: number; wind: number }>>();
    const tempoBuckets = new Map<IsoDate, { temp: number; wind: number; solar: number }[]>();
    for (let i = 0; i < n; i++) {
        const temp = Number(series.temperature2m[i]);
        const wind = Number(series.windSpeed100m[i]);
        const solar = Number(series.shortwaveRadiation[i]);
        if (!Number.isFinite(temp) || !Number.isFinite(wind) || !Number.isFinite(solar)) {
            continue;
        }
        const paris = getParisTimeParts(new Date(series.timestampsUtcSec[i] * 1000));
        let dayBucket = buckets.get(paris.dateStr);
        if (!dayBucket) {
            dayBucket = new Map<number, { temp: number; wind: number }>();
            buckets.set(paris.dateStr, dayBucket);
        }
        dayBucket.set(paris.hour, { temp, wind });

        const tempoDate = paris.hour >= 6 ? paris.dateStr : addDaysIso(paris.dateStr, -1);
        let tempoBucket = tempoBuckets.get(tempoDate);
        if (!tempoBucket) {
            tempoBucket = [];
            tempoBuckets.set(tempoDate, tempoBucket);
        }
        tempoBucket.push({ temp, wind, solar });
    }

    const dailyMap = new Map<IsoDate, CityDailyMetrics>();
    for (const dateStr of requiredDates) {
        const dayBucket = buckets.get(dateStr);
        if (!dayBucket || dayBucket.size < MIN_VALID_HOURS_PER_DAY) {
            throw new FetchWeatherError(
                `Missing or incomplete hourly weather for ${series.cityId} on ${dateStr} (valid hours: ${dayBucket ? dayBucket.size : 0})`
            );
        }

        const allTemps: number[] = [];
        const allWinds: number[] = [];
        for (const entry of dayBucket.values()) {
            allTemps.push(entry.temp);
            allWinds.push(entry.wind);
        }

        const morningTemps: number[] = [];
        const morningWinds: number[] = [];
        for (const h of MORNING_PEAK_HOURS) {
            const slot = dayBucket.get(h);
            if (!slot) {
                throw new FetchWeatherError(
                    `Missing morning peak hour ${h}:00 for ${series.cityId} on ${dateStr}`
                );
            }
            morningTemps.push(slot.temp);
            morningWinds.push(slot.wind);
        }

        const eveningTemps: number[] = [];
        const eveningWinds: number[] = [];
        for (const h of EVENING_PEAK_HOURS) {
            const slot = dayBucket.get(h);
            if (!slot) {
                throw new FetchWeatherError(
                    `Missing evening peak hour ${h}:00 for ${series.cityId} on ${dateStr}`
                );
            }
            eveningTemps.push(slot.temp);
            eveningWinds.push(slot.wind);
        }

        dailyMap.set(dateStr, {
            tempMorning: meanOf(morningTemps),
            tempEvening: meanOf(eveningTemps),
            tempMean: meanOf(allTemps),
            windMorning: meanOf(morningWinds),
            windEvening: meanOf(eveningWinds),
            windMean: meanOf(allWinds),
        });
    }

    const tempo6hMap = new Map<IsoDate, CityTempo6hMetrics>();
    for (const dateStr of forecastDates) {
        const tempoBucket = tempoBuckets.get(dateStr);
        if (!tempoBucket || tempoBucket.length < MIN_VALID_HOURS_PER_DAY) {
            throw new FetchWeatherError(
                `Missing or incomplete 6h-6h weather for ${series.cityId} on ${dateStr} (valid hours: ${tempoBucket ? tempoBucket.length : 0})`
            );
        }
        tempo6hMap.set(dateStr, {
            temp6h6hMean: meanOf(tempoBucket.map((e) => e.temp)),
            wind6h6hMean: meanOf(tempoBucket.map((e) => e.wind)),
            solar6h6hMean: meanOf(tempoBucket.map((e) => e.solar)),
        });
    }

    return { daily: dailyMap, tempo6h: tempo6hMap };
}

/**
 * Aggregate multi-city hourly UTC series into exact Europe/Paris calendar-aligned
 * national + per-city + 3-day thermal inertia + 6h-6h features for `J+1..J+nDaysToPredict`.
 */
export function aggregateHourlySeriesToFeatures(
    seriesByCity: readonly HourlyCitySeries[],
    referenceDate: IsoDate,
    nDaysToPredict = 5,
    cities: readonly CitySpec[] = citiesConfig.cities
): WeatherFeatureRow[] {
    if (nDaysToPredict < 1) {
        throw new FetchWeatherError(`nDaysToPredict must be >= 1, got ${nDaysToPredict}`);
    }

    const seriesMap = new Map<string, HourlyCitySeries>();
    for (const s of seriesByCity) {
        seriesMap.set(s.cityId.toUpperCase(), s);
    }

    const requiredDates = buildRequiredDates(referenceDate, nDaysToPredict);
    const forecastDates: IsoDate[] = [];
    for (let h = 1; h <= nDaysToPredict; h++) {
        forecastDates.push(addDaysIso(referenceDate, h));
    }

    const cityDaily = new Map<string, Map<IsoDate, CityDailyMetrics>>();
    const cityTempo6h = new Map<string, Map<IsoDate, CityTempo6hMetrics>>();

    for (const city of cities) {
        const series = seriesMap.get(city.id.toUpperCase());
        if (!series) {
            throw new UndefinedCityError(`Missing hourly series for city ${city.id}`);
        }
        const aggregated = aggregateSingleCity(series, requiredDates, forecastDates);
        cityDaily.set(city.id, aggregated.daily);
        cityTempo6h.set(city.id, aggregated.tempo6h);
    }

    const nationalDaily = new Map<IsoDate, NationalDailyMetrics>();
    for (const dateStr of requiredDates) {
        let natTempMorning = 0;
        let natTempEvening = 0;
        let natTempMean = 0;
        let natWindMorning = 0;
        let natWindEvening = 0;
        let natWindMean = 0;

        for (const city of cities) {
            const metrics = cityDaily.get(city.id)!.get(dateStr)!;
            natTempMorning += metrics.tempMorning * city.load_weight;
            natTempEvening += metrics.tempEvening * city.load_weight;
            natTempMean += metrics.tempMean * city.load_weight;
            natWindMorning += metrics.windMorning * city.wind_weight;
            natWindEvening += metrics.windEvening * city.wind_weight;
            natWindMean += metrics.windMean * city.wind_weight;
        }

        nationalDaily.set(dateStr, {
            natTempMorning,
            natTempEvening,
            natTempMean,
            natWindMorning,
            natWindEvening,
            natWindMean,
        });
    }

    const rows: WeatherFeatureRow[] = [];
    for (let h = 1; h <= nDaysToPredict; h++) {
        const d0 = addDaysIso(referenceDate, h);
        const d1 = addDaysIso(d0, -1);
        const d2 = addDaysIso(d0, -2);
        const d3 = addDaysIso(d0, -3);

        const nat0 = nationalDaily.get(d0)!;
        const nat1 = nationalDaily.get(d1)!;
        const nat2 = nationalDaily.get(d2)!;
        const nat3 = nationalDaily.get(d3)!;

        const natTempMean3dLag = (nat1.natTempMean + nat2.natTempMean + nat3.natTempMean) / 3.0;
        const natTempEvening3dLag =
            (nat1.natTempEvening + nat2.natTempEvening + nat3.natTempEvening) / 3.0;

        let natTemp6h6hMean = 0;
        let natWind6h6hMean = 0;
        let natSolar6h6hMean = 0;
        for (const city of cities) {
            const m6h = cityTempo6h.get(city.id)!.get(d0)!;
            natTemp6h6hMean += m6h.temp6h6hMean * city.load_weight;
            natWind6h6hMean += m6h.wind6h6hMean * city.wind_weight;
            natSolar6h6hMean += m6h.solar6h6hMean * city.solar_weight;
        }

        const features: Record<string, number> = {
            nat_temp_6h6h_mean: natTemp6h6hMean,
            nat_wind_6h6h_mean: natWind6h6hMean,
            nat_solar_6h6h_mean: natSolar6h6hMean,
            nat_temp_morning: nat0.natTempMorning,
            nat_temp_evening: nat0.natTempEvening,
            nat_temp_mean: nat0.natTempMean,
            nat_wind_morning: nat0.natWindMorning,
            nat_wind_evening: nat0.natWindEvening,
            nat_wind_mean: nat0.natWindMean,
            nat_temp_mean_lag1: nat1.natTempMean,
            nat_temp_mean_lag2: nat2.natTempMean,
            nat_temp_mean_lag3: nat3.natTempMean,
            nat_temp_mean_3d_lag: natTempMean3dLag,
            nat_temp_evening_lag1: nat1.natTempEvening,
            nat_temp_evening_lag2: nat2.natTempEvening,
            nat_temp_evening_lag3: nat3.natTempEvening,
            nat_temp_evening_3d_lag: natTempEvening3dLag,
            nat_cold_wave_delta: nat0.natTempEvening - natTempMean3dLag,
        };

        for (const city of cities) {
            const cMap = cityDaily.get(city.id)!;
            const c0 = cMap.get(d0)!;
            const c1 = cMap.get(d1)!;
            const c2 = cMap.get(d2)!;
            const c3 = cMap.get(d3)!;

            features[`temp_morning_${city.id}`] = c0.tempMorning;
            features[`temp_evening_${city.id}`] = c0.tempEvening;
            features[`wind_morning_${city.id}`] = c0.windMorning;
            features[`wind_evening_${city.id}`] = c0.windEvening;
            features[`temp_mean_3d_lag_${city.id}`] =
                (c1.tempMean + c2.tempMean + c3.tempMean) / 3.0;
        }

        for (const [key, val] of Object.entries(features)) {
            if (!Number.isFinite(val)) {
                throw new FetchWeatherError(`Non-finite weather feature ${key} on ${d0}: ${val}`);
            }
        }

        rows.push({ date: d0, features });
    }

    return rows;
}

/**
 * Fetch hourly `temperature_2m` and `wind_speed_100m` from Open-Meteo for all configured V2 cities
 * (`past_days=3`, `forecast_days=nDaysToPredict+1`, `timezone="Europe/Paris"`).
 */
export async function retrieveHourlyWeatherFeatures(
    referenceDate: IsoDate = formatParisDate(new Date()),
    nDaysToPredict = 5
): Promise<WeatherFeatureRow[]> {
    const cities: CitySpec[] = citiesConfig.cities;
    if (!cities || cities.length === 0) {
        throw new UndefinedCityError('Bundled cities.json contains no cities');
    }

    const params: Record<string, unknown> = {
        latitude: cities.map((c) => c.latitude),
        longitude: cities.map((c) => c.longitude),
        hourly: ['temperature_2m', 'wind_speed_100m', 'shortwave_radiation'],
        past_days: 3,
        forecast_days: nDaysToPredict + 2,
        timezone: 'Europe/Paris',
    };

    const configuredModel = modelConfig.openmeteo_model;
    if (configuredModel && configuredModel !== 'best_match') {
        params.models = configuredModel;
    }

    let responses: any[];
    try {
        responses = await fetchWeatherApi(API_URL, params);
    } catch (error) {
        const msg = error instanceof Error ? error.message : String(error);
        throw new FetchWeatherError(`Open-Meteo request failed: ${msg}`);
    }

    if (!responses || responses.length < cities.length) {
        throw new FetchWeatherError(
            `Expected ${cities.length} Open-Meteo city responses, got ${responses ? responses.length : 0}`
        );
    }

    const seriesByCity: HourlyCitySeries[] = cities.map((city, idx) => {
        const response = responses[idx];
        const hourly = response?.hourly?.();
        if (!hourly) {
            throw new FetchWeatherError(`Missing hourly block in Open-Meteo response for ${city.id}`);
        }

        const startSec = Number(hourly.time());
        const endSec = Number(hourly.timeEnd());
        const intervalSec = Number(hourly.interval());
        if (!Number.isFinite(startSec) || !Number.isFinite(endSec) || intervalSec <= 0) {
            throw new FetchWeatherError(`Invalid hourly time range for ${city.id}`);
        }

        const count = Math.floor((endSec - startSec) / intervalSec);
        const timestampsUtcSec = new Array<number>(count);
        for (let i = 0; i < count; i++) {
            timestampsUtcSec[i] = startSec + i * intervalSec;
        }

        const tempArr = hourly.variables(0)?.valuesArray();
        const windArr = hourly.variables(1)?.valuesArray();
        const solarArr = hourly.variables(2)?.valuesArray();
        if (!tempArr || !windArr || !solarArr) {
            throw new FetchWeatherError(`Missing temperature/wind/solar arrays for ${city.id}`);
        }

        return {
            cityId: city.id,
            timestampsUtcSec,
            temperature2m: tempArr,
            windSpeed100m: windArr,
            shortwaveRadiation: solarArr,
        };
    });

    return aggregateHourlySeriesToFeatures(seriesByCity, referenceDate, nDaysToPredict, cities);
}
