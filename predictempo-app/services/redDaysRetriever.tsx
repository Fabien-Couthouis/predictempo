import {
    IsoDate,
    addDaysIso,
    getParisTimeParts,
    getWinterSeason,
    getWinterStartYear,
} from './frenchCalendar';

const API_BASE_URL = 'https://www.api-couleur-tempo.fr/api';
const JOURS_TEMPO_URL = `${API_BASE_URL}/joursTempo`;
const STATS_API_URL = `${API_BASE_URL}/stats`;
const TODAY_API_URL = `${API_BASE_URL}/jourTempo/today`;
const TOMORROW_API_URL = `${API_BASE_URL}/jourTempo/tomorrow`;

const UNKNOWN_PRE_PUB_TTL_MS = 15 * 60 * 1000;
const DEFAULT_TTL_MS = 2 * 60 * 60 * 1000;
const ANNUAL_RED_QUOTA = 22;
const ANNUAL_WHITE_QUOTA = 43;

export enum TempoColor {
    UNKNOWN = 0,
    BLUE = 1,
    WHITE = 2,
    RED = 3,
    BLUE_OR_WHITE = 4, // result of the prediction is not red but we do not know if it is blue or white
}

export class FetchRedDayError extends Error {
    constructor(message: string) {
        super(message);
        this.name = 'FetchRedDayError';
    }
}

export interface TempoApiDayRecord {
    dateJour: string;
    codeJour: number;
    periode?: string;
    libCouleur?: string;
}

export interface TempoSeasonState {
    season: string;
    referenceDate: IsoDate;
    todayColor: TempoColor;
    tomorrowColor: TempoColor;
    seasonRedDaysCount: number;
    seasonWhiteDaysCount: number;
    monthRedDaysCount: number;
    consecutiveRedDays: number;
}

interface TempoCacheEntry {
    state: TempoSeasonState;
    fetchedAtMs: number;
    fetchedBefore11hParis: boolean;
}

let seasonStateCache: TempoCacheEntry | null = null;

function toTempoColor(code: unknown): TempoColor {
    const num = Number(code);
    if (num === 1 || num === 2 || num === 3) {
        return num as TempoColor;
    }
    return TempoColor.UNKNOWN;
}

function isIsoDateString(value: unknown): value is IsoDate {
    return typeof value === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(value);
}

/**
 * Derive season red-day counters, active consecutive streak, and today/tomorrow colors
 * from `/api/joursTempo?periode=...` records relative to `referenceDate` (Europe/Paris YYYY-MM-DD).
 */
export function deriveTempoSeasonState(
    records: readonly TempoApiDayRecord[],
    referenceDate: IsoDate
): TempoSeasonState {
    const colorByDate = new Map<IsoDate, TempoColor>();
    for (const rec of records) {
        if (rec && isIsoDateString(rec.dateJour)) {
            colorByDate.set(rec.dateJour, toTempoColor(rec.codeJour));
        }
    }

    const season = getWinterSeason(referenceDate);
    const seasonStartYear = getWinterStartYear(referenceDate);
    const seasonStart: IsoDate = `${seasonStartYear}-09-01`;
    const winterStart: IsoDate = `${seasonStartYear}-11-01`;
    const monthPrefix = referenceDate.slice(0, 7);
    const tomorrowDate = addDaysIso(referenceDate, 1);

    const todayColor = colorByDate.get(referenceDate) ?? TempoColor.UNKNOWN;
    const tomorrowColor = colorByDate.get(tomorrowDate) ?? TempoColor.UNKNOWN;

    let seasonRedDaysCount = 0;
    let seasonWhiteDaysCount = 0;
    let monthRedDaysCount = 0;

    for (const [dateStr, color] of colorByDate.entries()) {
        if (color === TempoColor.WHITE) {
            if (dateStr >= seasonStart && dateStr <= referenceDate) {
                seasonWhiteDaysCount += 1;
            }
            continue;
        }
        if (color !== TempoColor.RED) {
            continue;
        }
        if (dateStr >= winterStart && dateStr <= referenceDate) {
            seasonRedDaysCount += 1;
        }
        if (dateStr.startsWith(monthPrefix) && dateStr <= referenceDate) {
            monthRedDaysCount += 1;
        }
    }

    let consecutiveRedDays = 0;
    let cursor = referenceDate;
    while (colorByDate.get(cursor) === TempoColor.RED) {
        consecutiveRedDays += 1;
        cursor = addDaysIso(cursor, -1);
    }

    return {
        season,
        referenceDate,
        todayColor,
        tomorrowColor,
        seasonRedDaysCount,
        seasonWhiteDaysCount,
        monthRedDaysCount,
        consecutiveRedDays,
    };
}

function isCacheEntryValid(entry: TempoCacheEntry, now: Date): boolean {
    const parisNow = getParisTimeParts(now);
    if (entry.state.referenceDate !== parisNow.dateStr) {
        return false;
    }

    const ageMs = now.getTime() - entry.fetchedAtMs;
    if (ageMs < 0) {
        return false;
    }

    if (entry.state.tomorrowColor === TempoColor.UNKNOWN) {
        if (entry.fetchedBefore11hParis && parisNow.hour >= 11) {
            return false;
        }
        const nearOrAfterPubWindow =
            parisNow.hour > 10 || (parisNow.hour === 10 && parisNow.minute >= 45);
        if (nearOrAfterPubWindow && ageMs >= UNKNOWN_PRE_PUB_TTL_MS) {
            return false;
        }
    }

    return ageMs < DEFAULT_TTL_MS;
}

async function fetchPrimarySeasonRecords(season: string): Promise<TempoApiDayRecord[]> {
    const url = `${JOURS_TEMPO_URL}?periode=${encodeURIComponent(season)}`;
    const response = await fetch(url);
    if (!response.ok) {
        throw new FetchRedDayError(
            `Failed to fetch Tempo season history (${response.status} ${response.statusText})`
        );
    }
    const payload: unknown = await response.json();
    if (!Array.isArray(payload) || payload.length === 0) {
        throw new FetchRedDayError(`Empty or invalid Tempo season payload for ${season}`);
    }
    return payload as TempoApiDayRecord[];
}

async function fetchFallbackSeasonState(
    season: string,
    referenceDate: IsoDate
): Promise<TempoSeasonState> {
    const [statsRes, todayRes, tomorrowRes] = await Promise.all([
        fetch(STATS_API_URL),
        fetch(TODAY_API_URL),
        fetch(TOMORROW_API_URL),
    ]);

    if (!statsRes.ok || !todayRes.ok || !tomorrowRes.ok) {
        throw new FetchRedDayError(
            `Fallback Tempo API failed: stats=${statsRes.status}, today=${todayRes.status}, tomorrow=${tomorrowRes.status}`
        );
    }

    const [statsJson, todayJson, tomorrowJson] = (await Promise.all([
        statsRes.json(),
        todayRes.json(),
        tomorrowRes.json(),
    ])) as [Record<string, unknown>, Record<string, unknown>, Record<string, unknown>];

    let rawRedCount: number | null = null;
    if (typeof statsJson.joursRougesConsommes === 'number' && Number.isFinite(statsJson.joursRougesConsommes)) {
        rawRedCount = statsJson.joursRougesConsommes;
    } else if (typeof statsJson.joursRougesRestants === 'number' && Number.isFinite(statsJson.joursRougesRestants)) {
        rawRedCount = ANNUAL_RED_QUOTA - statsJson.joursRougesRestants;
    }

    if (rawRedCount === null) {
        throw new FetchRedDayError('Fallback /api/stats response missing red-day counters');
    }

    const seasonRedDaysCount = Math.min(ANNUAL_RED_QUOTA, Math.max(0, Math.round(rawRedCount)));

    let rawWhiteCount = 0;
    if (typeof statsJson.joursBlancsConsommes === 'number' && Number.isFinite(statsJson.joursBlancsConsommes)) {
        rawWhiteCount = statsJson.joursBlancsConsommes;
    } else if (typeof statsJson.joursBlancsRestants === 'number' && Number.isFinite(statsJson.joursBlancsRestants)) {
        rawWhiteCount = ANNUAL_WHITE_QUOTA - statsJson.joursBlancsRestants;
    }
    const seasonWhiteDaysCount = Math.min(ANNUAL_WHITE_QUOTA, Math.max(0, Math.round(rawWhiteCount)));

    const todayColor = toTempoColor(todayJson?.codeJour);
    const tomorrowColor = toTempoColor(tomorrowJson?.codeJour);

    return {
        season,
        referenceDate,
        todayColor,
        tomorrowColor,
        seasonRedDaysCount,
        seasonWhiteDaysCount,
        monthRedDaysCount: 0,
        consecutiveRedDays: todayColor === TempoColor.RED ? 1 : 0,
    };
}

/**
 * Retrieve the live Tempo season state with Europe/Paris date- and 11:00-CET-aware TTL caching.
 * Never caches failed HTTP responses.
 */
export async function retrieveTempoSeasonState(now: Date = new Date()): Promise<TempoSeasonState> {
    if (seasonStateCache && isCacheEntryValid(seasonStateCache, now)) {
        return seasonStateCache.state;
    }

    const parisNow = getParisTimeParts(now);
    const referenceDate = parisNow.dateStr;
    const season = getWinterSeason(referenceDate);

    let state: TempoSeasonState;
    try {
        const records = await fetchPrimarySeasonRecords(season);
        state = deriveTempoSeasonState(records, referenceDate);
    } catch (primaryError) {
        try {
            state = await fetchFallbackSeasonState(season, referenceDate);
        } catch (fallbackError) {
            const primaryMsg = primaryError instanceof Error ? primaryError.message : String(primaryError);
            const fallbackMsg = fallbackError instanceof Error ? fallbackError.message : String(fallbackError);
            throw new FetchRedDayError(
                `Unable to retrieve Tempo season state (primary: ${primaryMsg}; fallback: ${fallbackMsg})`
            );
        }
    }

    seasonStateCache = {
        state,
        fetchedAtMs: now.getTime(),
        fetchedBefore11hParis: parisNow.hour < 11,
    };

    return state;
}

export function clearTempoCache(): void {
    seasonStateCache = null;
}

export async function retrieveTodayColor(now: Date = new Date()): Promise<TempoColor> {
    const state = await retrieveTempoSeasonState(now);
    return state.todayColor;
}

export async function retrieveTomorrowColor(now: Date = new Date()): Promise<TempoColor> {
    const state = await retrieveTempoSeasonState(now);
    return state.tomorrowColor;
}
