import holidaysData from '../assets/config/holidays_fr.json';

export type IsoDate = string;

export interface ParisTimeParts {
    dateStr: IsoDate;
    year: number;
    month: number;
    day: number;
    hour: number;
    minute: number;
}

export interface HolidaysReference {
    zones: Record<string, string[][]>;
    public_holidays_by_year?: Record<string, string[]>;
    rte_excluded_mm_dd?: string[];
}

const DEFAULT_HOLIDAYS_REF: HolidaysReference = holidaysData as HolidaysReference;
const METROPOLITAN_ZONES = ['Zone A', 'Zone B', 'Zone C'] as const;
const WINTER_MONTHS = new Set([11, 12, 1, 2, 3]);
const RTE_EXCLUDED_MM_DD = new Set(['12-24', '12-31']);

const PARIS_FORMATTER = new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Europe/Paris',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23',
});

const PUBLIC_HOLIDAYS_CACHE = new Map<number, Set<IsoDate>>();

function pad2(n: number): string {
    return n < 10 ? `0${n}` : String(n);
}

/**
 * Extract Europe/Paris calendar date and 24h clock parts without relying on device local timezone.
 */
export function getParisTimeParts(date: Date): ParisTimeParts {
    const parts = PARIS_FORMATTER.formatToParts(date);
    let year = 0;
    let month = 0;
    let day = 0;
    let hour = 0;
    let minute = 0;

    for (const part of parts) {
        if (part.type === 'year') year = Number(part.value);
        else if (part.type === 'month') month = Number(part.value);
        else if (part.type === 'day') day = Number(part.value);
        else if (part.type === 'hour') hour = Number(part.value);
        else if (part.type === 'minute') minute = Number(part.value);
    }

    if (hour === 24) {
        hour = 0;
    }

    return {
        dateStr: `${year}-${pad2(month)}-${pad2(day)}`,
        year,
        month,
        day,
        hour,
        minute,
    };
}

/**
 * Format a Date instance as YYYY-MM-DD in Europe/Paris timezone.
 */
export function formatParisDate(date: Date): IsoDate {
    return getParisTimeParts(date).dateStr;
}

/**
 * Parse and validate an ISO calendar date string (YYYY-MM-DD).
 */
export function parseIsoDate(iso: IsoDate): { year: number; month: number; day: number } {
    const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso);
    if (!match) {
        throw new Error(`Invalid ISO date format: ${iso}`);
    }
    const year = Number(match[1]);
    const month = Number(match[2]);
    const day = Number(match[3]);
    const check = new Date(Date.UTC(year, month - 1, day));
    if (
        check.getUTCFullYear() !== year ||
        check.getUTCMonth() + 1 !== month ||
        check.getUTCDate() !== day
    ) {
        throw new Error(`Invalid calendar date: ${iso}`);
    }
    return { year, month, day };
}

/**
 * Format year, month (1-12), and day (1-31) as YYYY-MM-DD.
 */
export function toIsoDate(year: number, month: number, day: number): IsoDate {
    const check = new Date(Date.UTC(year, month - 1, day));
    const y = check.getUTCFullYear();
    const m = check.getUTCMonth() + 1;
    const d = check.getUTCDate();
    return `${y}-${pad2(m)}-${pad2(d)}`;
}

/**
 * Shift an ISO date by `deltaDays` calendar days using UTC calendar arithmetic.
 */
export function addDaysIso(iso: IsoDate, deltaDays: number): IsoDate {
    const { year, month, day } = parseIsoDate(iso);
    const shifted = new Date(Date.UTC(year, month - 1, day + deltaDays));
    return `${shifted.getUTCFullYear()}-${pad2(shifted.getUTCMonth() + 1)}-${pad2(shifted.getUTCDate())}`;
}

/**
 * Return Python-compatible weekday index: 0 = Monday .. 6 = Sunday.
 */
export function getDayOfWeek(iso: IsoDate): number {
    const { year, month, day } = parseIsoDate(iso);
    const utcDay = new Date(Date.UTC(year, month - 1, day)).getUTCDay();
    return (utcDay + 6) % 7;
}

/**
 * Return 1-based day of year (1..366), matching Python `date.timetuple().tm_yday`.
 */
export function getDayOfYear(iso: IsoDate): number {
    const { year, month, day } = parseIsoDate(iso);
    const targetUtc = Date.UTC(year, month - 1, day);
    const jan1Utc = Date.UTC(year, 0, 1);
    return Math.floor((targetUtc - jan1Utc) / 86400000) + 1;
}

/**
 * Return number of days in the given calendar month (1-12).
 */
export function daysInMonth(year: number, month: number): number {
    return new Date(Date.UTC(year, month, 0)).getUTCDate();
}

/**
 * Compute Gregorian Easter Sunday using the Meeus/Jones/Butcher integer algorithm.
 */
export function easterSunday(year: number): IsoDate {
    const a = year % 19;
    const b = Math.floor(year / 100);
    const c = year % 100;
    const d = Math.floor(b / 4);
    const e = b % 4;
    const f = Math.floor((b + 8) / 25);
    const g = Math.floor((b - f + 1) / 3);
    const h = (19 * a + b - d - g + 15) % 30;
    const i = Math.floor(c / 4);
    const k = c % 4;
    const ell = (32 + 2 * e + 2 * i - h - k) % 7;
    const m = Math.floor((a + 11 * h + 22 * ell) / 451);
    const month = Math.floor((h + ell - 7 * m + 114) / 31);
    const day = ((h + ell - 7 * m + 114) % 31) + 1;
    return toIsoDate(year, month, day);
}

/**
 * Return all 11 official French metropolitan public holidays for a calendar year.
 */
export function frenchPublicHolidays(year: number): Set<IsoDate> {
    const cached = PUBLIC_HOLIDAYS_CACHE.get(year);
    if (cached) {
        return cached;
    }

    const easter = easterSunday(year);
    const holidays = new Set<IsoDate>([
        toIsoDate(year, 1, 1),          // Jour de l'an
        addDaysIso(easter, 1),          // Lundi de Pâques
        toIsoDate(year, 5, 1),          // Fête du Travail
        toIsoDate(year, 5, 8),          // Victoire 1945
        addDaysIso(easter, 39),         // Ascension
        addDaysIso(easter, 50),         // Lundi de Pentecôte
        toIsoDate(year, 7, 14),         // Fête nationale
        toIsoDate(year, 8, 15),         // Assomption
        toIsoDate(year, 11, 1),         // Toussaint
        toIsoDate(year, 11, 11),        // Armistice 1918
        toIsoDate(year, 12, 25),        // Noël
    ]);
    PUBLIC_HOLIDAYS_CACHE.set(year, holidays);
    return holidays;
}

/**
 * Return true if `iso` is a French metropolitan public holiday.
 */
export function isPublicHoliday(iso: IsoDate): boolean {
    const { year } = parseIsoDate(iso);
    return frenchPublicHolidays(year).has(iso);
}

/**
 * Return true if `iso` falls in the RTE Tempo red-day window (Nov 1 - Mar 31).
 */
export function isInWinterWindow(iso: IsoDate): boolean {
    const { month } = parseIsoDate(iso);
    return WINTER_MONTHS.has(month);
}

/**
 * Return the starting year of the Tempo season (Sep 1 - Aug 31).
 */
export function getWinterStartYear(iso: IsoDate): number {
    const { year, month } = parseIsoDate(iso);
    return month >= 9 ? year : year - 1;
}

/**
 * Return Tempo season label such as '2026-2027'.
 */
export function getWinterSeason(iso: IsoDate): string {
    const start = getWinterStartYear(iso);
    return `${start}-${start + 1}`;
}

/**
 * Return true for Dec 24 and Dec 31, excluded by CRE deliberation 2026-189.
 */
export function isRte2026ExcludedDate(iso: IsoDate): boolean {
    parseIsoDate(iso);
    return RTE_EXCLUDED_MM_DD.has(iso.slice(5, 10));
}

/**
 * Return true if `iso` is eligible for a Tempo red day under RTE 2026 rules.
 */
export function isEligibleRedDay(iso: IsoDate): boolean {
    if (!isInWinterWindow(iso)) {
        return false;
    }
    if (getDayOfWeek(iso) >= 5) {
        return false;
    }
    if (isPublicHoliday(iso)) {
        return false;
    }
    if (isRte2026ExcludedDate(iso)) {
        return false;
    }
    return true;
}

/**
 * Return true if `iso` is eligible for a Tempo White day (Sep 1 - Aug 31, non-Sunday).
 */
export function isEligibleWhiteDay(iso: IsoDate): boolean {
    return getDayOfWeek(iso) !== 6;
}

/**
 * Return 1-based day index within the Tempo season (Sep 1 = 1, Aug 31 = 365/366).
 */
export function getTempoDayIndex(iso: IsoDate): number {
    const { year, month, day } = parseIsoDate(iso);
    const startYear = getWinterStartYear(iso);
    const targetUtc = Date.UTC(year, month - 1, day);
    const seasonStartUtc = Date.UTC(startYear, 8, 1); // September = 8 (0-indexed)
    return Math.floor((targetUtc - seasonStartUtc) / 86400000) + 1;
}

/**
 * Count remaining non-Sunday days from `iso` through August 31 of the same Tempo season.
 */
export function countRemainingNonSundaysInSeason(iso: IsoDate, inclusive = true): number {
    parseIsoDate(iso);
    const seasonEnd = toIsoDate(getWinterStartYear(iso) + 1, 8, 31);
    let cursor = inclusive ? iso : addDaysIso(iso, 1);
    let count = 0;
    while (cursor <= seasonEnd) {
        if (getDayOfWeek(cursor) !== 6) {
            count += 1;
        }
        cursor = addDaysIso(cursor, 1);
    }
    return count;
}

/**
 * Return true if weekday is a French bridge day (Monday before Tuesday holiday or Friday after Thursday holiday).
 */
export function isBridgeDay(iso: IsoDate): boolean {
    const dow = getDayOfWeek(iso);
    if (dow >= 5 || isPublicHoliday(iso)) {
        return false;
    }
    if (dow === 0) {
        return isPublicHoliday(addDaysIso(iso, 1));
    }
    if (dow === 4) {
        return isPublicHoliday(addDaysIso(iso, -1));
    }
    return false;
}

/**
 * Return number of metropolitan school zones (0..3) on holiday on `iso`.
 */
export function schoolHolidaysCount(
    iso: IsoDate,
    holidaysRef: HolidaysReference = DEFAULT_HOLIDAYS_REF
): number {
    parseIsoDate(iso);
    const zones = holidaysRef.zones ?? {};
    let count = 0;
    for (const zoneName of METROPOLITAN_ZONES) {
        const intervals = zones[zoneName] ?? [];
        for (const interval of intervals) {
            if (interval.length >= 2 && interval[0] <= iso && iso <= interval[1]) {
                count += 1;
                break;
            }
        }
    }
    return count;
}

/**
 * Count remaining RTE-2026-eligible red days in the same calendar month.
 */
export function countRemainingEligibleDaysInMonth(iso: IsoDate, inclusive = true): number {
    const { year, month, day } = parseIsoDate(iso);
    const lastDom = daysInMonth(year, month);
    const startDom = inclusive ? day : day + 1;
    let count = 0;
    for (let dom = startDom; dom <= lastDom; dom++) {
        if (isEligibleRedDay(toIsoDate(year, month, dom))) {
            count += 1;
        }
    }
    return count;
}

/**
 * Return true if adding another red day keeps streak <= maxConsecutive (RTE limit: 5).
 */
export function canExtendRedStreak(consecutiveRedDays: number, maxConsecutive = 5): boolean {
    return consecutiveRedDays < maxConsecutive;
}
