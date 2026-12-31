import {
    addDaysIso,
    canExtendRedStreak,
    countRemainingEligibleDaysInMonth,
    countRemainingNonSundaysInSeason,
    daysInMonth,
    easterSunday,
    formatParisDate,
    frenchPublicHolidays,
    getDayOfWeek,
    getDayOfYear,
    getParisTimeParts,
    getTempoDayIndex,
    getWinterSeason,
    getWinterStartYear,
    isBridgeDay,
    isEligibleRedDay,
    isEligibleWhiteDay,
    isInWinterWindow,
    isPublicHoliday,
    isRte2026ExcludedDate,
    schoolHolidaysCount,
} from '../frenchCalendar';

describe('frenchCalendar', () => {
    it('formats Europe/Paris date and clock parts accurately across UTC midnight boundary', () => {
        // 2026-12-30 23:30:00 UTC is 2026-12-31 00:30:00 CET in Paris
        const utcLate = new Date('2026-12-30T23:30:00.000Z');
        const paris = getParisTimeParts(utcLate);
        expect(paris.dateStr).toBe('2026-12-31');
        expect(paris.year).toBe(2026);
        expect(paris.month).toBe(12);
        expect(paris.day).toBe(31);
        expect(paris.hour).toBe(0);
        expect(paris.minute).toBe(30);
        expect(formatParisDate(utcLate)).toBe('2026-12-31');
    });

    it('computes Python-compatible weekday (0=Mon..6=Sun) and dayOfYear including leap years', () => {
        // 2026-12-28 is Monday
        expect(getDayOfWeek('2026-12-28')).toBe(0);
        // 2027-01-01 is Friday
        expect(getDayOfWeek('2027-01-01')).toBe(4);
        // 2027-01-02 is Saturday, 2027-01-03 is Sunday
        expect(getDayOfWeek('2027-01-02')).toBe(5);
        expect(getDayOfWeek('2027-01-03')).toBe(6);

        expect(getDayOfYear('2026-01-01')).toBe(1);
        expect(getDayOfYear('2026-12-31')).toBe(365);
        // 2028 is a leap year
        expect(daysInMonth(2028, 2)).toBe(29);
        expect(daysInMonth(2027, 2)).toBe(28);
        expect(getDayOfYear('2028-02-29')).toBe(60);
        expect(getDayOfYear('2028-03-01')).toBe(61);
        expect(getDayOfYear('2028-12-31')).toBe(366);
    });

    it('computes Easter Sunday, Easter Monday, and all French public holidays across 2026-2028', () => {
        expect(easterSunday(2026)).toBe('2026-04-05');
        expect(easterSunday(2027)).toBe('2027-03-28');
        expect(easterSunday(2028)).toBe('2028-04-16');

        const hol2026 = frenchPublicHolidays(2026);
        const hol2027 = frenchPublicHolidays(2027);
        const hol2028 = frenchPublicHolidays(2028);

        expect(hol2026.size).toBe(11);
        expect(hol2027.size).toBe(11);
        expect(hol2028.size).toBe(11);

        // Easter Mondays
        expect(isPublicHoliday('2026-04-06')).toBe(true);
        expect(isPublicHoliday('2027-03-29')).toBe(true); // falls inside March winter window!
        expect(isPublicHoliday('2028-04-17')).toBe(true);

        // Fixed winter public holidays
        for (const yr of [2026, 2027, 2028]) {
            expect(isPublicHoliday(`${yr}-01-01`)).toBe(true);
            expect(isPublicHoliday(`${yr}-11-01`)).toBe(true);
            expect(isPublicHoliday(`${yr}-11-11`)).toBe(true);
            expect(isPublicHoliday(`${yr}-12-25`)).toBe(true);
        }
    });

    it('enforces RTE 2026 eligibility: window, weekends, holidays, and Dec 24 / Dec 31 exclusions', () => {
        // Dec 24 & Dec 31 are weekdays in 2026 and 2027, yet excluded
        expect(getDayOfWeek('2026-12-24')).toBe(3); // Thursday
        expect(getDayOfWeek('2026-12-31')).toBe(3); // Thursday
        expect(isRte2026ExcludedDate('2026-12-24')).toBe(true);
        expect(isRte2026ExcludedDate('2026-12-31')).toBe(true);
        expect(isEligibleRedDay('2026-12-24')).toBe(false);
        expect(isEligibleRedDay('2026-12-31')).toBe(false);
        expect(isEligibleRedDay('2027-12-24')).toBe(false);
        expect(isEligibleRedDay('2027-12-31')).toBe(false);

        // Easter Monday 2027-03-29 is in March but ineligible
        expect(isInWinterWindow('2027-03-29')).toBe(true);
        expect(isEligibleRedDay('2027-03-29')).toBe(false);

        // Normal winter weekdays are eligible
        expect(isEligibleRedDay('2026-12-23')).toBe(true);
        expect(isEligibleRedDay('2026-12-30')).toBe(true);
        expect(isEligibleRedDay('2027-03-30')).toBe(true);
        expect(isEligibleRedDay('2028-02-29')).toBe(true); // Tue Feb 29, 2028

        // Weekends & outside Nov-Mar window
        expect(isEligibleRedDay('2026-12-26')).toBe(false);
        expect(isEligibleRedDay('2026-12-27')).toBe(false);
        expect(isEligibleRedDay('2026-10-30')).toBe(false);
        expect(isEligibleRedDay('2027-04-01')).toBe(false);
    });

    it('computes winter seasons, bridge days, streak cap, and remaining eligible days in month', () => {
        expect(getWinterStartYear('2026-11-01')).toBe(2026);
        expect(getWinterSeason('2026-11-01')).toBe('2026-2027');
        expect(getWinterStartYear('2027-01-15')).toBe(2026);
        expect(getWinterSeason('2027-01-15')).toBe('2026-2027');
        expect(getWinterSeason('2027-12-01')).toBe('2027-2028');

        // 2026-01-01 is Thu -> 2026-01-02 (Fri) is a bridge day
        expect(isBridgeDay('2026-01-02')).toBe(true);
        // 2026-07-14 is Tue -> 2026-07-13 (Mon) is a bridge day
        expect(isBridgeDay('2026-07-13')).toBe(true);
        // 2027-05-06 is Ascension Thu -> 2027-05-07 (Fri) is a bridge day
        expect(isBridgeDay('2027-05-07')).toBe(true);
        // Normal weekday not adjacent to holiday
        expect(isBridgeDay('2026-12-23')).toBe(false);

        expect(canExtendRedStreak(4)).toBe(true);
        expect(canExtendRedStreak(5)).toBe(false);

        // On Dec 29, 2026 (Tue): Dec 29 and Dec 30 are eligible; Dec 31 is excluded -> 2
        expect(countRemainingEligibleDaysInMonth('2026-12-29', true)).toBe(2);
        expect(countRemainingEligibleDaysInMonth('2026-12-29', false)).toBe(1);

        // On Mar 29, 2027 (Easter Mon): Mar 30 (Tue) & Mar 31 (Wed) are eligible -> 2
        expect(countRemainingEligibleDaysInMonth('2027-03-29', true)).toBe(2);
        expect(countRemainingEligibleDaysInMonth('2027-03-30', true)).toBe(2);

        expect(addDaysIso('2028-02-28', 1)).toBe('2028-02-29');
        expect(addDaysIso('2028-02-29', 1)).toBe('2028-03-01');
    });

    it('counts Zone A/B/C school holidays from bundled holidays_fr.json across 2026-2028', () => {
        // Christmas break covers all 3 zones
        expect(schoolHolidaysCount('2026-12-27')).toBe(3);
        expect(schoolHolidaysCount('2027-12-27')).toBe(3);

        // Mid-January is outside all school breaks
        expect(schoolHolidaysCount('2026-01-15')).toBe(0);
        expect(schoolHolidaysCount('2027-01-15')).toBe(0);
        expect(schoolHolidaysCount('2028-01-15')).toBe(0);

        // Mid-February staggered winter breaks: 1..3 zones on holiday
        for (const febDate of ['2026-02-18', '2027-02-18', '2028-02-18']) {
            const count = schoolHolidaysCount(febDate);
            expect(count).toBeGreaterThanOrEqual(1);
            expect(count).toBeLessThanOrEqual(3);
        }
    });

    it('computes White-day eligibility, Tempo day index, and remaining non-Sundays in season', () => {
        // Sundays are ineligible for White days
        expect(isEligibleWhiteDay('2026-09-06')).toBe(false);
        expect(isEligibleWhiteDay('2027-01-17')).toBe(false);

        // Saturdays, non-Sunday public holidays, Dec 24/31, and summer weekdays are eligible
        expect(isEligibleWhiteDay('2027-01-16')).toBe(true); // Saturday
        expect(isEligibleWhiteDay('2026-11-11')).toBe(true); // Armistice (Wed)
        expect(isEligibleWhiteDay('2026-12-25')).toBe(true); // Christmas (Fri)
        expect(isEligibleWhiteDay('2027-01-01')).toBe(true); // New Year (Fri)
        expect(isEligibleWhiteDay('2027-03-29')).toBe(true); // Easter Monday
        expect(isEligibleWhiteDay('2026-12-24')).toBe(true);
        expect(isEligibleWhiteDay('2026-12-31')).toBe(true);
        expect(isEligibleWhiteDay('2027-07-14')).toBe(true);

        // Tempo day index: Sep 1 = 1
        expect(getTempoDayIndex('2026-09-01')).toBe(1);
        expect(getTempoDayIndex('2026-11-15')).toBe(76);
        expect(getTempoDayIndex('2027-08-31')).toBe(365);
        expect(getTempoDayIndex('2028-08-31')).toBe(366); // leap year 2028

        // Remaining non-Sundays through Aug 31
        expect(countRemainingNonSundaysInSeason('2027-08-31', true)).toBe(1);
        expect(countRemainingNonSundaysInSeason('2027-08-31', false)).toBe(0);
        // 2027-08-29 is Sunday; Aug 30 (Mon) and Aug 31 (Tue) are non-Sundays
        expect(countRemainingNonSundaysInSeason('2027-08-29', true)).toBe(2);
        expect(countRemainingNonSundaysInSeason('2027-08-29', false)).toBe(2);
        // 2027-08-28 is Saturday -> Sat + Mon + Tue = 3
        expect(countRemainingNonSundaysInSeason('2027-08-28', true)).toBe(3);
        expect(countRemainingNonSundaysInSeason('2027-08-28', false)).toBe(2);
        // Full 2026-2027 season (365 days, 52 Sundays) -> 313 non-Sundays
        expect(countRemainingNonSundaysInSeason('2026-09-01', true)).toBe(313);
    });
});
