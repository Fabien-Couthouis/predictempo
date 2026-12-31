import {
    FetchRedDayError,
    TempoApiDayRecord,
    TempoColor,
    clearTempoCache,
    deriveTempoSeasonState,
    retrieveTempoSeasonState,
} from '../redDaysRetriever';

function makeJsonResponse(body: unknown, ok = true, status = 200): Response {
    return {
        ok,
        status,
        statusText: ok ? 'OK' : 'Error',
        json: async () => body,
    } as Response;
}

function buildSeasonRecords(redDates: string[], extra: TempoApiDayRecord[] = []): TempoApiDayRecord[] {
    const redSet = new Set(redDates);
    const byDate = new Map<string, TempoApiDayRecord>();

    for (const d of redSet) {
        byDate.set(d, { dateJour: d, codeJour: 3, periode: '2026-2027', libCouleur: 'Rouge' });
    }
    for (const rec of extra) {
        byDate.set(rec.dateJour, rec);
    }
    return Array.from(byDate.values()).sort((a, b) => a.dateJour.localeCompare(b.dateJour));
}

describe('redDaysRetriever', () => {
    const originalFetch = global.fetch;

    beforeEach(() => {
        clearTempoCache();
    });

    afterEach(() => {
        global.fetch = originalFetch;
        jest.restoreAllMocks();
    });

    it('derives seasonRedDaysCount, monthRedDaysCount, and consecutiveRedDays across streak boundaries', () => {
        // 5 consecutive Mon-Fri red days ending Friday 2027-01-15
        const fiveDayStreak = [
            '2026-11-25',
            '2026-12-10',
            '2027-01-11',
            '2027-01-12',
            '2027-01-13',
            '2027-01-14',
            '2027-01-15',
        ];
        const fridayRecords = buildSeasonRecords(fiveDayStreak, [
            { dateJour: '2026-09-15', codeJour: 2 },
            { dateJour: '2026-10-20', codeJour: 2 },
            { dateJour: '2026-12-01', codeJour: 2 },
            { dateJour: '2027-01-16', codeJour: 0 },
        ]);
        const fridayState = deriveTempoSeasonState(fridayRecords, '2027-01-15');
        expect(fridayState.season).toBe('2026-2027');
        expect(fridayState.seasonRedDaysCount).toBe(7);
        expect(fridayState.seasonWhiteDaysCount).toBe(3);
        expect(fridayState.monthRedDaysCount).toBe(5);
        expect(fridayState.consecutiveRedDays).toBe(5);
        expect(fridayState.todayColor).toBe(TempoColor.RED);
        expect(fridayState.tomorrowColor).toBe(TempoColor.UNKNOWN);

        // Published tomorrow WHITE does NOT increment seasonWhiteDaysCount (only through today)
        const tomorrowWhiteRecords = buildSeasonRecords(fiveDayStreak, [
            { dateJour: '2026-09-15', codeJour: 2 },
            { dateJour: '2026-10-20', codeJour: 2 },
            { dateJour: '2027-01-16', codeJour: 2 },
        ]);
        const tomorrowWhiteState = deriveTempoSeasonState(tomorrowWhiteRecords, '2027-01-15');
        expect(tomorrowWhiteState.tomorrowColor).toBe(TempoColor.WHITE);
        expect(tomorrowWhiteState.seasonWhiteDaysCount).toBe(2);

        // Saturday 2027-01-16 (BLUE) breaks consecutive streak back to 0
        const saturdayRecords = buildSeasonRecords(fiveDayStreak, [
            { dateJour: '2027-01-16', codeJour: 1 },
        ]);
        const saturdayState = deriveTempoSeasonState(saturdayRecords, '2027-01-16');
        expect(saturdayState.consecutiveRedDays).toBe(0);
        expect(saturdayState.todayColor).toBe(TempoColor.BLUE);

        // 3-day streak Mon-Wed
        const midWeekState = deriveTempoSeasonState(fridayRecords, '2027-01-13');
        expect(midWeekState.consecutiveRedDays).toBe(3);
        expect(midWeekState.monthRedDaysCount).toBe(3);
    });

    it('invalidates UNKNOWN tomorrow cache across 11:00 CET publication and across midnight Paris', async () => {
        const redDates = ['2026-11-20', '2026-12-10', '2026-12-11', '2026-12-14', '2026-12-15', '2026-12-29'];
        const pre11Records = buildSeasonRecords(redDates, [
            { dateJour: '2026-12-30', codeJour: 1 },
            { dateJour: '2026-12-31', codeJour: 0 },
        ]);
        const post11Records = buildSeasonRecords(redDates, [
            { dateJour: '2026-12-30', codeJour: 1 },
            { dateJour: '2026-12-31', codeJour: 3 },
        ]);

        const fetchMock = jest
            .fn()
            .mockResolvedValueOnce(makeJsonResponse(pre11Records))
            .mockResolvedValueOnce(makeJsonResponse(post11Records))
            .mockResolvedValueOnce(makeJsonResponse(post11Records));
        global.fetch = fetchMock as unknown as typeof fetch;

        // 09:30 CET on 2026-12-30 (08:30 UTC)
        const s1 = await retrieveTempoSeasonState(new Date('2026-12-30T08:30:00.000Z'));
        expect(s1.referenceDate).toBe('2026-12-30');
        expect(s1.tomorrowColor).toBe(TempoColor.UNKNOWN);
        expect(s1.seasonRedDaysCount).toBe(6);
        expect(s1.monthRedDaysCount).toBe(5);
        expect(fetchMock).toHaveBeenCalledTimes(1);

        // 10:00 CET on 2026-12-30 -> cache hit
        const s1Cached = await retrieveTempoSeasonState(new Date('2026-12-30T09:00:00.000Z'));
        expect(s1Cached.tomorrowColor).toBe(TempoColor.UNKNOWN);
        expect(fetchMock).toHaveBeenCalledTimes(1);

        // 11:15 CET on 2026-12-30 -> crosses 11:00 CET publication window, must refetch!
        const s2 = await retrieveTempoSeasonState(new Date('2026-12-30T10:15:00.000Z'));
        expect(s2.tomorrowColor).toBe(TempoColor.RED);
        // seasonRedDaysCount still counts only through today (not tomorrow)
        expect(s2.seasonRedDaysCount).toBe(6);
        expect(fetchMock).toHaveBeenCalledTimes(2);

        // 00:30 CET on 2026-12-31 (23:30 UTC on 2026-12-30) -> new Paris calendar day, must refetch!
        const s3 = await retrieveTempoSeasonState(new Date('2026-12-30T23:30:00.000Z'));
        expect(s3.referenceDate).toBe('2026-12-31');
        expect(s3.todayColor).toBe(TempoColor.RED);
        expect(s3.seasonRedDaysCount).toBe(7);
        expect(fetchMock).toHaveBeenCalledTimes(3);
    });

    it('falls back to /api/stats + /today + /tomorrow when primary /api/joursTempo fails', async () => {
        const fetchMock = jest
            .fn()
            .mockResolvedValueOnce(makeJsonResponse({}, false, 503))
            .mockImplementation(async (url: string) => {
                if (url.includes('/api/stats')) {
                    return makeJsonResponse({
                        joursRougesConsommes: 11,
                        joursRougesRestants: 11,
                        joursBlancsConsommes: 19,
                        joursBlancsRestants: 24,
                    });
                }
                if (url.includes('/jourTempo/today')) {
                    return makeJsonResponse({ codeJour: 3 });
                }
                if (url.includes('/jourTempo/tomorrow')) {
                    return makeJsonResponse({ codeJour: 2 });
                }
                return makeJsonResponse({}, false, 404);
            });
        global.fetch = fetchMock as unknown as typeof fetch;

        const state = await retrieveTempoSeasonState(new Date('2027-01-12T12:00:00.000Z'));
        expect(state.seasonRedDaysCount).toBe(11);
        expect(state.seasonWhiteDaysCount).toBe(19);
        expect(state.todayColor).toBe(TempoColor.RED);
        expect(state.tomorrowColor).toBe(TempoColor.WHITE);
        expect(state.consecutiveRedDays).toBe(1);

        // Fallback with only joursBlancsRestants (clamped to 0..43)
        clearTempoCache();
        global.fetch = jest
            .fn()
            .mockResolvedValueOnce(makeJsonResponse({}, false, 503))
            .mockImplementation(async (url: string) => {
                if (url.includes('/api/stats')) {
                    return makeJsonResponse({
                        joursRougesRestants: 10,
                        joursBlancsRestants: 13,
                    });
                }
                if (url.includes('/jourTempo/today')) {
                    return makeJsonResponse({ codeJour: 1 });
                }
                if (url.includes('/jourTempo/tomorrow')) {
                    return makeJsonResponse({ codeJour: 0 });
                }
                return makeJsonResponse({}, false, 404);
            }) as unknown as typeof fetch;
        const stateRestants = await retrieveTempoSeasonState(new Date('2027-01-12T12:00:00.000Z'));
        expect(stateRestants.seasonRedDaysCount).toBe(12);
        expect(stateRestants.seasonWhiteDaysCount).toBe(30);
    });

    it('does not cache transient HTTP failures so subsequent retries succeed', async () => {
        const okRecords = buildSeasonRecords(['2026-12-10'], [
            { dateJour: '2026-12-11', codeJour: 1 },
            { dateJour: '2026-12-12', codeJour: 0 },
        ]);

        const fetchMock = jest
            .fn()
            .mockRejectedValueOnce(new Error('Network timeout'))
            .mockResolvedValueOnce(makeJsonResponse({}, false, 500))
            .mockResolvedValueOnce(makeJsonResponse({}, false, 500))
            .mockResolvedValueOnce(makeJsonResponse({}, false, 500))
            .mockResolvedValueOnce(makeJsonResponse(okRecords));
        global.fetch = fetchMock as unknown as typeof fetch;

        const now = new Date('2026-12-11T10:00:00.000Z');
        await expect(retrieveTempoSeasonState(now)).rejects.toThrow(FetchRedDayError);

        // Retry must perform a fresh fetch and succeed
        const state = await retrieveTempoSeasonState(now);
        expect(state.seasonRedDaysCount).toBe(1);
        expect(state.todayColor).toBe(TempoColor.BLUE);
        expect(fetchMock).toHaveBeenCalledTimes(5);
    });
});
