import React from 'react';
import renderer, { ReactTestInstance, act } from 'react-test-renderer';
import { PredictionBundle, predictRedDays } from '../../../services/onnxPrediction';
import { TempoColor } from '../../../services/redDaysRetriever';
import RedDaysWidget from '../red_days_prediction';

jest.mock('@expo/vector-icons', () => ({
    Ionicons: 'Ionicons',
}));

jest.mock('../../../services/onnxPrediction', () => ({
    predictRedDays: jest.fn(),
}));

const mockedPredictRedDays = predictRedDays as jest.MockedFunction<typeof predictRedDays>;

function collectText(node: ReactTestInstance): string {
    return node
        .findAll((el) => typeof el.children?.[0] === 'string')
        .map((el) => el.children.filter((c): c is string => typeof c === 'string').join(''))
        .join(' ');
}

function flattenStyle(styleProp: any): Record<string, unknown> {
    if (!styleProp) return {};
    if (typeof styleProp === 'function') {
        return flattenStyle(styleProp({ pressed: false }));
    }
    if (Array.isArray(styleProp)) {
        return Object.assign({}, ...styleProp.map(flattenStyle));
    }
    if (typeof styleProp === 'object') {
        return styleProp;
    }
    return {};
}

describe('RedDaysWidget (6-day V2 traffic-light + rose UI)', () => {
    beforeEach(() => {
        jest.clearAllMocks();
    });

    it('renders 6 days with green/rose/red risk colors, right-aligned checkmark-circle on official days, and tap-to-expand details', async () => {
        const mockBundle: PredictionBundle = {
            referenceDate: '2027-01-10', // Sunday
            todayColor: TempoColor.WHITE,
            tomorrowColor: TempoColor.BLUE,
            seasonRedDaysCount: 10,
            monthRedDaysCount: 4,
            consecutiveRedDays: 0,
            decisionThreshold: 0.2,
            predictions: [
                {
                    date: '2027-01-11', // Lundi (official BLUE)
                    probabilityRed: 0.0,
                    isRedPredicted: false,
                    color: TempoColor.BLUE,
                    predictedPeakMw: 62000,
                    adjustedThresholdMw: null,
                    isOfficial: true,
                    riskLevel: 'official',
                    badge: 'Officiel',
                    isDeterministicLayer0: true,
                    decisionReason: 'official_known',
                    reasonLabel: 'Couleur officielle RTE',
                },
                {
                    date: '2027-01-12', // Mardi (low risk 8.0% -> soft green)
                    probabilityRed: 0.08,
                    isRedPredicted: false,
                    color: TempoColor.BLUE_OR_WHITE,
                    predictedPeakMw: 64200,
                    adjustedThresholdMw: 70460,
                    isOfficial: false,
                    riskLevel: 'low',
                    badge: null,
                    isDeterministicLayer0: false,
                    decisionReason: 'threshold',
                    reasonLabel: null,
                },
                {
                    date: '2027-01-13', // Mercredi (moderate risk 38.0% -> rose)
                    probabilityRed: 0.38,
                    isRedPredicted: true,
                    color: TempoColor.RED,
                    predictedPeakMw: 68100,
                    adjustedThresholdMw: 68840,
                    isOfficial: false,
                    riskLevel: 'moderate',
                    badge: null,
                    isDeterministicLayer0: false,
                    decisionReason: 'threshold',
                    reasonLabel: null,
                },
                {
                    date: '2027-01-14', // Jeudi (high risk 74.0% -> red)
                    probabilityRed: 0.74,
                    isRedPredicted: true,
                    color: TempoColor.RED,
                    predictedPeakMw: 69400,
                    adjustedThresholdMw: 67800,
                    isOfficial: false,
                    riskLevel: 'high',
                    badge: null,
                    isDeterministicLayer0: false,
                    decisionReason: 'threshold',
                    reasonLabel: null,
                },
                {
                    date: '2027-01-16', // Samedi (deterministic Layer 0 -> soft green, no icon, reason on tap)
                    probabilityRed: 0.0,
                    isRedPredicted: false,
                    color: TempoColor.BLUE_OR_WHITE,
                    predictedPeakMw: 58000,
                    adjustedThresholdMw: null,
                    isOfficial: false,
                    riskLevel: 'low',
                    badge: null,
                    isDeterministicLayer0: true,
                    decisionReason: 'ineligible_date',
                    reasonLabel: 'Week-end non éligible',
                },
            ],
        };
        mockedPredictRedDays.mockResolvedValue(mockBundle);

        let tree!: renderer.ReactTestRenderer;
        await act(async () => {
            tree = renderer.create(<RedDaysWidget />);
        });

        const cards = [0, 1, 2, 3, 4, 5].map((idx) =>
            tree.root.findByProps({ testID: `day-card-${idx}` })
        );
        expect(cards).toHaveLength(6);

        // checkmark-circle on confirmed days: official (Aujourd'hui, J+1) and Layer 0 deterministic (J+5 weekend)
        for (const idx of [0, 1, 5]) {
            const icon = tree.root.findByProps({ testID: `official-icon-${idx}` });
            expect(icon.props.name).toBe('checkmark-circle');
        }
        // No icon on model/threshold-driven predictions
        for (const idx of [2, 3, 4]) {
            expect(tree.root.findAllByProps({ testID: `official-icon-${idx}` })).toHaveLength(0);
        }

        // Verify colors:
        // Aujourd'hui official WHITE = #FFFFFF, J+1 official BLUE = #44d3ca
        // J+2 low = soft green #c8f2c2, J+3 moderate = rose #fde2e4, J+4 high = red #e53935, J+5 Layer 0 0% = soft green #c8f2c2
        expect(flattenStyle(cards[0].props.style).backgroundColor).toBe('#FFFFFF');
        expect(flattenStyle(cards[1].props.style).backgroundColor).toBe('#44d3ca');
        expect(flattenStyle(cards[2].props.style).backgroundColor).toBe('#c8f2c2');
        expect(flattenStyle(cards[3].props.style).backgroundColor).toBe('#fde2e4');
        expect(flattenStyle(cards[4].props.style).backgroundColor).toBe('#e53935');
        expect(flattenStyle(cards[5].props.style).backgroundColor).toBe('#c8f2c2');

        // Tap J+2 (low risk, threshold-driven) -> expands to show 8.0% + Pic prévu vs Seuil
        await act(async () => {
            cards[2].props.onPress();
        });
        expect(collectText(tree.root.findByProps({ testID: 'day-card-2' }))).toContain('Mardi · 8.0%');
        expect(collectText(tree.root.findByProps({ testID: 'day-detail-2' }))).toBe(
            'Pic prévu : 64,2 GW · Seuil ~70,5 GW'
        );

        // Second tap collapses J+2
        await act(async () => {
            tree.root.findByProps({ testID: 'day-card-2' }).props.onPress();
        });
        expect(tree.root.findAllByProps({ testID: 'day-detail-2' })).toHaveLength(0);

        // Tap J+4 (high risk) -> expands to show 74.0% + Pic prévu vs Seuil
        await act(async () => {
            tree.root.findByProps({ testID: 'day-card-4' }).props.onPress();
        });
        expect(collectText(tree.root.findByProps({ testID: 'day-card-4' }))).toContain('Jeudi · 74.0%');
        expect(collectText(tree.root.findByProps({ testID: 'day-detail-4' }))).toBe(
            'Pic prévu : 69,4 GW · Seuil ~67,8 GW'
        );

        // Tap J+1 (official) -> shows Couleur officielle RTE (no GW threshold)
        await act(async () => {
            tree.root.findByProps({ testID: 'day-card-1' }).props.onPress();
        });
        expect(collectText(tree.root.findByProps({ testID: 'day-detail-1' }))).toBe(
            'Couleur officielle RTE'
        );

        // Tap J+5 (deterministic Layer 0) -> shows Week-end non éligible (no GW threshold)
        await act(async () => {
            tree.root.findByProps({ testID: 'day-card-5' }).props.onPress();
        });
        expect(collectText(tree.root.findByProps({ testID: 'day-detail-5' }))).toBe(
            'Week-end non éligible'
        );
    });

    it('renders checkmark icon and forced clearing reason on tap for deterministic 100% day', async () => {
        const mockBundle: PredictionBundle = {
            referenceDate: '2026-12-28',
            todayColor: TempoColor.BLUE,
            tomorrowColor: TempoColor.UNKNOWN,
            seasonRedDaysCount: 4,
            monthRedDaysCount: 3,
            consecutiveRedDays: 0,
            decisionThreshold: 0.2,
            predictions: [
                {
                    date: '2026-12-29',
                    probabilityRed: 1.0,
                    isRedPredicted: true,
                    color: TempoColor.RED,
                    predictedPeakMw: 40000,
                    adjustedThresholdMw: null,
                    isOfficial: false,
                    riskLevel: 'high',
                    badge: null,
                    isDeterministicLayer0: true,
                    decisionReason: 'forced_monthly_clearing',
                    reasonLabel: 'Apurement forcé de fin de mois',
                },
            ],
        };
        mockedPredictRedDays.mockResolvedValue(mockBundle);

        let tree!: renderer.ReactTestRenderer;
        await act(async () => {
            tree = renderer.create(<RedDaysWidget />);
        });

        const card1 = tree.root.findByProps({ testID: 'day-card-1' });
        expect(flattenStyle(card1.props.style).backgroundColor).toBe('#e53935');
        expect(tree.root.findByProps({ testID: 'official-icon-1' }).props.name).toBe(
            'checkmark-circle'
        );

        await act(async () => {
            card1.props.onPress();
        });
        expect(collectText(tree.root.findByProps({ testID: 'day-card-1' }))).toContain('Mardi · 100.0%');
        expect(collectText(tree.root.findByProps({ testID: 'day-detail-1' }))).toBe(
            'Apurement forcé de fin de mois'
        );
    });

    it('renders error message gracefully when predictRedDays rejects', async () => {
        mockedPredictRedDays.mockRejectedValue(new Error('Network unavailable'));

        let tree!: renderer.ReactTestRenderer;
        await act(async () => {
            tree = renderer.create(<RedDaysWidget />);
        });

        const errNode = tree.root.findByProps({ testID: 'error-message' });
        expect(collectText(errNode)).toBe('Network unavailable');
    });
});
