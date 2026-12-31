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

describe('RedDaysWidget (PredicTempo 6-day 3-color UI)', () => {
    beforeEach(() => {
        jest.clearAllMocks();
    });

    it('renders clean loading state without V2 label', async () => {
        let resolveFn!: (bundle: PredictionBundle) => void;
        mockedPredictRedDays.mockReturnValue(
            new Promise<PredictionBundle>((resolve) => {
                resolveFn = resolve;
            })
        );

        let tree!: renderer.ReactTestRenderer;
        act(() => {
            tree = renderer.create(<RedDaysWidget />);
        });

        const loadingText = collectText(tree.root);
        expect(loadingText).toContain('PredicTempo');
        expect(loadingText).toContain('Calcul des prévisions...');
        expect(loadingText).not.toContain('V2');

        await act(async () => {
            resolveFn({
                referenceDate: '2027-01-10',
                todayColor: TempoColor.BLUE,
                tomorrowColor: TempoColor.UNKNOWN,
                seasonRedDaysCount: 10,
                seasonWhiteDaysCount: 20,
                monthRedDaysCount: 4,
                consecutiveRedDays: 0,
                decisionThreshold: 0.2,
                redModerateThreshold: 0.2,
                redHighThreshold: 0.5,
                whiteDecisionThreshold: 0.45,
                predictions: [],
            });
        });
    });

    it('renders Blue/White/Pink/Red predicted cards, confirmed official/Layer 0 checkmarks, and 3-color tap-to-expand bar', async () => {
        const mockBundle: PredictionBundle = {
            referenceDate: '2027-01-11', // Monday
            todayColor: TempoColor.WHITE,
            tomorrowColor: TempoColor.BLUE,
            seasonRedDaysCount: 10,
            seasonWhiteDaysCount: 20,
            monthRedDaysCount: 4,
            consecutiveRedDays: 0,
            decisionThreshold: 0.2,
            redModerateThreshold: 0.2,
            redHighThreshold: 0.5,
            whiteDecisionThreshold: 0.45,
            predictions: [
                {
                    date: '2027-01-12', // Mardi (official BLUE)
                    probabilityBlue: 1.0,
                    probabilityWhite: 0.0,
                    probabilityRed: 0.0,
                    isRedPredicted: false,
                    color: TempoColor.BLUE,
                    predictedPeakMw: 62000,
                    predictedMean6h6hMw: 48000,
                    adjustedThresholdMw: null,
                    whiteThresholdMw: null,
                    isOfficial: true,
                    riskLevel: 'official',
                    badge: 'Officiel',
                    isDeterministicLayer0: true,
                    decisionReason: 'official_known',
                    reasonLabel: 'Couleur officielle RTE',
                },
                {
                    date: '2027-01-13', // Mercredi (predicted White: B 25% / Bl 72% / R 3%)
                    probabilityBlue: 0.25,
                    probabilityWhite: 0.72,
                    probabilityRed: 0.03,
                    isRedPredicted: false,
                    color: TempoColor.WHITE,
                    predictedPeakMw: 64200,
                    predictedMean6h6hMw: 55100,
                    adjustedThresholdMw: null,
                    whiteThresholdMw: 53400,
                    isOfficial: false,
                    riskLevel: 'low',
                    badge: null,
                    isDeterministicLayer0: false,
                    decisionReason: 'monte_carlo',
                    reasonLabel: null,
                },
                {
                    date: '2027-01-14', // Jeudi (predicted Pink after 43/43 Whites: B 70% / Bl 0% / R 30%)
                    probabilityBlue: 0.7,
                    probabilityWhite: 0.0,
                    probabilityRed: 0.3,
                    isRedPredicted: true,
                    color: TempoColor.RED,
                    predictedPeakMw: 68100,
                    predictedMean6h6hMw: 56000,
                    adjustedThresholdMw: 68840,
                    whiteThresholdMw: null,
                    isOfficial: false,
                    riskLevel: 'moderate',
                    badge: null,
                    isDeterministicLayer0: false,
                    decisionReason: 'monte_carlo',
                    reasonLabel: null,
                },
                {
                    date: '2027-01-15', // Vendredi (predicted Red: B 4% / Bl 22% / R 74%)
                    probabilityBlue: 0.04,
                    probabilityWhite: 0.22,
                    probabilityRed: 0.74,
                    isRedPredicted: true,
                    color: TempoColor.RED,
                    predictedPeakMw: 69400,
                    predictedMean6h6hMw: 58200,
                    adjustedThresholdMw: 67800,
                    whiteThresholdMw: 54000,
                    isOfficial: false,
                    riskLevel: 'high',
                    badge: null,
                    isDeterministicLayer0: false,
                    decisionReason: 'monte_carlo',
                    reasonLabel: null,
                },
                {
                    date: '2027-01-17', // Dimanche (deterministic Layer 0 Blue)
                    probabilityBlue: 1.0,
                    probabilityWhite: 0.0,
                    probabilityRed: 0.0,
                    isRedPredicted: false,
                    color: TempoColor.BLUE,
                    predictedPeakMw: 52000,
                    predictedMean6h6hMw: 42000,
                    adjustedThresholdMw: null,
                    whiteThresholdMw: null,
                    isOfficial: false,
                    riskLevel: 'low',
                    badge: null,
                    isDeterministicLayer0: true,
                    decisionReason: 'sunday_blue',
                    reasonLabel: 'Dimanche (toujours bleu)',
                },
            ],
        };
        mockedPredictRedDays.mockResolvedValue(mockBundle);

        let tree!: renderer.ReactTestRenderer;
        await act(async () => {
            tree = renderer.create(<RedDaysWidget />);
        });

        const fullText = collectText(tree.root);
        expect(fullText).toContain('PredicTempo');
        expect(fullText).not.toContain('Les Jours Rouges');
        expect(fullText).not.toContain('V2');

        const cards = [0, 1, 2, 3, 4, 5].map((idx) =>
            tree.root.findByProps({ testID: `day-card-${idx}` })
        );
        expect(cards).toHaveLength(6);

        // checkmark-circle on confirmed days: Aujourd'hui (0), official J+1 (1), Sunday Layer 0 (5)
        for (const idx of [0, 1, 5]) {
            const icon = tree.root.findByProps({ testID: `official-icon-${idx}` });
            expect(icon.props.name).toBe('checkmark-circle');
        }
        for (const idx of [2, 3, 4]) {
            expect(tree.root.findAllByProps({ testID: `official-icon-${idx}` })).toHaveLength(0);
        }

        // Verify 4 clean card states (no legacy #c8f2c2 green)
        const bgColors = cards.map((c) => flattenStyle(c.props.style).backgroundColor);
        expect(bgColors).not.toContain('#c8f2c2');
        expect(bgColors[0]).toBe('#FFFFFF'); // Aujourd'hui WHITE
        expect(bgColors[1]).toBe('#44d3ca'); // J+1 official BLUE
        expect(bgColors[2]).toBe('#FFFFFF'); // J+2 predicted WHITE
        expect(bgColors[3]).toBe('#fde2e4'); // J+3 predicted PINK
        expect(bgColors[4]).toBe('#e53935'); // J+4 predicted RED
        expect(bgColors[5]).toBe('#44d3ca'); // J+5 Sunday Layer 0 BLUE

        // Tap J+2 (predicted White) -> shows 3-color bar + Moy 6h-6h vs threshold
        await act(async () => {
            cards[2].props.onPress();
        });
        expect(tree.root.findByProps({ testID: 'prob-bar-2' })).toBeTruthy();
        expect(collectText(tree.root.findByProps({ testID: 'prob-labels-2' }))).toBe(
            'Bleu 25% · Blanc 72% · Rouge 3%'
        );
        expect(collectText(tree.root.findByProps({ testID: 'day-detail-2' }))).toBe(
            'Moy. 6h-6h : 55,1 GW · Seuil ~53,4 GW'
        );

        // Second tap collapses J+2
        await act(async () => {
            tree.root.findByProps({ testID: 'day-card-2' }).props.onPress();
        });
        expect(tree.root.findAllByProps({ testID: 'prob-bar-2' })).toHaveLength(0);
        expect(tree.root.findAllByProps({ testID: 'day-detail-2' })).toHaveLength(0);

        // Tap J+3 (predicted Pink) -> shows 70/0/30 bar + Peak MW vs threshold
        await act(async () => {
            cards[3].props.onPress();
        });
        expect(collectText(tree.root.findByProps({ testID: 'prob-labels-3' }))).toBe(
            'Bleu 70% · Blanc 0% · Rouge 30%'
        );
        expect(collectText(tree.root.findByProps({ testID: 'day-detail-3' }))).toBe(
            'Pic prévu : 68,1 GW · Seuil ~68,8 GW'
        );

        // Tap J+4 (predicted Red) -> shows 4/22/74 bar + both Peak and Mean vs thresholds
        await act(async () => {
            cards[4].props.onPress();
        });
        expect(collectText(tree.root.findByProps({ testID: 'prob-labels-4' }))).toBe(
            'Bleu 4% · Blanc 22% · Rouge 74%'
        );
        expect(collectText(tree.root.findByProps({ testID: 'day-detail-4' }))).toBe(
            'Pic 69,4 GW/67,8 GW · Moy 58,2 GW/54,0 GW'
        );

        // Tap J+1 (official) -> shows Couleur officielle RTE (no prob bar)
        await act(async () => {
            cards[1].props.onPress();
        });
        expect(tree.root.findAllByProps({ testID: 'prob-bar-1' })).toHaveLength(0);
        expect(collectText(tree.root.findByProps({ testID: 'day-detail-1' }))).toBe(
            'Couleur officielle RTE'
        );

        // Tap J+5 (Sunday Layer 0) -> shows Dimanche (toujours bleu)
        await act(async () => {
            cards[5].props.onPress();
        });
        expect(collectText(tree.root.findByProps({ testID: 'day-detail-5' }))).toBe(
            'Dimanche (toujours bleu)'
        );
    });

    it('renders predicted Blue card and Vidage deterministic White card cleanly', async () => {
        const mockBundle: PredictionBundle = {
            referenceDate: '2027-08-29',
            todayColor: TempoColor.BLUE,
            tomorrowColor: TempoColor.UNKNOWN,
            seasonRedDaysCount: 22,
            seasonWhiteDaysCount: 41,
            monthRedDaysCount: 0,
            consecutiveRedDays: 0,
            decisionThreshold: 0.2,
            redModerateThreshold: 0.2,
            redHighThreshold: 0.5,
            whiteDecisionThreshold: 0.45,
            predictions: [
                {
                    date: '2027-08-30', // Vidage White
                    probabilityBlue: 0.0,
                    probabilityWhite: 1.0,
                    probabilityRed: 0.0,
                    isRedPredicted: false,
                    color: TempoColor.WHITE,
                    predictedPeakMw: 20000,
                    predictedMean6h6hMw: 20000,
                    adjustedThresholdMw: null,
                    whiteThresholdMw: null,
                    isOfficial: false,
                    riskLevel: 'low',
                    badge: null,
                    isDeterministicLayer0: true,
                    decisionReason: 'forced_white_clearing',
                    reasonLabel: 'Apurement forcé de fin de saison',
                },
                {
                    date: '2027-04-14', // Predicted Blue
                    probabilityBlue: 0.85,
                    probabilityWhite: 0.15,
                    probabilityRed: 0.0,
                    isRedPredicted: false,
                    color: TempoColor.BLUE,
                    predictedPeakMw: 50000,
                    predictedMean6h6hMw: 40000,
                    adjustedThresholdMw: null,
                    whiteThresholdMw: 45000,
                    isOfficial: false,
                    riskLevel: 'low',
                    badge: null,
                    isDeterministicLayer0: false,
                    decisionReason: 'monte_carlo',
                    reasonLabel: null,
                },
            ],
        };
        mockedPredictRedDays.mockResolvedValue(mockBundle);

        let tree!: renderer.ReactTestRenderer;
        await act(async () => {
            tree = renderer.create(<RedDaysWidget />);
        });

        const card1 = tree.root.findByProps({ testID: 'day-card-1' });
        const card2 = tree.root.findByProps({ testID: 'day-card-2' });
        expect(flattenStyle(card1.props.style).backgroundColor).toBe('#FFFFFF');
        expect(flattenStyle(card2.props.style).backgroundColor).toBe('#44d3ca');
        expect(tree.root.findByProps({ testID: 'official-icon-1' }).props.name).toBe(
            'checkmark-circle'
        );
        expect(tree.root.findAllByProps({ testID: 'official-icon-2' })).toHaveLength(0);

        await act(async () => {
            card1.props.onPress();
        });
        expect(collectText(tree.root.findByProps({ testID: 'day-detail-1' }))).toBe(
            'Apurement forcé de fin de saison'
        );

        await act(async () => {
            card2.props.onPress();
        });
        expect(collectText(tree.root.findByProps({ testID: 'prob-labels-2' }))).toBe(
            'Bleu 85% · Blanc 15% · Rouge 0%'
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
