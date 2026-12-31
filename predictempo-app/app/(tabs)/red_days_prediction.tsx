import { Ionicons } from '@expo/vector-icons';
import React, { useCallback, useEffect, useState } from 'react';
import {
    ActivityIndicator,
    Image,
    Pressable,
    ScrollView,
    StyleSheet,
    Text,
    View,
    useColorScheme,
} from 'react-native';
import { getDayOfWeek } from '../../services/frenchCalendar';
import { RiskLevel, predictRedDays } from '../../services/onnxPrediction';
import { TempoColor } from '../../services/redDaysRetriever';

type DisplayedDay = {
    name: string;
    isToday: boolean;
    isConfirmed: boolean; // official RTE color OR fixed by a deterministic Layer 0 rule
    color: TempoColor;
    riskLevel: RiskLevel;
    probabilityBlue: number | null;
    probabilityWhite: number | null;
    probabilityRed: number | null;
    predictedPeakMw: number | null;
    predictedMean6h6hMw: number | null;
    adjustedThresholdMw: number | null;
    whiteThresholdMw: number | null;
    reasonLabel: string | null;
};

const WEEKDAYS_FR = [
    'Lundi',
    'Mardi',
    'Mercredi',
    'Jeudi',
    'Vendredi',
    'Samedi',
    'Dimanche',
] as const;

function getTodayProbabilities(todayColor: TempoColor): {
    blue: number | null;
    white: number | null;
    red: number | null;
} {
    switch (todayColor) {
        case TempoColor.BLUE:
            return { blue: 1.0, white: 0.0, red: 0.0 };
        case TempoColor.WHITE:
            return { blue: 0.0, white: 1.0, red: 0.0 };
        case TempoColor.RED:
            return { blue: 0.0, white: 0.0, red: 1.0 };
        default:
            return { blue: null, white: null, red: null };
    }
}

function roundPercentagesTo100(pBlue: number, pWhite: number, pRed: number): [number, number, number] {
    const raw = [pBlue * 100, pWhite * 100, pRed * 100];
    const floors = raw.map((v) => Math.floor(v));
    let remainder = 100 - (floors[0] + floors[1] + floors[2]);
    const order = [0, 1, 2].sort((a, b) => (raw[b] - floors[b]) - (raw[a] - floors[a]));
    let idx = 0;
    while (remainder > 0 && idx < 3) {
        floors[order[idx]] += 1;
        remainder -= 1;
        idx += 1;
    }
    return [floors[0], floors[1], floors[2]];
}

function formatGwFr(mw: number): string {
    return `${(mw / 1000).toFixed(1).replace('.', ',')} GW`;
}

type CardAppearance = {
    cardStyle: object;
    textStyle: object;
    subtextStyle: object;
    iconColor: string;
};

function getCardAppearance(day: DisplayedDay): CardAppearance {
    if (day.isConfirmed) {
        switch (day.color) {
            case TempoColor.RED:
                return {
                    cardStyle: styles.highRiskSquare,
                    textStyle: styles.textLight,
                    subtextStyle: styles.subtextLight,
                    iconColor: '#FFFFFF',
                };
            case TempoColor.BLUE:
                return {
                    cardStyle: styles.blueDaySquare,
                    textStyle: styles.textOfficialDark,
                    subtextStyle: styles.subtextDark,
                    iconColor: '#0f172a',
                };
            default:
                return {
                    cardStyle: styles.officialWhiteSquare,
                    textStyle: styles.textOfficialDark,
                    subtextStyle: styles.subtextDark,
                    iconColor: '#2563eb',
                };
        }
    }

    if (day.isToday) {
        return {
            cardStyle: styles.officialWhiteSquare,
            textStyle: styles.textOfficialDark,
            subtextStyle: styles.subtextDark,
            iconColor: '#2563eb',
        };
    }

    switch (day.riskLevel) {
        case 'high':
            return {
                cardStyle: styles.highRiskSquare,
                textStyle: styles.textLight,
                subtextStyle: styles.subtextLight,
                iconColor: '#FFFFFF',
            };
        case 'moderate':
            return {
                cardStyle: styles.moderateRiskSquare,
                textStyle: styles.textModerate,
                subtextStyle: styles.subtextModerate,
                iconColor: '#7f1d1d',
            };
        default:
            if (day.color === TempoColor.WHITE) {
                return {
                    cardStyle: styles.officialWhiteSquare,
                    textStyle: styles.textOfficialDark,
                    subtextStyle: styles.subtextDark,
                    iconColor: '#2563eb',
                };
            }
            return {
                cardStyle: styles.blueDaySquare,
                textStyle: styles.textOfficialDark,
                subtextStyle: styles.subtextDark,
                iconColor: '#0f172a',
            };
    }
}

const RedDaysWidget = () => {
    const [days, setDays] = useState<DisplayedDay[]>([]);
    const [loading, setLoading] = useState<boolean>(true);
    const [errorMessage, setErrorMessage] = useState<string | null>(null);
    const [expandedIndex, setExpandedIndex] = useState<number | null>(null);
    const colorScheme = useColorScheme();

    const loadPredictions = useCallback(async () => {
        setLoading(true);
        setErrorMessage(null);
        setExpandedIndex(null);
        try {
            const bundle = await predictRedDays();
            const isTodayKnown = bundle.todayColor !== TempoColor.UNKNOWN;
            const todayProbs = getTodayProbabilities(bundle.todayColor);
            const todayEntry: DisplayedDay = {
                name: "Aujourd'hui",
                isToday: true,
                isConfirmed: isTodayKnown,
                color: bundle.todayColor,
                riskLevel: 'official',
                probabilityBlue: todayProbs.blue,
                probabilityWhite: todayProbs.white,
                probabilityRed: todayProbs.red,
                predictedPeakMw: null,
                predictedMean6h6hMw: null,
                adjustedThresholdMw: null,
                whiteThresholdMw: null,
                reasonLabel: isTodayKnown
                    ? 'Couleur officielle RTE'
                    : 'Couleur du jour indisponible',
            };

            const forecastEntries: DisplayedDay[] = bundle.predictions.map((pred) => {
                const isCertain = pred.isOfficial || pred.isDeterministicLayer0;
                return {
                    name: WEEKDAYS_FR[getDayOfWeek(pred.date)],
                    isToday: false,
                    isConfirmed: isCertain,
                    color: pred.color,
                    riskLevel: pred.riskLevel,
                    probabilityBlue: pred.probabilityBlue,
                    probabilityWhite: pred.probabilityWhite,
                    probabilityRed: pred.probabilityRed,
                    predictedPeakMw: isCertain ? null : pred.predictedPeakMw,
                    predictedMean6h6hMw: isCertain ? null : pred.predictedMean6h6hMw,
                    adjustedThresholdMw: isCertain ? null : pred.adjustedThresholdMw,
                    whiteThresholdMw: isCertain ? null : pred.whiteThresholdMw,
                    reasonLabel: pred.reasonLabel,
                };
            });

            setDays([todayEntry, ...forecastEntries]);
        } catch (error) {
            const message =
                error instanceof Error
                    ? error.message
                    : 'Impossible de charger les prévisions Tempo.';
            setErrorMessage(message);
        } finally {
            setLoading(false);
        }
    }, []);

    useEffect(() => {
        loadPredictions();
    }, [loadPredictions]);

    const iconPath = require('../../assets/images/predictempo_icon_black.png');
    const separatorStyle =
        colorScheme === 'dark' ? styles.separatorLineDark : styles.separatorLineLight;

    return (
        <ScrollView
            style={styles.scrollView}
            contentContainerStyle={styles.container}
            bounces={false}
        >
            <Text style={styles.header}>PredicTempo</Text>
            <Image source={iconPath} style={styles.topIcon} />

            {loading ? (
                <View style={styles.statusContainer}>
                    <ActivityIndicator size="large" color="#333" testID="loading-indicator" />
                    <Text style={styles.statusText}>Calcul des prévisions...</Text>
                </View>
            ) : errorMessage ? (
                <View style={styles.statusContainer}>
                    <Text style={styles.errorText} testID="error-message">
                        {errorMessage}
                    </Text>
                    <Pressable style={styles.retryButton} onPress={loadPredictions}>
                        <Text style={styles.retryButtonText}>Réessayer</Text>
                    </Pressable>
                </View>
            ) : (
                <View style={styles.daysContainer}>
                    {days.map((day, index) => {
                        const isExpanded = expandedIndex === index;
                        const { cardStyle, textStyle, subtextStyle, iconColor } =
                            getCardAppearance(day);

                        const showProbBar =
                            isExpanded &&
                            !day.isConfirmed &&
                            day.probabilityBlue !== null &&
                            day.probabilityWhite !== null &&
                            day.probabilityRed !== null;

                        const [pctBlue, pctWhite, pctRed] = showProbBar
                            ? roundPercentagesTo100(
                                  day.probabilityBlue!,
                                  day.probabilityWhite!,
                                  day.probabilityRed!
                              )
                            : [0, 0, 0];

                        let detailLine: string | null = null;
                        if (isExpanded) {
                            if (day.reasonLabel) {
                                detailLine = day.reasonLabel;
                            } else if (
                                day.predictedPeakMw !== null &&
                                day.adjustedThresholdMw !== null &&
                                day.predictedMean6h6hMw !== null &&
                                day.whiteThresholdMw !== null
                            ) {
                                detailLine = `Pic ${formatGwFr(day.predictedPeakMw)}/${formatGwFr(day.adjustedThresholdMw)} · Moy ${formatGwFr(day.predictedMean6h6hMw)}/${formatGwFr(day.whiteThresholdMw)}`;
                            } else if (
                                day.predictedPeakMw !== null &&
                                day.adjustedThresholdMw !== null
                            ) {
                                detailLine = `Pic prévu : ${formatGwFr(day.predictedPeakMw)} · Seuil ~${formatGwFr(day.adjustedThresholdMw)}`;
                            } else if (
                                day.predictedMean6h6hMw !== null &&
                                day.whiteThresholdMw !== null
                            ) {
                                detailLine = `Moy. 6h-6h : ${formatGwFr(day.predictedMean6h6hMw)} · Seuil ~${formatGwFr(day.whiteThresholdMw)}`;
                            } else if (day.predictedMean6h6hMw !== null) {
                                detailLine = `Moy. 6h-6h : ${formatGwFr(day.predictedMean6h6hMw)}`;
                            }
                        }

                        return (
                            <View key={`${day.name}-${index}`} style={styles.dayWrapper}>
                                <Pressable
                                    testID={`day-card-${index}`}
                                    accessibilityRole="button"
                                    accessibilityState={{ expanded: isExpanded }}
                                    onPress={() =>
                                        setExpandedIndex((prev) => (prev === index ? null : index))
                                    }
                                    style={({ pressed }) => [
                                        styles.daySquareBase,
                                        cardStyle,
                                        pressed && styles.daySquarePressed,
                                    ]}
                                >
                                    <View style={styles.cardHeaderRow}>
                                        <Text style={[styles.dayText, textStyle]}>{day.name}</Text>
                                        {day.isConfirmed && (
                                            <Ionicons
                                                name="checkmark-circle"
                                                size={18}
                                                color={iconColor}
                                                style={styles.officialIcon}
                                                testID={`official-icon-${index}`}
                                                accessibilityLabel={day.reasonLabel ?? 'Résultat certain'}
                                            />
                                        )}
                                    </View>

                                    {showProbBar && (
                                        <View style={styles.probSection}>
                                            <View
                                                testID={`prob-bar-${index}`}
                                                style={styles.probBarContainer}
                                            >
                                                {pctBlue > 0 && (
                                                    <View
                                                        style={[
                                                            styles.probSegmentBlue,
                                                            { flex: pctBlue },
                                                        ]}
                                                    />
                                                )}
                                                {pctWhite > 0 && (
                                                    <View
                                                        style={[
                                                            styles.probSegmentWhite,
                                                            { flex: pctWhite },
                                                        ]}
                                                    />
                                                )}
                                                {pctRed > 0 && (
                                                    <View
                                                        style={[
                                                            styles.probSegmentRed,
                                                            { flex: pctRed },
                                                        ]}
                                                    />
                                                )}
                                            </View>
                                            <Text
                                                testID={`prob-labels-${index}`}
                                                style={[styles.probLabelText, subtextStyle]}
                                            >
                                                {`Bleu ${pctBlue}% · Blanc ${pctWhite}% · Rouge ${pctRed}%`}
                                            </Text>
                                        </View>
                                    )}

                                    {isExpanded && detailLine && (
                                        <Text
                                            testID={`day-detail-${index}`}
                                            style={[styles.detailText, subtextStyle]}
                                        >
                                            {detailLine}
                                        </Text>
                                    )}
                                </Pressable>

                                {index < days.length - 1 && (
                                    <View style={[styles.separatorLineBase, separatorStyle]} />
                                )}
                            </View>
                        );
                    })}
                </View>
            )}

            <Image source={iconPath} style={styles.bottomIcon} />
        </ScrollView>
    );
};

const styles = StyleSheet.create({
    scrollView: {
        flex: 1,
        backgroundColor: '#f2f2f2',
    },
    container: {
        flexGrow: 1,
        justifyContent: 'center',
        alignItems: 'center',
        backgroundColor: '#f2f2f2',
        paddingVertical: 20,
        paddingHorizontal: 16,
    },
    header: {
        fontSize: 22,
        fontWeight: 'bold',
        marginBottom: 12,
        color: '#333',
    },
    daysContainer: {
        flexDirection: 'column',
        alignItems: 'center',
        width: '100%',
    },
    dayWrapper: {
        alignItems: 'center',
        width: '100%',
    },
    daySquareBase: {
        paddingVertical: 10,
        paddingHorizontal: 16,
        alignItems: 'center',
        justifyContent: 'center',
        marginBottom: 4,
        minHeight: 54,
        width: 296,
        maxWidth: '92%',
        borderRadius: 10,
        shadowColor: 'black',
        shadowOffset: { width: 0, height: 2 },
        shadowOpacity: 0.08,
        shadowRadius: 4,
        elevation: 2,
    },
    daySquarePressed: {
        opacity: 0.85,
    },
    cardHeaderRow: {
        width: '100%',
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        paddingHorizontal: 24,
    },
    officialIcon: {
        position: 'absolute',
        right: 0,
    },
    officialWhiteSquare: {
        backgroundColor: '#FFFFFF',
        borderWidth: 1,
        borderColor: '#d8dde6',
    },
    moderateRiskSquare: {
        backgroundColor: '#fde2e4',
        borderWidth: 1,
        borderColor: '#f08c8c',
    },
    highRiskSquare: {
        backgroundColor: '#e53935',
    },
    blueDaySquare: {
        backgroundColor: '#44d3ca',
    },
    separatorLineBase: {
        width: 120,
        height: 1.5,
        marginTop: 4,
        marginBottom: 6,
    },
    separatorLineDark: {
        backgroundColor: '#888',
    },
    separatorLineLight: {
        backgroundColor: 'black',
    },
    dayText: {
        fontSize: 17,
        fontWeight: 'bold',
        textAlign: 'center',
    },
    textOfficialDark: {
        color: '#0f172a',
    },
    textModerate: {
        color: '#7f1d1d',
    },
    textLight: {
        color: '#FFFFFF',
    },
    probSection: {
        width: '100%',
        marginTop: 6,
        alignItems: 'center',
    },
    probBarContainer: {
        width: '100%',
        height: 8,
        borderRadius: 4,
        overflow: 'hidden',
        flexDirection: 'row',
        borderWidth: 1,
        borderColor: '#cbd5e1',
        backgroundColor: '#e2e8f0',
    },
    probSegmentBlue: {
        height: '100%',
        backgroundColor: '#2563eb',
    },
    probSegmentWhite: {
        height: '100%',
        backgroundColor: '#FFFFFF',
    },
    probSegmentRed: {
        height: '100%',
        backgroundColor: '#dc2626',
    },
    probLabelText: {
        marginTop: 4,
        fontSize: 11,
        fontWeight: '700',
        textAlign: 'center',
    },
    detailText: {
        marginTop: 4,
        fontSize: 12,
        fontWeight: '600',
        textAlign: 'center',
    },
    subtextDark: {
        color: '#4b5563',
    },
    subtextModerate: {
        color: '#991b1b',
    },
    subtextLight: {
        color: '#fee2e2',
    },
    topIcon: {
        width: 130,
        height: 42,
        marginBottom: 16,
    },
    bottomIcon: {
        width: 130,
        height: 42,
        marginTop: 16,
        transform: [{ rotate: '180deg' }],
    },
    statusContainer: {
        alignItems: 'center',
        justifyContent: 'center',
        paddingVertical: 32,
        paddingHorizontal: 16,
    },
    statusText: {
        marginTop: 12,
        fontSize: 15,
        color: '#444',
    },
    errorText: {
        fontSize: 15,
        color: '#b00020',
        textAlign: 'center',
        marginBottom: 14,
    },
    retryButton: {
        backgroundColor: '#333',
        paddingHorizontal: 20,
        paddingVertical: 10,
        borderRadius: 8,
    },
    retryButtonText: {
        color: '#fff',
        fontWeight: 'bold',
        fontSize: 15,
    },
});

export default RedDaysWidget;
