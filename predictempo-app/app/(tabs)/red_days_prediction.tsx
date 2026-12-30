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
    probabilityRed: number | null;
    predictedPeakMw: number | null;
    adjustedThresholdMw: number | null;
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

function getTodayProbabilityRed(todayColor: TempoColor): number | null {
    if (todayColor === TempoColor.RED) {
        return 1.0;
    }
    if (todayColor === TempoColor.BLUE || todayColor === TempoColor.WHITE) {
        return 0.0;
    }
    return null;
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
    if (day.riskLevel === 'official') {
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
            return {
                cardStyle: styles.lowRiskSquare,
                textStyle: styles.textLowRisk,
                subtextStyle: styles.subtextLowRisk,
                iconColor: '#14532d',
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
            const todayEntry: DisplayedDay = {
                name: "Aujourd'hui",
                isToday: true,
                isConfirmed: isTodayKnown,
                color: bundle.todayColor,
                riskLevel: 'official',
                probabilityRed: getTodayProbabilityRed(bundle.todayColor),
                predictedPeakMw: null,
                adjustedThresholdMw: null,
                reasonLabel: isTodayKnown ? 'Couleur officielle RTE' : 'Couleur du jour indisponible',
            };

            const forecastEntries: DisplayedDay[] = bundle.predictions.map((pred) => ({
                name: WEEKDAYS_FR[getDayOfWeek(pred.date)],
                isToday: false,
                isConfirmed: pred.isOfficial || pred.isDeterministicLayer0,
                color: pred.color,
                riskLevel: pred.riskLevel,
                probabilityRed: pred.probabilityRed,
                predictedPeakMw:
                    pred.isOfficial || pred.isDeterministicLayer0 ? null : pred.predictedPeakMw,
                adjustedThresholdMw:
                    pred.isOfficial || pred.isDeterministicLayer0 ? null : pred.adjustedThresholdMw,
                reasonLabel: pred.reasonLabel,
            }));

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
            <Text style={styles.header}>Les Jours Rouges</Text>
            <Image source={iconPath} style={styles.topIcon} />

            {loading ? (
                <View style={styles.statusContainer}>
                    <ActivityIndicator size="large" color="#333" testID="loading-indicator" />
                    <Text style={styles.statusText}>Calcul des prévisions V2...</Text>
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

                        const probPercent =
                            day.probabilityRed === null
                                ? '--'
                                : `${(day.probabilityRed * 100).toFixed(1)}%`;

                        let detailLine: string | null = null;
                        if (isExpanded) {
                            if (day.reasonLabel) {
                                detailLine = day.reasonLabel;
                            } else if (day.predictedPeakMw !== null) {
                                detailLine =
                                    day.adjustedThresholdMw !== null
                                        ? `Pic prévu : ${formatGwFr(day.predictedPeakMw)} · Seuil ~${formatGwFr(day.adjustedThresholdMw)}`
                                        : `Pic prévu : ${formatGwFr(day.predictedPeakMw)}`;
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
                                        <Text style={[styles.dayText, textStyle]}>
                                            {isExpanded
                                                ? `${day.name} · ${probPercent}`
                                                : day.name}
                                        </Text>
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
    lowRiskSquare: {
        backgroundColor: '#c8f2c2',
        borderWidth: 1,
        borderColor: '#86d97e',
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
    textLowRisk: {
        color: '#14532d',
    },
    textModerate: {
        color: '#7f1d1d',
    },
    textLight: {
        color: '#FFFFFF',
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
    subtextLowRisk: {
        color: '#166534',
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
