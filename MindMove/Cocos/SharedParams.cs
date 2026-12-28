using Android.Hardware.Camera2;
using CocosSharp;
using System;
using System.Security.Cryptography;
using static MindMove.Cocos.GameScene;

namespace MindMove.Cocos
{
    public static class SharedParams
    {
        // Central compile-time switch for Google Play sign-in and leaderboards.
        // Set false and rebuild to exclude their code, packages, UI, and IDs.
        // Reload the project after changing this switch inside Visual Studio.
        // MindMove.csproj translates this declaration into the global LEADERBOARDS symbol.
        public const bool EnableLeaderboards = true;

        //
        // Frequently used values
        //
        public const float OneTwelvth = 1.0f / 12.0f;
        public const float OneNineth = 1.0f / 9.0f;
        public const float OneEigth = 1.0f / 8.0f;
        public const float OneSixth = 1.0f / 6.0f;
        public const float OneFourth = 1.0f / 4.0f;
        public const float OneThird = 1.0f / 3.0f;
        public const float TwoThirds = 2.0f / 3.0f;
        public const float ThreeFourths = 3.0f / 4.0f;
        public const float FourThirds = 4.0f / 3.0f;
        public const float FiveSixth = 5.0f / 6.0f;

        //
        // Pulsate parameters
        //
        public const int PulsatePeriod = 10;

        // For sizing based on screen dimensions
        public const float SizeAdjustRatioThreshold = 2.0f;

        // Standard update distance as percent of sqrt(draw area)
        public const double DefaultDistancePerUpdate = 1.0 / 10.5;
        public const double MinDistancePerUpdate = 1.0 / 11.667;
        public const double MaxDistancePerUpdate = 1.0 / 9.333;
        public const double UpdateDistanceSnapGrid = 1.0 / 11.0;
        public const double MaxUpdateDistanceDelta = 0.05;
        public const double UpdateDistanceAngleDeltaFactor = (1.0 / 6.0);

        //
        // For rank titles
        //
        public static string RankVoid_0 => AppStrings.RankVoid0;
        public static string RankVoid_1 => AppStrings.RankVoid1;
        public static string RankVoid_2 => AppStrings.RankVoid2;
        public static string RankVoid_3 => AppStrings.RankVoid3;
        public static string RankVoid_4 => AppStrings.RankVoid4;
        public static string RankVoid_5 => AppStrings.RankVoid5;
        public static string RankBasic_0 => AppStrings.RankBasic0;
        public static string RankBasic_1 => AppStrings.RankBasic1;
        public static string RankBasic_2 => AppStrings.RankBasic2;
        public static string RankBasic_3 => AppStrings.RankBasic3;
        public static string RankBasic_4 => AppStrings.RankBasic4;
        public static string RankBasic_5 => AppStrings.RankBasic5;

        public const double BaseBestScore = -100;

        public const double RankVoid_0Score = -100;
        public const double RankVoid_1Score = -10;
        public const double RankVoid_2Score = 0;
        public const double RankVoid_3Score = 10;
        public const double RankVoid_4Score = 20;
        public const double RankVoid_5Score = 30;

        public const double RankBasic_0Score = -100;
        public const double RankBasic_1Score = -8;
        public const double RankBasic_2Score = 0;
        public const double RankBasic_3Score = 8;
        public const double RankBasic_4Score = 10;
        public const double RankBasic_5Score = 14;

        public const double RoBMUnlockBaseScore = RankBasic_3Score;
        public const double StormLevel1Score = RankVoid_2Score;
        public const double StormLevel2Score = RankVoid_3Score;
        public const double StormLevel3Score = RankVoid_4Score;
        public const double StormLevel4Score = RankVoid_5Score;

        public const double Continuity_1Score = 0;
        public const double Continuity_2Score = 4;
        public const double Continuity_3Score = 5;
        public const double Continuity_4Score = 7;

        public const double VoidStormUnlock = 0;
        public const double ContinuityUnlock = 10;
        public const double ContinuityLongSeriesUnlock = Continuity_2Score;

        public static string StormLevel0 => AppStrings.StormLevel0;
        public static string StormLevel1 => AppStrings.StormLevel1;
        public static string StormLevel2 => AppStrings.StormLevel2;
        public static string StormLevel3 => AppStrings.StormLevel3;
        public static string StormLevel4 => AppStrings.StormLevel4;

        public static string TargetAnglesRing => AppStrings.TargetAnglesRing;
        public static string LongContinuitySeries => AppStrings.LongContinuitySeries;
        public static string StreamOfContinuity => AppStrings.StreamOfContinuity;
        public static string VoidStorm => AppStrings.VoidStorm;

        public static string Continuity1 => AppStrings.Continuity1;
        public static string Continuity2 => AppStrings.Continuity2;
        public static string Continuity3 => AppStrings.Continuity3;
        public static string Continuity4 => AppStrings.Continuity4;

        public const string StandardBestScore = "BasicHighestScoreV1.xml";
        public const string BestTargetAnglesScore = "BestTargetAnglesScore.xml";
        public const string VoidStormBestScore = "VoidStormBestScoreV1.xml";
        public const string ContinuityBestScore = "ContinuityBestScore.xml";
        public const string ContinuityBestScoreLongSeries = "ContinuityBestScoreLongSeries.xml";

        public static bool IsUnlockedVoidStorm = false;
        public static bool IsUnlockedContinuity = false;
        public static int TotalTitleUnlocks = 0;
        public const int NumTitleUnlocksPerAward = 3;

        public static void UpdateUnlocks()
        {
            double mindStreamBest = MainActivity.GetSavedIntWithDefaultValue((int)SharedParams.BaseBestScore * 100, StandardBestScore) / 100.0;
            double voidStormBest = MainActivity.GetSavedIntWithDefaultValue((int)SharedParams.BaseBestScore * 100, VoidStormBestScore) / 100.0;
            //double ringBest = MainActivity.GetSavedIntWithDefaultValue((int)SharedParams.BaseBestScore * 100, BestTargetAnglesScore) / 100.0;
            //double continuityBest = MainActivity.GetSavedIntWithDefaultValue((int)SharedParams.BaseBestScore * 100, ContinuityBestScore) / 100.0;

            IsUnlockedVoidStorm = mindStreamBest >= VoidStormUnlock;
            IsUnlockedContinuity = mindStreamBest >= ContinuityUnlock || voidStormBest >= ContinuityUnlock;
        }

        public static int GetNumUnlockedColorThemes()
        {
            if (TotalTitleUnlocks >= 11)
            {
                return TotalTitleUnlocks + NumTitleUnlocksPerAward + 1;
            }
            else
            {
                return 3 * ((TotalTitleUnlocks / NumTitleUnlocksPerAward) + 1);
            }
        }

        public static double GetRelativeAngle(double angle1, double angle2)
        {
            double deg1, deg2;
            if (angle2 < angle1) { deg1 = angle2; deg2 = angle1; }
            else { deg1 = angle1; deg2 = angle2; }

            return Math.Min(deg2 - deg1, 360 + (deg1 - deg2));
        }

        static double GetSignedRelativeAngle(double angle, double previousAngle)
        {
            // Shortest signed angles use [-180, 180); the 180-degree branch remains discontinuous.
            double difference = angle - previousAngle;
            if (difference >= 180) { difference -= BaseMoveWeights.CircularRange; }
            else if (difference < -180) { difference += BaseMoveWeights.CircularRange; }
            return difference;
        }

        public static DrawColor GetRandomIdleGlitterColor(ThemeColors themeColors, Random random)
        {
            double weight = random.NextDouble();
            int rnd = random.Next(0, 3);
            if (rnd == 0) { return ThemeColors.AverageColorsWeighted(themeColors.Color1, weight, themeColors.Color2); }
            else if (rnd == 1) { return ThemeColors.AverageColorsWeighted(themeColors.Color1, weight, themeColors.Color3); }
            else { return ThemeColors.AverageColorsWeighted(themeColors.Color2, weight, themeColors.Color3); }
        }

        public static DrawColor GetColorPatternsColor(double angle, ThemeColors themeColors)
        {
            // Make the line color a gradient based on relative angle. 
            if (themeColors.DualColorGradient)
            {
                return ThemeColors.AverageColorsWeighted(themeColors.DistinctColorB, angle, themeColors.DistinctColorA);
            }
            else
            {
                if (angle < 0.5)
                {
                    return ThemeColors.AverageColorsWeighted(themeColors.DistinctColorA, 1.0 - angle * 2, themeColors.MiddleColor);
                }
                else
                {
                    double temp = angle - 0.5;
                    return ThemeColors.AverageColorsWeighted(themeColors.MiddleColor, 1.0 - temp * 2, themeColors.DistinctColorB);
                }
            }
        }

        public static double VirtualizeState(double absState, ref double lastState, ref double lastState2, ref double lastStateVirt, ref double latestRelativeAngle, bool useVirtualization = true)
        {
            double state;
            if (useVirtualization && lastState != StateNotInit && lastState2 != StateNotInit)
            {
                double relativeAngle1 = GetSignedRelativeAngle(absState, lastState);
                double relativeAngle2 = GetSignedRelativeAngle(absState, lastState2);
                double weight1 = Math.Abs(relativeAngle1);
                double weight2 = Math.Abs(relativeAngle2);

                double virtualTurn = 0;
                if (weight1 + weight2 > 0)
                {
                    // Average turn directions circularly so the +/-180-degree branch is continuous.
                    double radians1 = relativeAngle1 * Math.PI / 180.0;
                    double radians2 = relativeAngle2 * Math.PI / 180.0;
                    double weightedX = weight1 * Math.Cos(radians1) + weight2 * Math.Cos(radians2);
                    double weightedY = weight1 * Math.Sin(radians1) + weight2 * Math.Sin(radians2);
                    virtualTurn = Math.Atan2(weightedY, weightedX) * 180.0 / Math.PI;
                }

                double newAngleState = (lastStateVirt + virtualTurn) % BaseMoveWeights.CircularRange;
                if (newAngleState < 0) { newAngleState += BaseMoveWeights.CircularRange; }

                latestRelativeAngle = SharedParams.GetRelativeAngle(newAngleState, lastStateVirt);
                state = newAngleState;
            }
            else
            {
                if (lastState != StateNotInit)
                {
                    latestRelativeAngle = SharedParams.GetRelativeAngle(absState, lastState);
                }
                state = absState;
            }
            lastState2 = lastState;
            lastState = absState;
            lastStateVirt = state;

            return state;
        }
    }
}