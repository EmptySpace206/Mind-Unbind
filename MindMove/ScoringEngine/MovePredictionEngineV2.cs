using System;
using System.Collections.Generic;

namespace MindMove
{
    /// <summary>
    /// Averages twelve independent six-state predictors, with grids rotated in 5-degree steps.
    /// Each model retains the original engine's interpolation, transition updates and score scaling.
    /// </summary>
    public sealed class MovePredictionEngineV2
    {
        public const int ModelCount = 12;
        public const int StateCount = 6;
        // A six-state grid repeats every 60 degrees. Sample twelve distinct orientations
        // within that interval: 0, 5, 10, ..., 55 degrees.
        public const double ModelOffsetDegrees = 360.0 / StateCount / ModelCount;
        const double CircularRange = 360.0;
        const int PredictionSize = ModelCount * StateCount;

        readonly Model[] models = new Model[ModelCount];
        readonly List<double> degreesHistory;
        readonly double scoreScaler;
        readonly double scoreScalerMiddle;
        public readonly int historyDepth;

        public MovePredictionEngineV2(int historyDepthCount)
        {
            if (historyDepthCount < 2)
            {
                throw new ArgumentOutOfRangeException(nameof(historyDepthCount), "History depth must be at least two moves.");
            }

            historyDepth = historyDepthCount;
            degreesHistory = new List<double>(historyDepthCount);
            scoreScaler = 1.0 / Math.Log(historyDepth);
            scoreScalerMiddle = Math.Pow(historyDepth / 2.0, scoreScaler);
            for (int i = 0; i < ModelCount; i++)
            {
                models[i] = new Model(historyDepthCount);
            }
        }

        static double LocalDegrees(double degrees, int modelIndex)
        {
            // Subtract the grid rotation so each model can operate in its own local frame.
            double local = (degrees - modelIndex * ModelOffsetDegrees) % CircularRange;
            return local < 0 ? local + CircularRange : local;
        }

        public void RecordMoveAndGetPredicted(double degrees, out Move predicted)
        {
            ValidateDegrees(degrees);
            // Keep each model's prediction separate. Averaging state vectors before scoring
            // would change the normalization and would not average the individual scores.
            predicted = new Move(PredictionSize);
            for (int i = 0; i < ModelCount; i++)
            {
                models[i].Record(LocalDegrees(degrees, i), predicted.states, i * StateCount);
            }
            RememberDegrees(degrees);
        }

        public void RecordMove(double degrees)
        {
            ValidateDegrees(degrees);
            // Continuity seeds update all transition weights without constructing predictions.
            for (int i = 0; i < ModelCount; i++)
            {
                models[i].Record(LocalDegrees(degrees, i), null, 0);
            }
            RememberDegrees(degrees);
        }

        void RememberDegrees(double degrees)
        {
            degreesHistory.Add(degrees);
            if (degreesHistory.Count > historyDepth)
            {
                degreesHistory.RemoveAt(0);
            }
        }

        static void ValidateDegrees(double degrees)
        {
            if (double.IsNaN(degrees) || double.IsInfinity(degrees))
            {
                throw new ArgumentOutOfRangeException(nameof(degrees));
            }
        }

        public double GetScoringWeight(double degrees, Move predicted, out double posAdd, out double negAdd)
        {
            ValidateDegrees(degrees);
            if (predicted.states == null || predicted.states.Length != PredictionSize)
            {
                throw new ArgumentException("Prediction must come from MovePredictionEngineV2.", nameof(predicted));
            }

            double score = 0;
            posAdd = negAdd = 0;
            for (int i = 0; i < ModelCount; i++)
            {
                score += Model.Score(LocalDegrees(degrees, i), predicted.states, i * StateCount,
                    out double positive, out double negative);
                posAdd += positive;
                negAdd += negative;
            }

            double scaler = Math.Pow(degreesHistory.Count, scoreScaler);
            // GameScene accumulates these two components to calculate its final score,
            // so average both components as well as the per-move feedback score.
            posAdd *= scaler / ModelCount;
            negAdd *= scaler / ModelCount;
            return score / ModelCount * scaler / scoreScalerMiddle;
        }

        public List<double> GetDegreesHistory() => degreesHistory;

        public List<double> ExamineDirectionalScores(int granularityDegrees = 120)
        {
            if (granularityDegrees <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(granularityDegrees));
            }

            var prediction = new double[PredictionSize];
            bool hasPrediction = false;
            for (int i = 0; i < ModelCount; i++)
            {
                models[i].Predict(prediction, i * StateCount);
            }
            foreach (double value in prediction)
            {
                if (value != 0) { hasPrediction = true; break; }
            }
            if (!hasPrediction) { return null; }

            var scores = new List<double>(granularityDegrees);
            for (int direction = 0; direction < granularityDegrees; direction++)
            {
                double degrees = direction * CircularRange / granularityDegrees;
                double score = 0;
                for (int i = 0; i < ModelCount; i++)
                {
                    score += Model.Score(LocalDegrees(degrees, i), prediction, i * StateCount, out _, out _);
                }
                // Like the original engine, directional examination returns unscaled feedback.
                scores.Add(score / ModelCount);
            }
            return scores;
        }

        public List<double> GetContributingWeights(List<int> movesOfInterest)
        {
            // Reconstruct contributions on demand; keep this expensive analysis out of drawing.
            var wanted = movesOfInterest == null ? null : new HashSet<int>(movesOfInterest);
            var totals = new double[historyDepth];
            double scaler = Math.Pow(degreesHistory.Count, scoreScaler) / scoreScalerMiddle;
            for (int modelIndex = 0; modelIndex < ModelCount; modelIndex++)
            {
                var replay = new Model(historyDepth);
                var contribution = new double[StateCount];
                for (int moveIndex = 0; moveIndex < degreesHistory.Count; moveIndex++)
                {
                    double local = LocalDegrees(degreesHistory[moveIndex], modelIndex);
                    if (wanted == null || wanted.Contains(moveIndex))
                    {
                        for (int lag = 0; lag < replay.Count; lag++)
                        {
                            Array.Clear(contribution, 0, contribution.Length);
                            replay.PredictLag(lag, contribution, 0);
                            int sourceIndex = moveIndex - 1 - lag;
                            totals[sourceIndex] += Model.Score(local, contribution, 0, out _, out _) * scaler / ModelCount;
                        }
                    }
                    replay.Record(local, null, 0);
                }
            }
            return new List<double>(totals);
        }

        /// <summary>The original predictor calculations on a six-state circular grid.</summary>
        sealed class Model
        {
            static readonly double[][] baseWeights = CreateBaseWeights();
            static readonly double sumMoveWeights = SumAbsolute(baseWeights[0]);
            readonly List<double[]> history;
            readonly double[][][] weights;
            readonly int depth;
            public int Count => history.Count;

            public Model(int historyDepth)
            {
                depth = historyDepth;
                history = new List<double[]>(depth);
                weights = new double[depth][][];
                for (int d = 0; d < depth; d++)
                {
                    weights[d] = new double[StateCount][];
                    for (int i = 0; i < StateCount; i++)
                    {
                        weights[d][i] = new double[StateCount];
                    }
                }
            }

            static double[][] CreateBaseWeights()
            {
                var result = new double[StateCount][];
                for (int t = 0; t < StateCount; t++)
                {
                    result[t] = new double[StateCount];
                    for (int j = 0; j <= StateCount / 2; j++)
                    {
                        double weight = 1 - 4.0 / StateCount * j;
                        result[t][(t + j) % StateCount] = weight;
                        result[t][(t - j + StateCount) % StateCount] = weight;
                    }
                }
                return result;
            }

            static double SumAbsolute(double[] values)
            {
                double sum = 0;
                foreach (double value in values) { sum += Math.Abs(value); }
                return sum;
            }

            static int Target(double degrees, out double firstWeight, out double secondWeight)
            {
                double position = StateCount * (degrees / CircularRange);
                int target = (int)Math.Floor(position);
                secondWeight = position - target;
                firstWeight = 1 - secondWeight;
                return target;
            }

            static double[] GetMove(double degrees)
            {
                int target = Target(degrees, out double first, out double second);
                var move = new double[StateCount];
                var basis = baseWeights[target];
                for (int j = 1; j <= StateCount; j++)
                {
                    int index = (target + j) % StateCount;
                    int previous = (target + j - 1) % StateCount;
                    move[index] = basis[index] * first + basis[previous] * second;
                }
                return move;
            }

            public void Record(double degrees, double[] prediction, int offset)
            {
                var move = GetMove(degrees);
                for (int d = 0; d < history.Count; d++)
                {
                    var past = history[d];
                    var reverse = history[history.Count - 1 - d];
                    for (int i = 0; i < StateCount; i++)
                    {
                        var row = weights[d][i];
                        double state = move[i];
                        for (int j = 0; j < StateCount; j++)
                        {
                            // Predict with the previous weights, then learn from this move.
                            if (prediction != null) { prediction[offset + i] += past[j] * row[j]; }
                            row[j] += state * past[j] + state * reverse[j];
                        }
                    }
                }
                history.Insert(0, move);
                if (history.Count > depth) { history.RemoveAt(history.Count - 1); }
            }

            public void Predict(double[] prediction, int offset)
            {
                for (int lag = 0; lag < history.Count; lag++) { PredictLag(lag, prediction, offset); }
            }

            public void PredictLag(int lag, double[] prediction, int offset)
            {
                var past = history[lag];
                for (int i = 0; i < StateCount; i++)
                {
                    var row = weights[lag][i];
                    for (int j = 0; j < StateCount; j++) { prediction[offset + i] += past[j] * row[j]; }
                }
            }

            public static double Score(double degrees, double[] prediction, int offset,
                out double positive, out double negative)
            {
                positive = negative = 0;
                double sum = 0;
                double max = 0;
                for (int i = 0; i < StateCount; i++)
                {
                    double absolute = Math.Abs(prediction[offset + i]);
                    sum += absolute;
                    max = Math.Max(max, absolute);
                }
                if (sum == 0) { return 0; }

                int target = Target(degrees, out double first, out double second);
                double score = (prediction[offset + target] * first +
                    prediction[offset + (target + 1) % StateCount] * second) / sum * sumMoveWeights;
                double normalizer = max / sum * sumMoveWeights;
                negative = normalizer + score;
                positive = normalizer - score;
                return -score;
            }
        }
    }
}
