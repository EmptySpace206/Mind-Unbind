using System;
using System.Collections.Generic;

using CocosSharp;

namespace MindMove.Cocos
{
   public class ShortTouchHistory
    {
        readonly List<DrawPoint> mRecentPoints;

        double mLastDirState = 0;
        double mLastDirStateRadians = 0;

        double mAggregateDistance = 0;

        readonly List<DrawPoint> mLastDirStatePoints;
        bool mLastDirStatePointsValid = false;

        readonly bool mSnapMode = false;

        public ShortTouchHistory(bool snapMode = false)
        {
            mRecentPoints = new List<DrawPoint>();
            mLastDirStatePoints = new List<DrawPoint>();
            mSnapMode = snapMode;
        }

        public void Add(DrawPoint pt, double minDistanceForAdd = 0)
        {
            if (mRecentPoints.Count > 0)
            {
                if (mSnapMode)
                {
                    DrawPoint ptAnchor = mRecentPoints[0];
                    float dx = pt.X - ptAnchor.X;
                    float dy = pt.Y - ptAnchor.Y;
                    float distance = (float)Math.Sqrt((dx * dx) + (dy * dy));
                    mAggregateDistance = distance;
                    mRecentPoints.Add(pt);
                }
                else
                { 
                    DrawPoint pt2 = mRecentPoints[mRecentPoints.Count - 1];
                    float dx = pt.X - pt2.X;
                    float dy = pt.Y - pt2.Y;
                    float distance = (float)Math.Sqrt((dx * dx) + (dy * dy));
                    if (distance >= minDistanceForAdd)
                    {
                        mRecentPoints.Add(pt);
                        mAggregateDistance += distance;
                    }
                }
            }
            else
            {
                mRecentPoints.Add(pt);
            }
        }

        public double GetAggregateDistance()
        {
            return mAggregateDistance;
        }

        public void ReduceAggregateDistance(double amount, double maxRemaining)
        {
            mAggregateDistance -= amount;
            if (mAggregateDistance < 0) { mAggregateDistance = 0;}
            if (mSnapMode && mAggregateDistance > maxRemaining) { mAggregateDistance = maxRemaining; }
        }

        public void Clear()
        {
            mRecentPoints.Clear();
            mLastDirStatePoints.Clear();
            mLastDirStatePointsValid = false;
            mLastDirState = 0;
            mLastDirStateRadians = 0;
            mAggregateDistance = 0;
        }

        bool SnapModeGetDirectionState(out double state, double updateDistance = 0)
        {
            if (mRecentPoints.Count < 2) // Shouldn't actually happen
            {
                state = mLastDirState;
                return false; 
            }

            DrawPoint pt0 = mRecentPoints[0];
            DrawPoint pt1 = mRecentPoints[mRecentPoints.Count - 1];

            // If we overshot the distance, insert fake point at the update distance. 
            double overDist = mAggregateDistance - updateDistance;
            if (updateDistance != 0 && overDist > 0)
            {
                // Calculate the location of the fake point, and set it as the last point
                float t = 1f - (float)(overDist / mAggregateDistance);
                pt1 = new DrawPoint(
                    ((1 - t) * pt0.X) + (t * pt1.X),
                    ((1 - t) * pt0.Y) + (t * pt1.Y));
            }

            // Compute the angle between our first and last point.
            double radians = Math.Atan2(pt1.Y - pt0.Y, pt1.X - pt0.X) + Math.PI;

            state = (radians / 2) * (BaseMoveWeights.CircularRange / Math.PI);
            mLastDirState = state;
            mLastDirStateRadians = radians;

            // Keep only the last point (the start of the new move)
            mLastDirStatePointsValid = false;
            mRecentPoints.Insert(0,pt1);
            mRecentPoints.RemoveRange(1, mRecentPoints.Count - 1);

            mAggregateDistance = 0;

            mLastDirStatePoints.Clear();
            mLastDirStatePoints.Add(pt0);
            mLastDirStatePoints.Add(pt1);
            mLastDirStatePointsValid = true;

            return true;
        }

        public bool GetDirectionState(out double state, out double degreesDelta, double updateDistance = 0)
        {
            if (mSnapMode)
            {
                degreesDelta = 0;
                return SnapModeGetDirectionState(out state, updateDistance);
            }

            if (mRecentPoints.Count < 2)
            {
                state = mLastDirState;
                degreesDelta = 0;
                return false;
            }

            int endIndex = mRecentPoints.Count - 1;
            if (updateDistance > 0 && mAggregateDistance > updateDistance)
            {
                double remaining = updateDistance;
                for (int j = 1; j < mRecentPoints.Count; j++)
                {
                    DrawPoint pt0 = mRecentPoints[j - 1];
                    DrawPoint pt1 = mRecentPoints[j];
                    float dx = pt1.X - pt0.X;
                    float dy = pt1.Y - pt0.Y;
                    double segmentDistance = (float)Math.Sqrt((dx * dx) + (dy * dy));
                    if (remaining <= segmentDistance && segmentDistance > 0)
                    {
                        if (remaining < segmentDistance)
                        {
                            float t = (float)(remaining / segmentDistance);
                            DrawPoint boundary = new DrawPoint(
                                ((1 - t) * pt0.X) + (t * pt1.X),
                                ((1 - t) * pt0.Y) + (t * pt1.Y));
                            mRecentPoints.Insert(j, boundary);
                        }
                        endIndex = j;
                        break;
                    }
                    remaining -= segmentDistance;
                }
            }

            double x1 = mRecentPoints[0].X;
            double y1 = mRecentPoints[0].Y;

            // For smooth radians, average the points relative to the start rather than using only the end point.
            float avgX = 0;
            float avgY = 0;
            int counter = 0;
            double sumDegreesDiff = 0;
            double lastDegrees = -1;
            for (int j = 1; j <= endIndex; j++)
            {
                avgX += mRecentPoints[j].X;
                avgY += mRecentPoints[j].Y;
                float dx = mRecentPoints[j].X - mRecentPoints[j - 1].X;
                float dy = mRecentPoints[j].Y - mRecentPoints[j - 1].Y;
                double degrees = (Math.Atan2(dy, dx) + Math.PI) * 180 / Math.PI;
                if (lastDegrees != -1)
                {
                    double relDegrees = SharedParams.GetRelativeAngle(degrees, lastDegrees);
                    sumDegreesDiff = degrees > lastDegrees ? sumDegreesDiff + relDegrees : sumDegreesDiff - relDegrees;
                }
                lastDegrees = degrees;
                counter++;
            }
            sumDegreesDiff = Math.Abs(sumDegreesDiff);
            avgX /= counter;
            avgY /= counter;
            double radians = Math.Atan2(avgY - y1, avgX - x1) + Math.PI;

            double relLast = SharedParams.GetRelativeAngle(radians * 180 / Math.PI, mLastDirStateRadians * 180 / Math.PI);
            degreesDelta = Math.Max(sumDegreesDiff, relLast);

            state = (radians / 2) * (BaseMoveWeights.CircularRange / Math.PI);
            mLastDirState = state;
            mLastDirStateRadians = radians;

            mLastDirStatePointsValid = false;
            mLastDirStatePoints.Clear();
            for (int j = 0; j <= endIndex; j++)
            {
                mLastDirStatePoints.Add(mRecentPoints[j]);
            }

            // Keep the boundary and any remaining path for subsequent moves.
            mRecentPoints.RemoveRange(0, endIndex);
            mLastDirStatePointsValid = true;

            return true;
        }

        public bool GetLastTouchPoint(out DrawPoint pt)
        {
            if (mRecentPoints.Count > 0)
            {
                pt = mRecentPoints[mRecentPoints.Count - 1];
                return true;
            }
            else
            {
                pt = new DrawPoint(0, 0);
                return false;
            }
        }

        public DrawPoint GetSnapGridOriginPoint()
        {
            if (mRecentPoints.Count > 0)
            {
                return mRecentPoints[0];
            }
            else
            {
                return new DrawPoint(0, 0);
            }
        }

        public List<DrawPoint> GetLastDirStatePoints()
        {
            if (mLastDirStatePointsValid)
            {
                mLastDirStatePointsValid = false;
                return mLastDirStatePoints;
            }
            else
            {
                return null;
            }
        }
    }
}