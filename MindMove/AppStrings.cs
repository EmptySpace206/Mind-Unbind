using Android.App;
using System.Globalization;
using System.Text.RegularExpressions;

namespace MindMove
{
    public static class AppStrings
    {
        public static string Get(int resourceId)
        {
            string text = Application.Context.GetString(resourceId);
            return text.Replace("\r\n", "\n").Replace('\r', '\n');
        }

        public static string Format(int resourceId, params object[] args)
        {
            string text = Regex.Replace(
                Get(resourceId),
                "%([1-9][0-9]*)\\$[sd]",
                match => "{" + (int.Parse(match.Groups[1].Value) - 1) + "}");

            return string.Format(CultureInfo.InvariantCulture, text, args);
        }

        public static string RankVoid0 => Get(Resource.String.rank_void_0);
        public static string RankVoid1 => Get(Resource.String.rank_void_1);
        public static string RankVoid2 => Get(Resource.String.rank_void_2);
        public static string RankVoid3 => Get(Resource.String.rank_void_3);
        public static string RankVoid4 => Get(Resource.String.rank_void_4);
        public static string RankVoid5 => Get(Resource.String.rank_void_5);
        public static string RankBasic0 => Get(Resource.String.rank_basic_0);
        public static string RankBasic1 => Get(Resource.String.rank_basic_1);
        public static string RankBasic2 => Get(Resource.String.rank_basic_2);
        public static string RankBasic3 => Get(Resource.String.rank_basic_3);
        public static string RankBasic4 => Get(Resource.String.rank_basic_4);
        public static string RankBasic5 => Get(Resource.String.rank_basic_5);
        public static string StormLevel0 => Get(Resource.String.storm_level_0);
        public static string StormLevel1 => Get(Resource.String.storm_level_1);
        public static string StormLevel2 => Get(Resource.String.storm_level_2);
        public static string StormLevel3 => Get(Resource.String.storm_level_3);
        public static string StormLevel4 => Get(Resource.String.storm_level_4);
        public static string TargetAnglesRing => Get(Resource.String.target_angles_ring);
        public static string LongContinuitySeries => Get(Resource.String.long_continuity_series);
        public static string StreamOfContinuity => Get(Resource.String.stream_of_continuity);
        public static string VoidStorm => Get(Resource.String.void_storm);
        public static string Continuity1 => Get(Resource.String.continuity_1);
        public static string Continuity2 => Get(Resource.String.continuity_2);
        public static string Continuity3 => Get(Resource.String.continuity_3);
        public static string Continuity4 => Get(Resource.String.continuity_4);
    }
}
