using System;
using Android.App;
using Android.Content;
using Android.Net;
using Android.OS;
using Android.Widget;

namespace MindMove
{
    [Activity(
        Label = "@string/help_title"
    )]
    public class Help : Activity
    {
        protected override void OnCreate(Bundle savedInstanceState)
        {
            base.OnCreate(savedInstanceState);

            SetContentView(Resource.Layout.Help);

            var giveFeedback = FindViewById<Button>(Resource.Id.c_giveFeedback);
            if (giveFeedback != null)
            {
                giveFeedback.Click += GiveFeedback_Click;
            }
            var openSource = FindViewById<Button>(Resource.Id.c_openSource);
            if (openSource != null)
            {
                openSource.Click += OpenSource_Click;
            }
        }

        private void OpenSource_Click(object sender, EventArgs e)
        {
            string url = "https://github.com/EmptySpace206/Mind-Unbind/blob/main/MovePredictionEngine.py";
            try
            {
                var intent = new Intent(Intent.ActionView);
                intent.SetData(Android.Net.Uri.Parse(url));
                StartActivity(intent);
            }
            catch { }
        }

        private void GiveFeedback_Click(object sender, EventArgs e)
        {
            try
            {
                var intent = new Intent(Intent.ActionView);
                intent.SetData(Android.Net.Uri.Parse("market://details?id=com.minimalistapps.MindMove"));
                StartActivity(intent);
            }
            catch
            {
                var fallbackIntent = new Intent(Intent.ActionView);
                fallbackIntent.SetData(Android.Net.Uri.Parse("https://play.google.com/store/apps/details?id=com.minimalistapps.MindMove"));
                StartActivity(fallbackIntent);
            }
        }
    }
}