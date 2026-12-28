using Android.App;
using Android.Content;
using Android.Content.PM;
using Android.OS;
using Android.Runtime;
using Android.Views;
#if LEADERBOARDS
using Android.Gms.Games;
using Android.Gms.Tasks;
using Android.Util;
#endif
using System.Xml.Serialization;
using System.IO;

using CocosSharp;
using MindMove.Cocos;
using System;

#if LEADERBOARDS
// Play Games reads a string from application metadata, not an integer resource ID.
[assembly: MetaData("com.google.android.gms.games.APP_ID", Value = "@string/app_id")]
[assembly: UsesPermission(Android.Manifest.Permission.Internet)]
#endif

namespace MindMove
{
    [Activity(
        Label = "@string/app_title",
        MainLauncher = true,
        ScreenOrientation = ScreenOrientation.Portrait,
        Immersive = true
    )]
    public class MainActivity : Activity
#if LEADERBOARDS
        , IOnSuccessListener, IOnFailureListener
#endif
    {
        public static MainActivity Current;
        public static Sound SoundEffects;

#if LEADERBOARDS
        const int cShowLeaderboardResult = 9002;
        const string PlayGamesLogTag = "MindMove.PlayGames";
        volatile bool mSignedIn;
        bool mAuthenticationInProgress;
        bool mInteractiveSignInRequested;
        bool mLeaderboardRequestInProgress;
#endif

        // For debugging (via telemetry) whether the game was loaded correctly.
        // Set to true on complete of loading the title scene.
        public static bool GameWasLoaded = false;

        protected override void OnCreate(Bundle savedInstanceState)
        {
            base.OnCreate(savedInstanceState);

            Current = this;

            //mIAP_Donation = GetSavedIntWithDefaultValue(0, IAP_ColorThemesSave); 

            ThemeColors.LoadSavedColorThemes();

            SoundEffects = new Sound();

            SharedParams.UpdateUnlocks();

            // Init the game
            SetContentView(Resource.Layout.activity_main);

            SetFullScreenImmersive();

            CCGameView gameView = (CCGameView)FindViewById(Resource.Id.GameView);
            gameView.ViewCreated += LoadGame;
        }

        bool ChildActivityActive = false;
        public void ShowHelp()
        {
            ChildActivityActive = true;
            StartActivity(typeof(Help));
        }

        protected override void OnResume()
        {
            base.OnResume();
            SetFullScreenImmersive();
            ChildActivityActive = false;
#if LEADERBOARDS
            CheckPlayGamesAuthentication();
#endif
        }

        protected override void OnPause()
        {
            base.OnPause();
        }

        void SetFullScreenImmersive()
        {
            if (this.Window != null)
            {
                this.Window.DecorView.SystemUiVisibility |= (StatusBarVisibility)
                    (SystemUiFlags.HideNavigation |
                    SystemUiFlags.Fullscreen |
                    SystemUiFlags.LayoutHideNavigation |
                    SystemUiFlags.LayoutFullscreen |
                    SystemUiFlags.Immersive |
                    SystemUiFlags.ImmersiveSticky);
            }
        }

        void LoadGame(object sender, EventArgs e)
        {
            CCGameView gameView = sender as CCGameView;

            if (gameView != null)
            {
                gameView.DesignResolution = new CCSizeI(
                    this.Resources.DisplayMetrics.WidthPixels,
                    this.Resources.DisplayMetrics.HeightPixels);
                GameController.Initialize(gameView);
            }
        }

        public float ScalingFactor()
        {
            float densityX = this.Resources.DisplayMetrics.Xdpi;
            float densityY = this.Resources.DisplayMetrics.Ydpi;
            float density = Math.Max(densityX, densityY) / 320;

            // Safeguards against badly reporting density.  10 would be 3200 DPI, which is much higher than what exists today.
            if (density < 1) { density = 1; }
            if (density > 10) { density = 10; }

            return density;
        }

        public override void OnRequestPermissionsResult(int requestCode, string[] permissions, [GeneratedEnum] Android.Content.PM.Permission[] grantResults)
        {
            base.OnRequestPermissionsResult(requestCode, permissions, grantResults);
        }

#if LEADERBOARDS
        void CheckPlayGamesAuthentication()
        {
            if (IsFinishing || IsDestroyed || mAuthenticationInProgress) { return; }
            StartPlayGamesAuthentication(false);
        }

        public void SignInToGooglePlay()
        {
            RunOnUiThread(() =>
            {
                if (IsFinishing || IsDestroyed || mSignedIn) { return; }
                if (mAuthenticationInProgress)
                {
                    mInteractiveSignInRequested = true;
                    return;
                }
                StartPlayGamesAuthentication(true);
            });
        }

        void StartPlayGamesAuthentication(bool interactive)
        {
            mAuthenticationInProgress = true;
            try
            {
                var client = PlayGames.GetGamesSignInClient(this);
                var task = interactive ? client.SignIn() : client.IsAuthenticated();
                task.AddOnCompleteListener(new AuthenticationListener(this, interactive));
            }
            catch (Java.Lang.Exception exception)
            {
                mAuthenticationInProgress = false;
                mInteractiveSignInRequested = false;
                Log.Error(PlayGamesLogTag, $"Unable to start Play Games authentication: {exception}");
            }
        }

        void OnPlayGamesAuthenticationComplete(Android.Gms.Tasks.Task task, bool interactive)
        {
            mAuthenticationInProgress = false;
            if (IsFinishing || IsDestroyed) { return; }
            if (!task.IsSuccessful)
            {
                mSignedIn = false;
                Log.Warn(PlayGamesLogTag, $"Play Games authentication failed: {task.Exception}");
            }
            else if (task.Result is AuthenticationResult result)
            {
                mSignedIn = result.IsAuthenticated;
            }
            else
            {
                mSignedIn = false;
                Log.Error(PlayGamesLogTag, "Play Games returned an unexpected authentication result.");
            }

            bool retry = mInteractiveSignInRequested && !interactive && !mSignedIn;
            mInteractiveSignInRequested = false;
            if (retry) { StartPlayGamesAuthentication(true); }
        }

        sealed class AuthenticationListener : Java.Lang.Object, IOnCompleteListener
        {
            readonly MainActivity mActivity;
            readonly bool mInteractive;

            public AuthenticationListener(MainActivity activity, bool interactive)
            {
                mActivity = activity;
                mInteractive = interactive;
            }

            public void OnComplete(Android.Gms.Tasks.Task task)
            {
                mActivity.RunOnUiThread(() => mActivity.OnPlayGamesAuthenticationComplete(task, mInteractive));
            }
        }

        public bool IsSignedIn() => mSignedIn;

        public void ShowLeaderboard()
        {
            RunOnUiThread(() =>
            {
                if (IsFinishing || IsDestroyed || !mSignedIn || mLeaderboardRequestInProgress) { return; }
                mLeaderboardRequestInProgress = true;
                try
                {
                    PlayGames.GetLeaderboardsClient(this).GetAllLeaderboardsIntent()
                        .AddOnSuccessListener(this).AddOnFailureListener(this);
                }
                catch (Java.Lang.Exception exception)
                {
                    mLeaderboardRequestInProgress = false;
                    Log.Error(PlayGamesLogTag, $"Unable to request leaderboards: {exception}");
                }
            });
        }

        void IOnSuccessListener.OnSuccess(Java.Lang.Object result)
        {
            RunOnUiThread(() =>
            {
                mLeaderboardRequestInProgress = false;
                if (IsFinishing || IsDestroyed) { return; }
                if (result is Intent intent)
                {
                    try
                    {
                        StartActivityForResult(intent, cShowLeaderboardResult);
                    }
                    catch (Android.Content.ActivityNotFoundException exception)
                    {
                        Log.Error(PlayGamesLogTag, $"Unable to show leaderboards: {exception}");
                    }
                }
                else
                {
                    Log.Error(PlayGamesLogTag, "Play Games returned an unexpected leaderboard intent.");
                }
            });
        }

        void IOnFailureListener.OnFailure(Java.Lang.Exception exception)
        {
            RunOnUiThread(() =>
            {
                mLeaderboardRequestInProgress = false;
                Log.Error(PlayGamesLogTag, $"Unable to load leaderboards: {exception}");
            });
        }
#endif

        // Always callable by gameplay; disabled builds compile these as no-ops.
        public void SubmitBestBasicScore(float score, bool immediate = false)
        {
#if LEADERBOARDS
            if (!CanSubmitScore()) { return; }
            SubmitNumericLeaderboardScore(score, GetString(Resource.String.leaderboard_mind_stream), immediate);
#endif
        }

        public void SubmitLongGameScore(float score, bool immediate = false)
        {
#if LEADERBOARDS
            if (!CanSubmitScore()) { return; }
            SubmitNumericLeaderboardScore(score, GetString(Resource.String.leaderboard_mind_stream_long), immediate);
#endif
        }

        public void SubmitBestVoidStormScore(float score, bool immediate = false)
        {
#if LEADERBOARDS
            if (!CanSubmitScore()) { return; }
            SubmitNumericLeaderboardScore(score, GetString(Resource.String.leaderboard_void_storm), immediate);
#endif
        }

        public void SubmitBestContinuityScore(float score, bool immediate = false)
        {
#if LEADERBOARDS
            if (!CanSubmitScore()) { return; }
            SubmitNumericLeaderboardScore(score, GetString(Resource.String.leaderboard_shifting_seeds), immediate);
#endif
        }

        public void SubmitBestContinuityScoreLongSeries(float score, bool immediate = false)
        {
#if LEADERBOARDS
            if (!CanSubmitScore()) { return; }
            SubmitNumericLeaderboardScore(score, GetString(Resource.String.leaderboard_shifting_seeds_long), immediate);
#endif
        }

#if LEADERBOARDS
        bool CanSubmitScore() => mSignedIn;

        void SubmitNumericLeaderboardScore(float score, string leaderboard, bool immediate)
        {
            long scoreValue = Convert.ToInt64(score * 100);
            RunOnUiThread(() =>
            {
                if (IsFinishing || IsDestroyed || !CanSubmitScore()) { return; }
                try
                {
                    var client = PlayGames.GetLeaderboardsClient(this);
                    if (immediate)
                    {
                        client.SubmitScoreImmediate(leaderboard, scoreValue)
                            .AddOnCompleteListener(new PlayGamesTaskLogger($"Score submission to {leaderboard}"));
                    }
                    else
                    {
                        client.SubmitScore(leaderboard, scoreValue);
                    }
                }
                catch (Java.Lang.Exception exception)
                {
                    Log.Error(PlayGamesLogTag, $"Unable to submit score to {leaderboard}: {exception}");
                }
            });
        }

        sealed class PlayGamesTaskLogger : Java.Lang.Object, IOnCompleteListener
        {
            readonly string mOperation;

            public PlayGamesTaskLogger(string operation)
            {
                mOperation = operation;
            }

            public void OnComplete(Android.Gms.Tasks.Task task)
            {
                if (!task.IsSuccessful)
                {
                    Log.Warn(PlayGamesLogTag, $"{mOperation} failed: {task.Exception}");
                }
            }
        }
#endif

        //
        // Save\load state functions
        //
        // Keep the XML integer format and filenames stable: existing installations
        // use these files for scores, unlocks, preferences, and custom theme channels.
        public static int GetSavedIntWithDefaultValue(int defaultValue, string filename)
        {
            int ret = defaultValue;

            string folder = System.Environment.GetFolderPath(System.Environment.SpecialFolder.Personal);

            string filePath = Path.Combine(folder, filename);

            if (File.Exists(filePath))
            {
                using (FileStream file = File.OpenRead(filePath))
                {
                    if (file.CanRead)
                    {
                        XmlSerializer ser = new XmlSerializer(typeof(int));
                        try
                        {
                            ret = (int)ser.Deserialize(file);
                        }
                        catch { }
                    }
                }
            }

            return ret;
        }

        public static void SaveIntValue(int value, string filename)
        {
            XmlSerializer ser = new XmlSerializer(typeof(int));

            string folder = System.Environment.GetFolderPath(System.Environment.SpecialFolder.Personal);

            string filePath = Path.Combine(folder, filename);

            try
            {
                string directory = Path.GetDirectoryName(filePath);
                if (!string.IsNullOrEmpty(directory) && !Directory.Exists(directory))
                {
                    Directory.CreateDirectory(directory);
                }

                if (File.Exists(filePath))
                {
                    File.Delete(filePath);
                }
                using (FileStream file = File.Create(filePath))
                {
                    ser.Serialize(file, value);
                    file.Flush();
                }
            }
            catch { }
        }
    }
}