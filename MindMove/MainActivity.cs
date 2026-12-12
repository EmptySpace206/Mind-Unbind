using Android.App;
using Android.Content;
using Android.Content.PM;
using Android.OS;
using Android.Runtime;
using Android.Views;
#if LEADERBOARDS
using Android.Gms.Auth.Api;
using Android.Gms.Auth.Api.SignIn;
using Android.Gms.Common;
using Android.Gms.Common.Apis;
using Android.Gms.Games;
using Android.Gms.Tasks;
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
        Label = "Mind Unbind",
        MainLauncher = true,
        ScreenOrientation = ScreenOrientation.Portrait,
        Immersive = true
    )]
    public class MainActivity : Activity
#if LEADERBOARDS
        , IOnCompleteListener, IOnSuccessListener, IOnFailureListener
#endif
    {
        public static MainActivity Current;
        public static Sound SoundEffects;

#if LEADERBOARDS
        // Google Play Games Services V1: clients require a GoogleSignInAccount.
        // V1 is a temporary fallback for an existing integration, not a new title;
        // Google has announced its API shutdown for June 2027.
        // For V2, replace this sign-in flow with PlayGamesSdk/GamesSignInClient
        // and obtain leaderboard clients from PlayGames without an account.
        GoogleSignInAccount mAccount = null;

        // Activity request codes should fit within the lower 16 bits.
        const int cExplicitSignInResult = 9001;
        const int cShowLeaderboardResult = 9002;
        const string PlayGamesLogTag = "MindMove.PlayGames";
        bool mSignInInProgress;
        bool mLeaderboardRequestInProgress;

        // First use file.
        const string PreviouslyLaunched = "PreviouslyLaunched.xml";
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

#if LEADERBOARDS
            // Sign in
            int priorLaunch = GetSavedIntWithDefaultValue(0, PreviouslyLaunched);
            TraceSigningCertificate();
            if (priorLaunch == 0)
            {
                SignInToGooglePlay();
                SaveIntValue(1, PreviouslyLaunched);
            }
            else
            {
                AutoSignInToGooglePlay();
            }
#endif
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
            // Google's client may already have cached the successful account
            // when returning from its UI. Recover it without starting a new task.
            if (mAccount == null && AutoSignInToGooglePlay())
            {
                mSignInInProgress = false;
            }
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
        bool AutoSignInToGooglePlay()
        {
            // Match the saved MainActivity: this only checks the cached account.
            // Silent sign-in and interactive fallback belong to SignInToGooglePlay.
            GoogleSignInAccount lastAccount = GoogleSignIn.GetLastSignedInAccount(this.ApplicationContext);
            bool hasGamesPermission = lastAccount != null && GoogleSignIn.HasPermissions(lastAccount, GamesClass.ScopeGamesLite);
            if (hasGamesPermission)
            {
                mAccount = lastAccount;
                return true;
            }

            return false;
        }

        public void SignInToGooglePlay()
        {
            RunOnUiThread(() =>
            {
                if (IsFinishing || IsDestroyed) { return; }
                if (IsSignedIn() || AutoSignInToGooglePlay())
                {
                    return;
                }
                if (mSignInInProgress)
                {
                    return;
                }

                mSignInInProgress = true;
                try
                {
                    // Restore the old V1 sequence: silent attempt, then consent UI.
                    GoogleSignIn.GetClient(this, GoogleSignInOptions.DefaultGamesSignIn)
                        .SilentSignIn().AddOnCompleteListener(this);
                }
                catch (Exception exception)
                {
                    mSignInInProgress = false;
                }
            });
        }

        void IOnCompleteListener.OnComplete(Android.Gms.Tasks.Task task)
        {
            RunOnUiThread(() =>
            {
                if (IsFinishing || IsDestroyed) { return; }
                if (task.IsSuccessful)
                {
                    mSignInInProgress = false;
                    mAccount = task.Result as GoogleSignInAccount;
                    return;
                }

                // The original callback opened the consent UI on ApiException.
                // Never clear an account established by a successful result.
                if (mAccount == null && task.Exception is ApiException)
                {
                    try
                    {
                        GoogleSignInClient client = GoogleSignIn.GetClient(this, GoogleSignInOptions.DefaultGamesSignIn);
                        StartActivityForResult(client.SignInIntent, cExplicitSignInResult);
                        return;
                    }
                    catch (Exception exception)
                    {
                    }
                }
                mSignInInProgress = false;
            });
        }

        protected override void OnActivityResult(int requestCode, [GeneratedEnum] Result resultCode, Intent data)
        {
            // Log before filtering: an unexpected request code must not hide
            // the callback and leave sign-in appearing permanently in progress.
            base.OnActivityResult(requestCode, resultCode, data);

            if (requestCode == cExplicitSignInResult)
            {
                mSignInInProgress = false;
                if (data == null)
                {
                    return;
                }
                // Match the saved handler: parse Google status even when Android
                // reports Canceled, rather than discarding the failure details.
                try
                {
                    GoogleSignInResult result = Auth.GoogleSignInApi.GetSignInResultFromIntent(data);
                    if (result == null)
                    {
                        return;
                    }
                    if (result.IsSuccess && result.SignInAccount != null)
                    {
                        mAccount = result.SignInAccount;
                    }
                }
                catch (Exception exception)
                {
                }
            }
        }

        public bool IsSignedIn() => mAccount != null;

        public void ShowLeaderboard()
        {
            RunOnUiThread(() =>
            {
                if (IsFinishing || IsDestroyed) { return; }
                if (mAccount == null)
                {
                    return;
                }
                if (mLeaderboardRequestInProgress) { return; }
                mLeaderboardRequestInProgress = true;
                try
                {
                    GamesClass.GetLeaderboardsClient(this, mAccount).GetAllLeaderboardsIntent()
                        .AddOnSuccessListener(this).AddOnFailureListener(this);
                }
                catch (Exception exception)
                {
                    mLeaderboardRequestInProgress = false;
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
                    catch (Exception exception)
                    {
                    }
                }
            });
        }

        void IOnFailureListener.OnFailure(Java.Lang.Exception exception)
        {
            RunOnUiThread(() =>
            {
                mLeaderboardRequestInProgress = false;
            });
        }

        void TraceSigningCertificate()
        {
            try
            {
                System.Collections.Generic.IList<Android.Content.PM.Signature> signatures;
                if (Build.VERSION.SdkInt >= BuildVersionCodes.P)
                {
                    signatures = PackageManager.GetPackageInfo(PackageName, PackageInfoFlags.SigningCertificates)
                        .SigningInfo?.GetApkContentsSigners();
                }
                else
                {
                    signatures = PackageManager.GetPackageInfo(PackageName, PackageInfoFlags.Signatures).Signatures;
                }
                if (signatures == null) { return; }
                foreach (var signature in signatures)
                {
                    byte[] hash = System.Security.Cryptography.SHA1.HashData(signature.ToByteArray());
                }
            }
            catch (Exception exception)
            {
            }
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
        bool CanSubmitScore()
        {
            if (mAccount != null) { return true; }
            return false;
        }

        void SubmitNumericLeaderboardScore(float score, string leaderboard, bool immediate)
        {
            long scoreValue = Convert.ToInt64(score * 100);
            RunOnUiThread(() =>
            {
                if (IsFinishing || IsDestroyed || !CanSubmitScore()) { return; }
                try
                {
                    var client = GamesClass.GetLeaderboardsClient(this, mAccount);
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
                catch (Exception exception)
                {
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