#if LEADERBOARDS
using Android.App;
using Android.Gms.Games;
using Android.Runtime;
using System;

namespace MindMove
{
    [Application]
    public class MindMoveApplication : Application
    {
        public MindMoveApplication(IntPtr handle, JniHandleOwnership ownership) : base(handle, ownership)
        {
        }

        public override void OnCreate()
        {
            base.OnCreate();
            PlayGamesSdk.Initialize(this);
        }
    }
}
#endif
