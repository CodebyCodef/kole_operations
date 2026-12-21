# app/assets

Empty by design. `app/config.py` exposes `ASSETS_DIR` for the packaging step
(`LOCAL_BUILD_GUIDE.md` §21): drop `kole.ico` here before running Nuitka, and the
`--windows-icon-from-ico=app/assets/kole.ico` flag resolves.

Nothing at runtime reads this folder, so a missing icon only affects the frozen
executable's appearance, never the application's behaviour.
