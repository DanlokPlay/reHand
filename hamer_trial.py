"""Separate experimental entry point; the MediaPipe main.py stays unchanged."""
if __name__ == '__main__':
    from tools.hamer_trial_app import main
    raise SystemExit(main())
