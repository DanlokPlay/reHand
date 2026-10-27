import os


def packaged_smoke():
    from rehand.smoke import run
    return run()


if __name__ == '__main__':
    if os.environ.get('REHAND_PACKAGED_SMOKE') == '1':
        try:
            smoke_exit = packaged_smoke()
        except Exception:
            import traceback
            from pathlib import Path
            result_path = os.environ.get('REHAND_SMOKE_RESULT')
            if result_path:
                Path(result_path).write_text(traceback.format_exc(), encoding='utf-8')
            smoke_exit = 1
        raise SystemExit(smoke_exit)
    from rehand.app import run
    raise SystemExit(run())
