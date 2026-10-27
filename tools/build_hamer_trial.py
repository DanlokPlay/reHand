"""Build the app/UI only; keep CUDA Python and model assets outside the EXE."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--incremental',action='store_true')
    args = parser.parse_args()
    destination = ROOT/'dist-hamer'
    worker = destination/'worker'
    worker.mkdir(parents=True,exist_ok=True)
    for name in ('hamer_worker.py','hamer_inference.py','hamer_model_loader.py'):
        shutil.copy2(ROOT/'tools'/name,worker/name)
    shutil.copy2(ROOT/'rehand/windows_timing.py',worker/'windows_timing.py')
    local_config = ROOT/'artifacts/recorded-video-preparation/hamer-trial-runtime.json'
    if not local_config.exists():
        local_config.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/'configs/hamer-trial.example.json',local_config)
    config = json.loads(local_config.read_text('utf8'))
    config['worker'] = 'worker/hamer_worker.py'
    (destination/'hamer-runtime.json').write_text(json.dumps(config,indent=2),'utf8')
    environment = dict(os.environ,REHAND_BUILD_ENTRY='hamer_trial.py',REHAND_BUILD_NAME='reHand-HaMeR')
    clean = [] if args.incremental else ['--clean']
    subprocess.run([sys.executable,'-m','PyInstaller','--noconfirm',*clean,
                    '--distpath',str(destination),'--workpath',str(ROOT/'build/hamer-trial'),
                    'reHand.spec'],cwd=ROOT,env=environment,check=True)
    guide = (ROOT/'docs/hamer-trial.md').read_text('utf8')
    for name in ('architecture.md','comparison.md'):
        guide = guide.replace(']('+name+')','](../docs/'+name+')')
    (destination/'README.md').write_text(guide,'utf8')
    print(destination/'reHand-HaMeR.exe')


if __name__ == '__main__':
    main()
