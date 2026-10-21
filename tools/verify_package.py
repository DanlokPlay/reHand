"""Run the built EXE's checks without a camera or operating-system input."""
import argparse
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main(binary):
    output = ROOT/'artifacts/package-smoke'
    output.mkdir(parents=True,exist_ok=True)
    result = output/'result.txt'
    result.unlink(missing_ok=True)
    environment = {key:value for key,value in os.environ.items()
                   if not (key.startswith('REHAND_') and key.endswith('_SMOKE'))}
    for check in ('PACKAGED','FRAMING','USABILITY','VISIBLE_CONTACT','ADDON','PHONE_RUNTIME'):
        environment['REHAND_'+check+'_SMOKE'] = '1'
    environment.update(REHAND_NO_INPUT='1',QT_QPA_PLATFORM='offscreen',REHAND_SMOKE_RESULT=str(result))
    with (output/'output.log').open('w',encoding='utf-8') as log:
        process = subprocess.run([str(binary.resolve())],cwd=ROOT,env=environment,
            stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,timeout=60)
    message = result.read_text(encoding='utf-8') if result.exists() else 'No verification result'
    print(message)
    if process.returncode or not message.endswith(': OK'):
        raise SystemExit(process.returncode or 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',type=Path,default=ROOT/'dist/reHand.exe')
    main(parser.parse_args().binary)
