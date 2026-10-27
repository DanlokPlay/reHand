"""One HaMeR CUDA process. JSON lines carry metadata, shared memory carries BGR."""
import argparse
import json
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import sys
import time
import traceback


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    protocol = sys.stdout
    # Vendor imports and model preparation must never corrupt the JSON channel.
    sys.stdout = sys.stderr

    def send(message):
        protocol.write(json.dumps(message, allow_nan=False)+'\n')
        protocol.flush()

    memory = None
    timing = None
    stages = []
    def progress(stage):
        item = dict(kind='progress',stage=stage,elapsed_ms=1000*(time.perf_counter()-started))
        stages.append(item)
        send(item)
    try:
        # Apply the same Windows background policy as the controller, inside
        # the actual CUDA Python process rather than its venv redirector.
        sibling = Path(__file__).with_name('windows_timing.py')
        if sibling.is_file():
            from windows_timing import InputTiming
        else:
            sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
            from rehand.windows_timing import InputTiming
        timing = InputTiming(prioritize=True)
        timing.set_active(True)
        progress('libraries')
        import numpy as np
        from hamer_inference import HamerInference
        engine = HamerInference(json.loads(args.config.read_text('utf-8-sig')),progress=progress)
        send(dict(kind='ready', precision=engine.precision,
                  startup_ms=1000*(time.perf_counter()-started),stages=stages,
                  timing=dict(active=timing.active,priority_applied=timing.priority_applied,
                              power_override=timing._saved is not None,timer_resolution=timing._period)))
        for line in sys.stdin:
            request = json.loads(line)
            if request.get('kind') == 'close':
                break
            if memory is None or memory.name != request['memory']:
                if memory is not None:
                    memory.close()
                memory = SharedMemory(name=request['memory'])
            shape = tuple(request['shape'])
            if len(shape) != 3 or shape[2] != 3 or min(shape) < 1:
                raise ValueError('Invalid BGR image shape')
            if int(np.prod(shape)) > memory.size:
                raise ValueError('Image exceeds shared buffer')
            image = np.ndarray(shape, dtype=np.uint8, buffer=memory.buf)
            result = engine.infer(image, request['box'], request['right'])
            del image
            send(dict(kind='result', id=request['id'], **result))
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        send(dict(kind='error', error=str(error)))
        return 1
    finally:
        if memory is not None:
            memory.close()
        if timing is not None:
            timing.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
