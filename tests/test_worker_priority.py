"""Performance lease restores priority and never lowers an existing one."""
import ctypes
import os
from unittest.mock import MagicMock

import pytest

from rehand.windows_timing import InputTiming, PowerState


@pytest.mark.skipif(os.name != 'nt', reason='Windows worker scheduling')
@pytest.mark.parametrize('original', [0x20, 0x8000, 0x80])
def test_worker_priority_is_scoped_and_preserves_existing_higher_class(monkeypatch, original):
    kernel, winmm = MagicMock(), MagicMock()
    kernel.GetCurrentProcess.return_value = 123
    kernel.GetPriorityClass.return_value = original
    kernel.SetPriorityClass.return_value = 1
    def get(handle, kind, pointer, size):
        state = ctypes.cast(pointer, ctypes.POINTER(PowerState)).contents
        state.ControlMask = state.StateMask = 0
        return 1
    kernel.GetProcessInformation.side_effect = get
    kernel.SetProcessInformation.return_value = 1
    winmm.timeBeginPeriod.return_value = 0
    monkeypatch.setattr('rehand.windows_timing.ctypes.WinDLL', lambda name, **kw: kernel if name=='kernel32' else winmm)
    lease = InputTiming(prioritize=True)
    lease.set_active(True)
    assert lease.priority_applied
    lease.close()
    lease.close()
    if original == 0x20:
        assert [call.args for call in kernel.SetPriorityClass.call_args_list] == [(123,0x8000),(123,0x20)]
    else:
        kernel.SetPriorityClass.assert_not_called()
    winmm.timeEndPeriod.assert_called_once_with(1)
