"""CPU/stdlib test of diskguard.py:  python repro/adv_train/test_diskguard.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diskguard as dg  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    # 1. atomic write succeeds and replaces
    p = os.path.join(d, 'a.pth')
    dg.atomic(p, lambda t: open(t, 'w').write('v1'))
    assert open(p).read() == 'v1' and not os.path.exists(p + '.tmp')
    dg.atomic(p, lambda t: open(t, 'w').write('v2'))
    assert open(p).read() == 'v2'

    # 2. a failing writer keeps the previous good file and removes the temp file
    def boom(t):
        open(t, 'w').write('partial')
        raise OSError(28, 'No space left on device')
    try:
        dg.atomic(p, boom)
        raise SystemExit('FAIL: exception swallowed')
    except OSError:
        pass
    assert open(p).read() == 'v2' and not os.path.exists(p + '.tmp')

    # 3. guard passes for a small need, exits with code 4 for an impossible one
    assert dg.require_free(d, 1, 'tiny') > 0
    try:
        dg.require_free(d, 2 ** 62, 'impossible')
        raise SystemExit('FAIL: guard did not stop')
    except SystemExit as e:
        assert e.code == 4, e.code

    # 4. non-existing target folder: walks up to an existing parent
    assert dg.free_bytes(os.path.join(d, 'x', 'y', 'z')) > 0
print('diskguard tests: all passed')
