"""Offline capture compatibility tests. Run with PYTHONPATH=app."""
import json
from desktop_core import CaptureSession, capture_options, capture_profile, capture_failure


def test_capture():
    assert capture_options(capture_profile(26100)) == dict(cursor_capture=False, minimum_update_interval=55)
    assert capture_options(capture_profile(22631)) == dict(cursor_capture=False, minimum_update_interval=None)
    assert capture_options(capture_profile(18362)) == dict(cursor_capture=None, minimum_update_interval=None)
    assert capture_failure(Exception('Failed to convert item to GraphicsCaptureItem'))['reason']=='capture_item'
    profiles=[]
    class Stream:
        ctrl=packet=error=None
        def attach(self,hwnd):
            profiles.append(self.profile)
            assert hwnd==91
            if self.profile=='limited':raise Exception('minimum update interval unsupported /private/player')
            if self.profile=='no_interval':raise Exception('cursor unsupported')
            self.ctrl=True
            self.packet=hwnd
        def stop(self):
            self.ctrl=None
    session=CaptureSession(Stream,26100)
    try:
        for i in range(3):
            session.poll(91,i)
            assert session.starting[2].wait(2)
            assert session.poll(91,i+.1)==(i==2)
        assert profiles==['limited','no_interval','default']
        assert session.packet==91 and session.error is None
        for _ in range(10):
            session.failed(capture_failure(Exception('0x80070005 /private/player')))
        assert len(session.failures)==5
        assert [f['reason'] for f in session.failures[:3]]==['interval','cursor','access_denied']
        assert 'player' not in json.dumps(session.failures)
    finally:
        session.stop()


if __name__=='__main__':
    test_capture()


def test_version_channels():
    import pytest
    from viewer_version import BUILD, VERSION, JOURNAL_VERSION, display_version, identity
    assert VERSION == f'v{BUILD}' and JOURNAL_VERSION == f'{BUILD}.0'
    assert display_version(None, 141) == 'dev-141'
    for build in (141, 142):
        assert display_version('v1.0.0', build) == 'v1.0.0'
    for invalid in ('v139', '1.0.0', 'v1.01.0', 'v1.0', 'v1.0.0/..'):
        with pytest.raises(ValueError):
            display_version(invalid, BUILD)
    assert identity()['build'] == BUILD
