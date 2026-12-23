"""Excluding the first frame and choosing the number of OD reference frames."""
import json
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pandas as pd
import pytest
import tifffile

pytest.importorskip('torch')

from biofilm_embeddings.gui.state import DEFAULTS, AppState  # noqa: E402
from biofilm_embeddings.gui.tabs import run as R  # noqa: E402


def test_worker_drops_first_frame_and_uses_reference_count(tmp_path):
    texture = np.random.default_rng(0).normal(0, 0.004, (128, 128))
    files = []
    for t in range(7):
        frame = 0.8 - 0.005 * t + texture
        if t == 0:
            frame = frame - 0.25
        if t >= 4:
            frame[40:80, 40:80] -= 0.3
        files.append(str(tmp_path / f'A1_02_1_1_Bright Field_{t + 1:03d}.tif'))
        tifffile.imwrite(files[-1], np.round(frame * 65535).astype(np.uint16))

    def run(name, wellFiles, **kw):
        out = tmp_path / name / 'processedImages'
        out.mkdir(parents=True)
        params = {**DEFAULTS, 'blockDiam': 31, 'downsample': 1, 'saveOverlays': False, **kw}
        row = R._processOneWell(str(tmp_path), str(out), 'A1_02', wellFiles, params)
        assert row['status'] == 'done', row
        return tifffile.imread(row['processed']), pd.read_csv(row['biomass'])

    skipped, bSkip = run('skip', files, skipFirstFrame=True, blankNFrames=2)
    cut, bCut = run('cut', files[1:], blankNFrames=2)
    _, bFive = run('five', files[1:])
    assert skipped.shape[0] == 6 and list(bSkip['frame']) == list(range(6))
    np.testing.assert_array_equal(skipped, cut)
    pd.testing.assert_frame_equal(bSkip, bCut)
    assert not np.allclose(bCut['biomass'], bFive['biomass'])


def test_resume_treats_old_runs_as_defaults():
    current = R._extractRunParams(DEFAULTS)
    old = {k: v for k, v in current.items() if k not in R._paramDefaults}
    assert json.dumps(current)
    assert R._paramsMatch(old, current)
    assert not R._paramsMatch(old, {**current, 'skipFirstFrame': True})
    assert not R._paramsMatch(old, {**current, 'blankNFrames': 3})
    assert not R._paramsMatch({}, current)


def test_parameters_tab_controls():
    from PySide6.QtWidgets import QApplication
    from biofilm_embeddings.gui.tabs.parameters import ParametersTab
    app = QApplication.instance() or QApplication([])
    assert app is not None
    state = AppState()
    tab = ParametersTab(state)
    assert not tab.skipFirstFrame.isChecked() and tab.blankNFrames.value() == 5
    tab.skipFirstFrame.setChecked(True)
    tab.blankNFrames.setValue(3)
    assert state.get('skipFirstFrame') is True and state.get('blankNFrames') == 3
    state.from_dict({'skipFirstFrame': False, 'blankNFrames': 8})
    tab.refreshFromState()
    assert not tab.skipFirstFrame.isChecked() and tab.blankNFrames.value() == 8
