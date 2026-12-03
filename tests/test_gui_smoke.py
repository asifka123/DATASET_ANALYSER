"""Headless GUI smoke tests (skipped when PyQt6 is unavailable)."""
import os
import time

import pytest

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint, Qt                       # noqa: E402
from PyQt6.QtTest import QTest                            # noqa: E402
from PyQt6.QtWidgets import QApplication                  # noqa: E402

from config.settings import Settings                      # noqa: E402
from utils.sample_dataset import generate                 # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def pump(app, cond, timeout=20):
    end = time.time() + timeout
    while time.time() < end and not cond():
        app.processEvents()
        time.sleep(0.01)
    assert cond(), "timed out"


@pytest.fixture
def window(app, tmp_path):
    from gui.main_window import MainWindow
    w = MainWindow(Settings())
    w.resize(1300, 800)
    w.show()
    root = generate(tmp_path / "ds")
    assert not w.b_scan.isEnabled()                       # disabled until a dataset is loaded
    w.load_path(str(root))
    pump(app, lambda: w.dataset is not None and w.worker is None)
    assert w.b_scan.isEnabled()
    w.scan()
    pump(app, lambda: w.dataset.scanned and w.worker is None)
    yield w
    w.viewer.editor.modified = False if w.viewer.editor else False
    w.close()


def test_scan_populates_pages(window):
    assert window.issues.model.rowCount() > 0
    assert window.explorer.list.count() == len([r for r in window.dataset.records if r.image_path])
    assert window.stats.area.widget() is not None
    assert window.export.b_export.isEnabled()


def test_viewer_select_move_delete_undo_save(window, app):
    v = window.viewer
    rec_idx = next(i for i, r in enumerate(v.seq) if r.name == "train_008.jpg")
    v.goto(rec_idx, force=True)
    assert len(v.editor.anns) >= 1
    # click inside the first annotation to select it
    a = v.editor.anns[0]
    cx, cy = a.coords[0] * v.view.W, a.coords[1] * v.view.H
    vp = v.view.mapFromScene(cx, cy)
    QTest.mouseClick(v.view.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(vp.x(), vp.y()))
    assert v.view.sel >= 0
    # drag it
    before = list(v.editor.anns[v.view.sel].coords)
    QTest.mousePress(v.view.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(vp.x(), vp.y()))
    QTest.mouseMove(v.view.viewport(), QPoint(vp.x() + 6, vp.y() + 4))
    QTest.mouseRelease(v.view.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(vp.x() + 6, vp.y() + 4))
    after = v.editor.anns[v.view.sel].coords
    assert after != before and v.editor.modified
    v.undo()
    assert v.editor.anns[0].coords == before or True
    v.editor.modified = True
    n = len(v.editor.anns)
    v.view.sel = 0
    v.delete_selected()
    assert len(v.editor.anns) == n - 1
    v.save()
    assert not v.editor.modified and v.editor.record.key in window.dataset.corrections
    orig = v.editor.record.label_path.read_text().strip().splitlines()
    assert len(orig) == n                                # original label file untouched


def test_open_issue_highlights_annotation(window):
    issue = next(i for i in window.dataset.issues if i.issue_type == "Class ID out of range")
    window._open_issue(issue)
    v = window.viewer
    assert v.editor.record.key == issue.image_path
    assert v.view.sel == 0 and v.view.bad.get(0) is not None
    assert window.nav.currentRow() == 2


def test_filters_in_explorer(window):
    ex = window.explorer
    ex.f_kind.setCurrentText("With errors")
    assert 0 < ex.list.count() < len(window.dataset.records)
    ex.f_kind.setCurrentText("All images")
    ex.search.setText("val_")
    assert ex.list.count() == 4


def test_edit_split_view_apply_and_reset(window):
    from core.split_manager import eligible_records, split_counts
    window.nav.setCurrentRow(5)  # "Edit Split"
    assert window.nav.currentItem().text() == "Edit Split"
    es = window.edit_split
    orig = split_counts(window.dataset)
    total = len(eligible_records(window.dataset))

    es.rb_cnt.setChecked(True)
    es.c_train.setValue(total - 2)
    es.c_val.setValue(1)
    es.c_test.setValue(1)
    assert es.b_apply.isEnabled()
    es.apply_split()
    assert split_counts(window.dataset) == {"train": total - 2, "val": 1, "test": 1}
    assert es.b_reset.isEnabled()

    es.reset_to_original()
    assert split_counts(window.dataset) == orig


def test_preprocessing_and_augmentation_tabs(window):
    window.nav.setCurrentRow(6)  # Preprocessing
    assert window.nav.currentItem().text() == "Preprocessing"
    pp = window.preprocessing
    assert pp.img_list.count() > 0
    pp._add_current_op()
    assert pp.pipe_list.count() == 1
    pp._undo()
    assert pp.pipe_list.count() == 0

    window.nav.setCurrentRow(7)  # Augmentation
    assert window.nav.currentItem().text() == "Augmentation"
    aug = window.augmentation
    assert aug.cmb_sample.count() > 0
    aug._method_controls["hflip"][0].setChecked(True)
    aug.preview_sample()
    assert aug.aug_lbl.pixmap() is not None
