from config.settings import Settings
from core.annotation_validator import validate_annotation
from models.issue import IssueType as T, Severity
from tests.conftest import types
from utils.label_utils import parse_line

S = Settings()


def check(line, classes=3, size=(640, 480)):
    return validate_annotation(parse_line(line, 1), "detection", classes, S, size)


def test_valid_detection_annotation():
    assert check("0 0.5 0.5 0.3 0.4") == []


def test_invalid_class_id():
    assert check("7 0.5 0.5 0.3 0.4")[0][0] == T.CLASS_OUT_OF_RANGE
    assert check("1.5 0.5 0.5 0.3 0.4")[0][0] == T.INVALID_CLASS_ID
    assert check("-1 0.5 0.5 0.3 0.4")[0][0] == T.CLASS_OUT_OF_RANGE


def test_invalid_bbox_coordinates():
    assert check("0 1.5 0.5 0.3 0.4")[0][0] == T.COORD_OUT_OF_RANGE
    assert check("0 0.5 0.5 0 0.4")[0][0] == T.INVALID_SIZE
    assert check("0 0.5 0.5 1.5 0.4")[0][0] == T.INVALID_SIZE
    assert check("0 0.5 x 0.3 0.4")[0][0] == T.MALFORMED_LINE
    assert check("0 0.5 0.5 0.3")[0][0] == T.MALFORMED_LINE
    assert check("0 nan 0.5 0.3 0.4")[0][0] == T.NON_FINITE
    assert check("0 inf 0.5 0.3 0.4")[0][0] == T.NON_FINITE


def test_bbox_outside_image():
    f = check("0 0.9 0.5 0.3 0.3")
    assert f[0][0] == T.BBOX_OUTSIDE and f[0][1] == Severity.ERROR


def test_small_and_large_boxes_are_warnings():
    assert check("0 0.5 0.5 0.002 0.002")[0][:2] == (T.TINY_BBOX, Severity.WARNING)
    assert check("0 0.5 0.5 0.99 0.99")[0][:2] == (T.LARGE_BBOX, Severity.WARNING)


def test_empty_label_file(make_ds):
    ds = make_ds({"train/a": ""})
    assert T.EMPTY_LABEL in types(ds)
    issue = next(i for i in ds.issues if i.issue_type == T.EMPTY_LABEL)
    assert issue.severity == Severity.WARNING


def test_empty_label_can_be_allowed(tmp_path, settings):
    from core.dataset_loader import load_dataset
    from core.file_scanner import scan_dataset
    from tests.conftest import build
    ds = load_dataset(build(tmp_path / "d", {"train/a": ""}))
    settings.empty_label_severity = "allowed"
    scan_dataset(ds, settings)
    assert T.EMPTY_LABEL not in types(ds)


def test_scan_reports_line_numbers(make_ds):
    ds = make_ds({"train/a": "0 0.5 0.5 0.2 0.2\n1 2.0 0.5 0.2 0.2\n"})
    bad = [i for i in ds.issues if i.severity == Severity.ERROR]
    assert len(bad) == 1 and bad[0].line_number == 2 and bad[0].class_id == 1


def test_dataset_with_empty_classes(make_ds):
    ds = make_ds({"train/a": "0 0.5 0.5 0.2 0.2\n"}, names=())
    assert T.NO_CLASS_NAMES in types(ds)
    assert not [i for i in ds.issues if i.severity == Severity.ERROR]
    ds2 = make_ds({"train/a": "0 0.5 0.5 0.2 0.2\n"}, names=("a", "b"))
    assert T.UNUSED_CLASS in types(ds2)
