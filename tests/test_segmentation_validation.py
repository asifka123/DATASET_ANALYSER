from config.settings import Settings
from core.annotation_validator import validate_annotation
from models.issue import IssueType as T, Severity
from tests.conftest import types
from utils.label_utils import parse_line

S = Settings()


def check(line, classes=3, size=(640, 480)):
    return validate_annotation(parse_line(line, 1), "segmentation", classes, S, size)


def test_valid_polygon():
    assert check("0 0.2 0.2 0.6 0.2 0.6 0.7 0.2 0.7") == []


def test_polygon_with_insufficient_points():
    assert check("0 0.2 0.2 0.5 0.5")[0][0] == T.FEW_POINTS
    assert check("0 0.2 0.2")[0][0] == T.FEW_POINTS
    assert check("0")[0][0] == T.MISSING_COORDS


def test_odd_number_of_coordinates():
    assert T.ODD_COORDS in [f[0] for f in check("0 0.2 0.2 0.6 0.2 0.6 0.7 0.2")]


def test_polygon_invalid_coordinates():
    assert check("0 0.2 0.2 1.6 0.2 0.6 0.7")[0][0] == T.COORD_OUT_OF_RANGE
    assert check("0 0.2 nan 0.6 0.2 0.6 0.7")[0][0] == T.NON_FINITE
    assert check("0 0.2 abc 0.6 0.2 0.6 0.7")[0][0] == T.MALFORMED_LINE
    assert check("0 0.2 0.2 5e9 0.2 0.6 0.7")[0][0] in (T.COORD_OUT_OF_RANGE,)


def test_zero_area_and_size_warnings():
    assert T.ZERO_AREA in [f[0] for f in check("0 0.1 0.1 0.2 0.2 0.3 0.3")]
    tiny = check("0 0.1 0.1 0.101 0.1 0.1 0.101")
    assert tiny[0][:2] == (T.TINY_POLYGON, Severity.WARNING)
    big = check("0 0.0 0.0 1.0 0.0 1.0 1.0 0.0 1.0")
    assert big[0][:2] == (T.LARGE_POLYGON, Severity.WARNING)


def test_invalid_class_in_polygon():
    assert check("5 0.2 0.2 0.6 0.2 0.6 0.7")[0][0] == T.CLASS_OUT_OF_RANGE


def test_segmentation_dataset_detected(make_ds):
    ds = make_ds({"train/a": "0 0.2 0.2 0.6 0.2 0.6 0.7 0.2 0.7\n",
                  "train/b": "1 0.1 0.1 0.5 0.1 0.5 0.5\n"})
    assert ds.fmt == "segmentation" and not ds.fmt_mixed
    assert not [i for i in ds.issues if i.severity == Severity.ERROR]


def test_mixed_formats_reported(make_ds):
    ds = make_ds({"train/a": "0 0.5 0.5 0.2 0.2\n1 0.5 0.5 0.1 0.1\n",
                  "train/b": "0 0.2 0.2 0.6 0.2 0.6 0.7 0.2 0.7\n"})
    assert ds.fmt_mixed and ds.fmt == "detection"
    assert T.MIXED_FORMAT in types(ds)
    assert T.FORMAT_MISMATCH in types(ds, "b.jpg")
