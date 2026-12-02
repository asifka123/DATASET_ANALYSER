# EMBSYS DATASET ANALYSER

Offline Windows desktop tool (Python 3.11 + PyQt6) to **validate, inspect, correct and export YOLO
detection and segmentation datasets** before training. No cloud, no API, no AI models required.

## Install & run (Windows)

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```
Or just double-click **`run_windows.bat`** (creates the virtual environment on first launch).
`python main.py path\to\dataset` opens a dataset directly.

> Linux/macOS also work. On Linux prefer `opencv-python-headless` instead of `opencv-python`
> (the full build ships its own Qt plugins that can clash with PyQt6).

## Quick start

1. Generate a demo dataset with deliberate errors:
   `python -m utils.sample_dataset sample_data` (add `--seg` for segmentation, `--no-errors` for a clean one).
2. **Select Dataset** → pick the folder → **Scan Dataset**.
3. Review **Issues** (double-click an issue to jump to the annotation), fix labels in the
   **Annotation Viewer**, then **Export** a cleaned dataset and/or Excel/HTML reports.

Supported layouts: `images/{train,val,test}` + `labels/...`, Roboflow-style `{train,valid,test}/{images,labels}`,
a flat folder, or anything you point at manually (**Dataset setup**, also offered if no `data.yaml`/structure is found).
`data.yaml` paths (including `../train/images` quirks) and `names` as list or dict are handled.

## Features
| Area | What it does |
|---|---|
| Loader | data.yaml + auto layout detection, manual folders/class names, splits optional |
| File checks | missing label/image, empty labels (allowed/warning/error), unreadable images, unsupported formats, duplicate filenames, structure problems |
| Detection checks | 5 values, integer class in range, finite numeric coords, center 0-1, w/h > 0 and ≤ 1, box outside image, tiny / huge boxes (warnings) |
| Segmentation checks | class, even coordinate count, ≥ 3 points, coords 0-1, zero area (OpenCV), tiny / huge polygons (warnings), renderability |
| Format detection | auto detection / manual override, mixed formats reported per file and per line |
| Duplicates | exact (SHA-256) and optional near (perceptual hash, Strict/Balanced/Sensitive); compare cards, choose which to keep, CSV export; nothing is ever deleted |
| Viewer | boxes, masks, outlines, class labels with stable colours, zoom/pan/fit, keyboard navigation, click-select, jump to issues |
| Correction | change class, delete, move/resize boxes (drag or numeric), drag polygon vertices, undo/redo, explicit Save |
| Explorer | lazy, cached thumbnails; filters (errors, warnings, empty, missing label, invalid, class, split) + filename search; context menu exclude/include |
| Issues | sortable/filterable table, CSV export, double-click → viewer |
| Statistics | counts per split/class, resolutions, box/mask size distributions, 4 Matplotlib charts |
| Export | cleaned dataset copy with corrections applied, preview, new data.yaml + summary; Excel (6 sheets) and standalone HTML reports |
| Settings | dirs, format, severities, duplicate threshold, size warnings, theme (JSON in `%APPDATA%\DatasetQualityChecker`) |

### Keyboard shortcuts (Annotation Viewer)
`←/→` or `A/D` previous/next · `Home/End` first/last · `+ / -` zoom · `F` fit · `0` 100% · `N` next issue ·
`Del` delete annotation · `Ctrl+Z / Ctrl+Y` undo/redo · `Ctrl+S` save. Mouse wheel zooms, right-drag pans.

## Safety model
* The original dataset is **never modified**. Saved corrections go to a working copy in
  `%APPDATA%\DatasetQualityChecker\working\<dataset>\` and are restored automatically next time the dataset is opened.
* Export refuses to write into the source dataset or into a folder that already contains `images/` or `labels/`.
* Duplicates are only *marked*; they are skipped on export when "Exclude duplicate images" is on.
* Missing-label images that are exported (when errors are not excluded) get an empty label file (background).

## Architecture
```
main.py                 entry point
config/settings.py      Settings dataclass + JSON persistence
models/                 Issue/Severity, Annotation, Dataset/ImageRecord/DuplicateGroup
core/                   (no Qt) dataset_loader, file_scanner, annotation_validator, annotation_editor,
                        duplicate_detector, statistics, issue_manager, export_manager, report_generator
utils/                  file/label/yaml/image helpers, sample_dataset generator, CancelFlag
gui/                    main_window (nav, toolbar, background tasks) + one module per page, workers.py (QThread)
tests/                  pytest suite (backend + headless GUI smoke tests)
```
The GUI only calls `core/`; long operations (load, scan, duplicate detection, export, reports) run in a
`TaskWorker(QThread)` with progress and a cancel flag (`ScanCancelled`).

## Tests
```bash
pytest
```
Test datasets are generated on the fly (temp folders, synthetic images). GUI tests run with `QT_QPA_PLATFORM=offscreen`.

## Known limitations
* Only YOLO `.txt` labels (no COCO/VOC/OBB). Image-list `.txt` entries in data.yaml are not followed.
* Near-duplicate comparison is O(n²) (vectorised); fine for tens of thousands of images, slow beyond that.
  Exact duplicates in a near group are collapsed to one representative.
* Polygon vertices can be dragged/moved but not added or removed; a new annotation can't be drawn.
* Corrections are per image and saved to the working copy; they are not merged back into the source dataset (use Export).
* The Windows launcher and visual theme were verified headless (offscreen Qt) on Linux; not run on a Windows desktop here.
