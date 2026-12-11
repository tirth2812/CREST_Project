#!/usr/bin/env python3
"""CREST research graphs from recorded training logs and report tables.

Uses original epoch measurements. A centered moving average changes only the
visual trend line: translucent raw measurements always remain visible.
No model runs, invented training epochs, or fabricated results are used.

Usage:
    py -m pip install numpy matplotlib
    py make_crest_graphs.py
    py make_crest_graphs.py --search "C:\\Do_Not_Delete_PLC\\Conference"
    py make_crest_graphs.py --search "C:\\Do_Not_Delete_PLC\\Conference" --search "C:\\Do_Not_Delete_PLC\\CREST_YOLO26" --window 5
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

try:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter
except ImportError:
    print("Missing library. Install with: py -m pip install numpy matplotlib")
    raise SystemExit(1)

HERE = Path(__file__).resolve().parent
NAVY = "#172B4D"
BLUE = "#2563EB"
TEAL = "#0891B2"
GREEN = "#14866D"
AMBER = "#DE8E2E"
RED = "#C54C58"
GRAY = "#96A4B8"
INK = "#263548"
GRID = "#E1E8F0"
PALETTE = [BLUE, TEAL, GREEN, AMBER, RED]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.titlesize": 21,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "none",
    "grid.color": GRID,
    "grid.alpha": 0.8,
})

MANIFEST = []
SOURCE_LOG = []
WARNINGS = []

# Parse training CSV columns while reading; retain missing numbers as NaN.
def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        # Ultralytics CSVs sometimes contain spaces around column names.
        fields = {str(k).strip(): [] for k in (reader.fieldnames or []) if k is not None}
        seen_row = False
        for row in reader:
            seen_row = True
            for orig_name, val in row.items():
                if orig_name is None:
                    continue
                k = orig_name.strip()
                try:
                    fields[k].append(float((val or "").strip()))
                except (ValueError, AttributeError):
                    fields[k].append(float("nan"))
    if not seen_row:
        return None
    return {k: np.asarray(v, dtype=float) for k, v in fields.items()}

# Return the first available metric column among known alternative names.
def value(data, *candidates):
    for k in candidates:
        if k in data:
            return np.asarray(data[k], dtype=float)
    return None

# Recognize a detector training log by its metrics or losses.
def is_detector(data):
    return any("mAP50" in k or "box_loss" in k for k in data)

# Recognize classification logs by their accuracy or loss columns.
def is_classifier(data):
    return any("accuracy_top1" in k or k == "train/loss" for k in data)

# Classify a saved training log by model generation and task.
def identify_log(path: Path, data):
    s = str(path).lower().replace("-", "_").replace(" ", "_")
    if "yolo11" in s or "v11" in s or "11n_" in s:
        version = "YOLO11"
    elif "yolo26" in s or "conference" in s or "crest_yolo26" in s:
        version = "YOLO26"
    else:
        return None
    if any(w in s for w in ("empty_object", "emptyobj", "empty_obj", "object_classifier")):
        model = "EMPTY_OBJECT"
    elif any(w in s for w in ("x_no_x", "marking", "medium_focus", "no_x", "symbol", "verifier")):
        model = "X_NO_X"
    elif any(w in s for w in ("pallet", "detector", "localizer")):
        model = "PALLET"
    elif is_detector(data):
        model = "PALLET"
    else:
        return None
    if model == "PALLET" and not is_detector(data):
        return None
    if model != "PALLET" and not is_classifier(data):
        return None
    return version + "_" + model

# Search for results.csv without descending into dataset image trees.
def discover_logs(roots):
    skip = {"images", "labels", "__pycache__", ".git", "site_packages", "venv",
            ".venv", "dataset", "datasets", "node_modules", "runs_cache"}
    found = defaultdict(list)
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            WARNINGS.append("Search folder not found: " + str(root))
            continue
        for directory, subdirs, files in os.walk(root):
            subdirs[:] = [d for d in subdirs if d.lower() not in skip]
            for name in files:
                if name.lower() != "results.csv":
                    continue
                path = Path(directory) / name
                try:
                    data = read_csv(path)
                    if data is None:
                        continue
                    kind = identify_log(path, data)
                    if kind:
                        found[kind].append((path, data))
                        print("  Found", kind, "->", path)
                    else:
                        WARNINGS.append("Unassigned training CSV: " + str(path))
                except Exception as exc:
                    WARNINGS.append("Could not read " + str(path) + ": " + str(exc))
    return found

# Choose the longest available epoch record and flag ambiguous alternatives.
def select_logs(roots):
    defaults = {
        "YOLO26_PALLET": HERE / "data" / "yolo26_detector_results.csv",
        "YOLO11_PALLET": HERE / "data" / "yolo11_detector_report_table18.csv",
        "YOLO11_EMPTY_OBJECT": HERE / "data" / "yolo11_empty_object_report_table19.csv",
        "YOLO11_X_NO_X": HERE / "data" / "yolo11_x_no_x_report_table20.csv",
    }
    logs = {}
    for kind, path in defaults.items():
        if path.exists():
            data = read_csv(path)
            if data is not None:
                logs[kind] = (path, data)
    for kind, items in discover_logs(roots).items():
        # Prefer the longest intact epoch record when several training runs exist.
        items.sort(key=lambda pair: len(next(iter(pair[1].values()))), reverse=True)
        if kind in logs:
            bundled_path, bundled_data = logs[kind]
            n_bundled = len(next(iter(bundled_data.values())))
            n_new = len(next(iter(items[0][1].values())))
            # Use actual file found on the computer if it has at least as many epochs.
            if n_new < n_bundled:
                WARNINGS.append("Kept bundled " + kind + " data (" + str(n_bundled) +
                                " epochs) rather than shorter found CSV " + str(items[0][0]))
                continue
        logs[kind] = items[0]
        if len(items) > 1:
            WARNINGS.append("Multiple logs found for " + kind + "; selected " +
                            str(items[0][0]) + ". Verify it is the intended run.")
    for kind, (path, data) in sorted(logs.items()):
        epochs = value(data, "epoch")
        epoch_count = len(epochs) if epochs is not None else len(next(iter(data.values())))
        SOURCE_LOG.append(kind + ": " + str(path) + " (" + str(epoch_count) + " epochs)")
    return logs

# Compute a centered moving average without filling missing epochs with fabricated values.
def smooth(y, window):
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(y).astype(float)
    # Centered moving average, with no invented interpolated epochs.
    weights = np.ones(max(1, min(int(window), len(y))), dtype=float)
    num = np.convolve(np.where(np.isfinite(y), y, 0.), weights, mode="same")
    den = np.convolve(valid, weights, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)

# Initialize a plot with consistent titles, labels and style.
def setup(title, subtitle, ylabel, xlabel="Epoch"):
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.suptitle(title, x=0.085, y=0.962, ha="left", fontsize=22,
                 fontweight="bold", color=NAVY)
    fig.text(0.085, 0.902, subtitle, fontsize=11, color="#62748A", va="top")
    fig.subplots_adjust(left=0.09, right=0.95, bottom=0.18, top=0.79)
    ax.set_ylabel(ylabel, labelpad=11, fontweight="medium")
    ax.set_xlabel(xlabel, labelpad=10, fontweight="medium")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=8)
    return fig, ax

# Record source context on the figure.
def footer(fig, text):
    fig.text(0.085, 0.065, text, color="#6F7F90", fontsize=9.4, va="top")

# Write the generated chart to the output directory.
def save(fig, out_dir, basename, description, source):
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / (basename + ".png")
    svg = out_dir / (basename + ".svg")
    fig.savefig(png, dpi=250)
    fig.savefig(svg)
    plt.close(fig)
    MANIFEST.append({"chart": str(png), "description": description,
                     "source": source, "svg": str(svg)})
    print("  Created", png.name)

# Adjust axis labels and limits for readable charts.
def tidy_y(ax, vals, percent=False):
    clean = np.concatenate([np.asarray(v, dtype=float)[np.isfinite(v)] for v in vals if len(v)])
    if not len(clean):
        return
    low, high = float(clean.min()), float(clean.max())
    width = max(high - low, 0.03 if percent else 0.05 * max(abs(high), 0.1))
    pad = width * 0.12
    if percent:
        ax.set_ylim(max(0., low - pad), min(1.02, high + pad))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    else:
        ax.set_ylim(max(0., low - pad) if low >= 0 else low - pad, high + pad)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))

# Draw epoch-wise curves for available metrics.
def line_chart(out_dir, filename, title, subtitle, xlabel, ylabel,
               x, series, source, window=5, percent=False, raw=True):
    fig, ax = setup(title, subtitle, ylabel, xlabel)
    y_sets = []
    for i, (label, y, color) in enumerate(series):
        y = np.asarray(y, dtype=float)
        if y.size != len(x):
            continue
        if percent and np.nanmax(y) > 1.2:
            y = y / 100.
        if raw:
            ax.plot(x, y, color=color, alpha=.26, linewidth=1.2, zorder=2)
            avg = smooth(y, window)
            ax.plot(x, avg, color=color, linewidth=2.8, label=label,
                    solid_capstyle="round", zorder=4)
            y_sets.append(y)
        else:
            ax.plot(x, y, color=color, linewidth=2.8, label=label,
                    marker="o", markersize=3, zorder=3)
            y_sets.append(y)
    if not y_sets:
        plt.close(fig)
        return
    ax.set_xlim(float(np.nanmin(x)), float(np.nanmax(x)))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=True))
    tidy_y(ax, y_sets, percent)
    if len(series) >= 2:
        ax.legend(loc="upper right", frameon=False, ncol=min(2,len(series)), fontsize=11)
    detail = "Raw epoch values: faint lines. Trend: centered %d-epoch moving average." % window if raw else "Exact recorded values."
    footer(fig, detail + "  Source: " + source)
    save(fig, out_dir, filename, title, source)

# Compare reported values without inventing missing measurements.
def bar_chart(out_dir, filename, title, subtitle, labels, values, ylabel,
              source, colors=None, labels_as_percent=False, notes="", max_y=None):
    vals = np.asarray(values, dtype=float)
    fig, ax = setup(title, subtitle, ylabel, "")
    x = np.arange(len(vals))
    palette = colors or [PALETTE[i % len(PALETTE)] for i in range(len(vals))]
    bars = ax.bar(x, vals, width=0.58, color=palette, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    lim = max_y or float(np.max(vals)*1.18)
    ax.set_ylim(0, lim)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(axis="y", zorder=0)
    for b, v in zip(bars, vals):
        annotation = "%.2f%%" % v if labels_as_percent else ("%.2f" % v if v < 20 else "%.1f" % v)
        ax.text(b.get_x()+b.get_width()/2, v + lim*0.018, annotation,
                ha="center", va="bottom", fontsize=12, fontweight="bold", color=NAVY)
    footer(fig, notes + ("  " if notes else "") + "Source: " + source)
    save(fig, out_dir, filename, title, source)

# Draw grouped percentage comparisons.
def grouped_percent(out_dir, filename, title, subtitle, groups, names, series, source, notes=""):
    fig, ax = setup(title, subtitle, "Percent (%)", "")
    n = len(groups)
    x = np.arange(n, dtype=float)
    width = 0.76/len(series)
    for i,(label,vals,color) in enumerate(series):
        positions = x - .38 + width*(i + .5)
        b = ax.bar(positions, vals, width=width*.91, label=label, color=color, zorder=3)
        for rect, v in zip(b,vals):
            ax.text(rect.get_x()+rect.get_width()/2, float(v)+1.3,
                    "%.2f%%" % float(v), ha="center", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0,112)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.legend(loc="upper left", bbox_to_anchor=(0,1.13), ncol=len(series), frameon=False, fontsize=11)
    footer(fig, notes + " Source: " + source)
    save(fig, out_dir, filename, title, source)

# Show the recorded train, validation and test dataset counts.
def stacked_datasets(out_dir):
    fig, ax = setup("YOLO26 dataset splits", "Image counts; detector has multiple pallet boxes per frame.",
                    "Number of images", "")
    names = ["Pallet detector", "EMPTY / OBJECT", "X / NO_X"]
    splits = [(80,114,168),(10,30,30),(10,4,24)]
    bottom = np.zeros(3)
    for values,label,color in zip(splits,["Train","Validation","Test"],[BLUE,TEAL,AMBER]):
        vals=np.asarray(values,dtype=float)
        b=ax.bar(np.arange(3),vals,bottom=bottom,color=color,label=label,width=.55,zorder=3)
        for rect,v in zip(b,vals):
            if v>=9:
                ax.text(rect.get_x()+rect.get_width()/2,rect.get_y()+rect.get_height()/2,
                        str(int(v)),ha="center",va="center",color="white",fontsize=12,fontweight="bold")
        bottom+=vals
    ax.set_xticks(np.arange(3));ax.set_xticklabels(names)
    ax.set_ylim(0,250)
    ax.legend(loc="upper left",ncol=3,frameon=False,bbox_to_anchor=(0,1.11))
    footer(fig,"Detector labels: 761 train / 106 validation / 105 test = 972 boxes. Source: Report Table 4.")
    save(fig,out_dir,"01_yolo26_dataset_splits","YOLO26 dataset splits","Report Table 4")

# Draw a matrix with its original count values.
def heatmap(out_dir,filename,title,subtitle,matrix,rowlabels,collabels,source):
    a=np.asarray(matrix,dtype=int)
    fig,ax=setup(title,subtitle,"Actual label","Predicted label")
    fig.subplots_adjust(left=0.18, right=0.88)
    im=ax.imshow(a,cmap="Blues",vmin=0,vmax=max(float(a.max()),1),aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(collabels)),collabels,fontsize=13)
    ax.set_yticks(range(len(rowlabels)),rowlabels,fontsize=13)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            ax.text(j,i,str(a[i,j]),ha="center",va="center",fontsize=22,
                    fontweight="bold",color="white" if a[i,j] > a.max()*.5 else NAVY)
    cbar=fig.colorbar(im,ax=ax,fraction=.04,pad=.04)
    cbar.set_label("Number of crops",rotation=270,labelpad=18)
    footer(fig,"Counts reproduce the recorded test confusion matrix; no model predictions were fabricated. Source: "+source)
    save(fig,out_dir,filename,title,source)

# Generate detector learning curves from recorded metrics.
def draw_detector_training(kind,log,dest,window):
    source_path, data = log
    label = "YOLO11" if "YOLO11" in kind else "YOLO26"
    source = ("Report Appendix A, Table 18" if label == "YOLO11" else "CREST training results.csv")
    xs=value(data,"epoch")
    if xs is None: xs=np.arange(1,len(next(iter(data.values())))+1,dtype=float)
    m50=value(data,"metrics/mAP50(B)","metrics/mAP50")
    m95=value(data,"metrics/mAP50-95(B)","metrics/mAP50-95")
    pr=value(data,"metrics/precision(B)","metrics/precision")
    re=value(data,"metrics/recall(B)","metrics/recall")
    if m50 is not None and m95 is not None:
        subtitle = ("Original training-validation split; not the separate 36-frame laboratory test."
                    if label == "YOLO26" else
                    "Original YOLO11 training-validation split; not its 5-frame held-out test.")
        line_chart(dest,"01_map_by_epoch",label+" pallet detector | training validation mAP",
            subtitle,"Epoch","mAP",
            xs,[("mAP50",m50,BLUE),("mAP50-95",m95,TEAL)],source,window,percent=True)
    if pr is not None and re is not None:
        line_chart(dest,"02_precision_recall_by_epoch",label+" pallet detector | epoch metrics",
            "Epoch-by-epoch validation precision and recall.","Epoch","Metric",
            xs,[("Precision",pr,BLUE),("Recall",re,AMBER)],source,window,percent=True)
    for key,title,candidates,color in [
        ("03_train_box_loss","Training box loss",("train/box_loss",),BLUE),
        ("04_train_cls_loss","Training classification loss",("train/cls_loss",),TEAL),
        ("05_train_dfl_or_l1_loss","Training DFL or L1 loss",("train/dfl_loss","train/l1_loss"),AMBER),
    ]:
        y=value(data,*candidates)
        if y is not None:
            actual_name="DFL" if "train/dfl_loss" in data and "dfl_or_l1" in key else "L1" if "l1_loss" in data and "dfl_or_l1" in key else ""
            real_title=label+" pallet detector | "+("Training "+actual_name+" loss" if actual_name else title)
            line_chart(dest,key,real_title,"Training loss from recorded per-epoch data.","Epoch","Loss",
                       xs,[("Training",y,color)],source,window)
    for key,desc,train_key,val_key,color in [
        ("06_box_train_vs_val","Box loss","train/box_loss","val/box_loss",BLUE),
        ("07_classification_train_vs_val","Classification loss","train/cls_loss","val/cls_loss",GREEN),
        ("08_l1_or_dfl_train_vs_val","L1 / DFL loss","train/l1_loss","val/l1_loss",AMBER),
    ]:
        if train_key in data and val_key in data:
            line_chart(dest,key,label+" pallet detector | "+desc,
                       "Training and validation losses shown on identical epoch axis.","Epoch","Loss",
                       xs,[("Train",data[train_key],color),("Validation",data[val_key],RED)],
                       source,window)
    lr=value(data,"lr/pg0","lr/pg1")
    if lr is not None:
        line_chart(dest,"09_learning_rate",label+" detector | logged learning rate",
            "Actual optimizer learning-rate schedule (no artificial smoothing).","Epoch","Learning rate",
            xs,[("Learning rate",lr,BLUE)],source,window,raw=False)

# Generate classifier learning curves from recorded metrics.
def draw_classifier_training(kind,log,dest,window):
    source_path,data=log
    label = "YOLO11" if kind.startswith("YOLO11") else "YOLO26"
    category = "EMPTY / OBJECT" if "EMPTY_OBJECT" in kind else "X / NO_X"
    source = ("Report Appendix A, Table " + ("19" if "EMPTY_OBJECT" in kind else "20")
              if label == "YOLO11" else "Lab results.csv: "+str(source_path))
    x=value(data,"epoch")
    if x is None: x=np.arange(1,len(next(iter(data.values())))+1,dtype=float)
    train=value(data,"train/loss")
    val=value(data,"val/loss")
    acc=value(data,"metrics/accuracy_top1","metrics/accuracy_top1(B)","metrics/top1")
    if train is not None and val is not None:
        line_chart(dest,"01_train_vs_val_loss",label+" "+category+" | training and validation loss",
                   "Reported training run; loss on actual epoch measurements.","Epoch","Loss",
                   x,[("Training loss",train,BLUE),("Validation loss",val,TEAL)],source,window)
    else:
        for key,y,color in [("train_loss",train,BLUE),("validation_loss",val,TEAL)]:
            if y is not None:
                line_chart(dest,"01_"+key,label+" "+category+" | "+key.replace("_"," "),
                           "Reported training run.","Epoch","Loss",x,[(key,y,color)],source,window)
    if acc is not None:
        line_chart(dest,"02_top1_validation_accuracy",label+" "+category+" | validation top-1",
                   "Training-run validation accuracy, not held-out test accuracy.","Epoch","Top-1 accuracy",
                   x,[("Top-1",acc,GREEN)],source,window,percent=True)

# Visualize the documented evaluation metrics separately from training curves.
def draw_report_metrics(out):
    ds=out/"07_Report_Comparisons"
    stacked_datasets(ds)
    bar_chart(ds,"02_detector_annotated_boxes","YOLO26 detector | annotated pallet boxes",
              "Manual YOLO labels across training, validation, and test frames.",
              ["Train (80 frames)","Validation (10)","Test (10)"],[761,106,105],
              "Bounding boxes","Report Table 4",[BLUE,TEAL,AMBER])
    grouped_percent(ds,"03_yolo26_detector_36_frame_validation_test","YOLO26 | detector validation versus test",
          "Separate 36-frame laboratory recordings; 216 annotated pallets in each.",
          ["Precision","Recall","F1-score"],None,
          [("Validation",[98.58,96.30,97.42],BLUE),("Test",[100,95.37,97.63],TEAL)],
          "Report Table 6","36 frames in each evaluation; this chart does not include detector mAP.")
    grouped_percent(ds,"04_yolo26_classifier_accuracy","YOLO26 | classification accuracy",
          "Conditional crop-level accuracy; missed detections are excluded from denominators.",
          ["EMPTY / OBJECT","X / NO_X"],None,
          [("Validation",[99.07,83.33],BLUE),("Test",[99.06,90.71],TEAL)],
          "Report Table 7","Val: 214/216 and 120/144. Test: 210/212 and 127/140.")
    grouped_percent(ds,"05_yolo26_marking_macro_metrics","YOLO26 marking | macro-averaged metrics",
          "Macro precision, recall and F1; per-class errors remain important.",
          ["Macro precision","Macro recall","Macro F1"],None,
          [("Validation",[83.99,83.33,83.25],BLUE),("Test",[91.51,90.52,90.63],TEAL)],
          "Report Table 8","Separate 36-frame crop evaluations; not a model retraining comparison.")
    bar_chart(ds,"06_yolo26_empty_validation_macro","YOLO26 EMPTY / OBJECT | validation macro metrics",
          "Macro-averaged precision, recall and F1 on annotated validation crops.",
          ["Macro precision","Macro recall","Macro F1"],[98.65,99.31,98.97],
          "Percent (%)","Report Table 8",[BLUE,TEAL,GREEN],labels_as_percent=True,max_y=110)
    heatmap(ds,"07_yolo26_marking_test_confusion","YOLO26 X / NO_X | test confusion matrix",
            "140 evaluated crops: X is REJECTED, tick / NO_X is ACCEPTED.",
            [[57,11],[2,70]],["X (reject)","Tick (accept)"],["X (reject)","Tick (accept)"],
            "Report Figure 14")
    bar_chart(ds,"08_voting_per_pass","Three-view voting | accuracy per physical pass",
          "Voting decisions, evaluated per pass (not per image).",
          ["Validation (9/10)","Test (8/8)"],[90,100],"Pass accuracy (%)",
          "Report Table 9",[BLUE,TEAL],labels_as_percent=True,
          notes="Small sample sizes. No consistent improvement established.",max_y=112)
    bar_chart(ds,"09_single_frame_accuracy","Single-frame marking | accuracy per image",
          "Single-image predictions, not directly comparable as percentages to pass-level results.",
          ["Validation (28/30)","Test (23/24)"],[93.33,95.83],"Image accuracy (%)",
          "Report Table 9",[BLUE,TEAL],labels_as_percent=True,max_y=112)
    bar_chart(ds,"10_integrated_latency","CREST integrated runtime | frame-processing latency",
          "Measured across 275 frames; frame read to displayed label only.",
          ["Median","Mean","95th percentile"],[128.63,130.54,157.11],"Latency (ms)",
          "Report Table 10",[TEAL,BLUE,AMBER],
          notes="Throughput 7.03 FPS. Excludes camera exposure and multi-view decision delay.")
    grouped_percent(ds,"11_yolo11_vs_yolo26_detector","YOLO11 vs YOLO26 | detector held-out results",
          "Descriptive comparison only: different datasets and different test sizes.",
          ["Precision","Recall","F1-score"],None,
          [("YOLO11 (30 pallets)",[88.24,100,93.75],BLUE),
           ("YOLO26 (216 pallets)",[100,95.37,97.63],TEAL)],
          "Report Table 11","YOLO11: 5 frames. YOLO26: 36 frames. Not a controlled model-only comparison.")
    bar_chart(ds,"12_yolo11_vs_yolo26_marking_test","YOLO11 vs YOLO26 | held-out marking accuracy",
          "Different held-out samples; do not attribute differences only to model generation.",
          ["YOLO11 (10 samples)","YOLO26 (24 samples)"],[100,95.83],"Accuracy (%)",
          "Report Table 13",[BLUE,TEAL],labels_as_percent=True,max_y=112)
    grouped_percent(ds,"13_benchmark_coco_map","Standardized benchmark | COCO mAP50-95",
          "Reported external standardized benchmark, NOT CREST conveyor performance.",
          ["COCO mAP50-95"],None,
          [("YOLO11n",[39.5],BLUE),("YOLO26n",[40.9],TEAL)],
          "Report Table 14","Standardized benchmark values only.")
    for filename,title,vals,unit,explain in [
        ("14_benchmark_parameters","Standardized benchmark | detector parameters",[2.6,2.4],"Parameters (million)","Reported external benchmark values."),
        ("15_benchmark_gflops","Standardized benchmark | GFLOPs",[6.5,5.5],"GFLOPs","Reported external benchmark values."),
        ("16_benchmark_cpu_latency","Standardized benchmark | CPU ONNX latency",[56.1,38.9],"Latency (ms)","CPU benchmark, not CREST RTX 5090 runtime."),
        ("17_benchmark_t4_latency","Standardized benchmark | T4 TensorRT latency",[1.5,1.7],"Latency (ms)","YOLO11n is faster in this specific T4 benchmark."),
    ]:
        bar_chart(ds,filename,title,"YOLO11n and YOLO26n from standardized benchmarks, not the CREST experiment.",
            ["YOLO11n","YOLO26n"],vals,unit,"Report Table 14",[BLUE,TEAL],notes=explain)

# Copy available reference figures rather than synthesize missing evidence.
def copy_reference_images(out):
    folder=HERE/"reference_originals"
    if not folder.exists(): return
    dest=out/"08_Original_Reference_Plots"
    dest.mkdir(exist_ok=True,parents=True)
    for source in sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}):
        target=dest/source.name
        shutil.copy2(source,target)
        MANIFEST.append({"chart":str(target),
                         "description":"Original reference plot from supplied files - not regenerated from CSV",
                         "source":"Original CREST project ZIP or report figure ZIP (name identifies provenance)",
                         "svg":""})

# Save the figure manifest, source notes and archive.
def write_report_and_zip(out,logs,window):
    info=out/"README_READ_FIRST.txt"
    msg=[
        "CREST - Graphs for YOLO11 and YOLO26",
        "======================================",
        "",
        "Charts generated from genuine saved training records and report tables.",
        "A %d-epoch centered moving average is used for appearance ONLY." % window,
        "Original epoch measurements are overlaid as faint lines; no epochs or results are invented.",
        "Every chart has a high-resolution PNG and an SVG version, except unchanged reference PNGs.",
        "",
        "DATA SOURCES",
        *SOURCE_LOG,
        "",
        "REPORTED EVALUATION SOURCES",
        "CREST Project Report, Tables 4, 6-11, 13-14, and Figure 14.",
        "YOLO26 detector learning curve: results.csv is the TRAINING validation split,",
        "not the independently evaluated 36-frame validation experiment in Table 6.",
        "YOLO11 detector, EMPTY/OBJECT and X/NO_X epoch arrays: report Appendix A, Tables 18-20.",
        "",
        "IMPORTANT LIMITATIONS",
        "- YOLO26 classifier per-epoch training curves require actual classification results.csv",
        "  files from the lab. They are omitted rather than fabricated when unavailable.",
        "- Detector PR/confidence curves are copied unchanged from original Ultralytics PNGs:",
        "  raw confidence-threshold sweep data were not supplied for regeneration.",
        "- YOLO11 vs YOLO26 experiments used different data and test sizes.",
        "- Voting is per physical pass, single-frame accuracy is per image.",
        "- Classification crop accuracy is conditional on detected/evaluated crops.",
        "- No overall system-routing accuracy was measured.",
        "- The 7.03 FPS runtime is not the requested 30 FPS camera acquisition rate.",
        "",
        "NOTES",
        "- Open PNG images directly in PowerPoint; SVG files are useful for scaling.",
        "- 08_Original_Reference_Plots contains unmodified original evidence.",
        "- See graph_manifest.csv for the source of every chart.",
    ]
    if WARNINGS:msg += ["", "WARNINGS",*WARNINGS]
    info.write_text("\n".join(msg)+"\n",encoding="utf-8")
    with (out/"graph_manifest.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["png_path","svg_path","title","source"])
        for item in MANIFEST:
            w.writerow([str(Path(item["chart"]).relative_to(out)),
                        str(Path(item["svg"]).relative_to(out)) if item["svg"] else "",
                        item["description"],item["source"]])
    archive=out.parent/(out.name+".zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file(): z.write(p,arcname=str(p.relative_to(out.parent)))
    return archive

# Collect source logs and generate the research figures.
def main():
    p=argparse.ArgumentParser(description="CREST publication-ready graphs from real training logs")
    p.add_argument("--search",action="append",default=[],metavar="FOLDER",
                   help="Lab folder to scan recursively for Ultralytics results.csv (repeatable)")
    p.add_argument("--out",default=str(HERE/"CREST_All_Model_Graphs"),help="Output folder")
    p.add_argument("--window",type=int,default=5,help="Centered moving average window (3, 5, 7...)")
    opts=p.parse_args()
    if opts.window<1 or opts.window>21:
        p.error("--window must be between 1 and 21")
    out=Path(opts.out).expanduser().resolve()
    out.mkdir(exist_ok=True,parents=True)
    print("CREST graph generator | window",opts.window)
    logs=select_logs(opts.search)
    for kind,(path,data) in sorted(logs.items()):
        dest=out/(("01_" if kind=="YOLO26_PALLET" else
                  "02_" if kind=="YOLO26_EMPTY_OBJECT" else
                  "03_" if kind=="YOLO26_X_NO_X" else
                  "04_" if kind=="YOLO11_PALLET" else
                  "05_" if kind=="YOLO11_EMPTY_OBJECT" else "06_")+kind)
        print("\nGenerating",kind)
        if "PALLET" in kind:
            draw_detector_training(kind,(path,data),dest,opts.window)
        else:
            draw_classifier_training(kind,(path,data),dest,opts.window)
    print("\nGenerating report-verified results and comparisons")
    draw_report_metrics(out)
    copy_reference_images(out)
    archive=write_report_and_zip(out,logs,opts.window)
    print("\nDONE:",archive)
    print("PNG/JPG charts:",len(MANIFEST))
    print("SVG charts:",sum(1 for i in MANIFEST if i["svg"]))
    if WARNINGS:
        print("Warnings:")
        for w in WARNINGS:print(" -",w)

if __name__=="__main__":
    main()
