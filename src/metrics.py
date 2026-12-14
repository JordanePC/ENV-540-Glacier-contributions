"""Segmentation metrics."""
import numpy as np

from preprocessing import GLACIER_CLASS, NUM_CLASSES, CLASS_NAMES
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")


def confusion_matrix(pred, target, num_classes=NUM_CLASSES, mask=None):
    """Confusion matrix (rows = true class, columns = predicted class)."""
    pred, target = np.asarray(pred).ravel(), np.asarray(target).ravel()
    if mask is not None:
        m = np.asarray(mask).ravel()
        pred, target = pred[m], target[m]
    return np.bincount(target * num_classes + pred, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def iou_from_confusion(cm):
    """Per-class IoU = TP / (TP + FP + FN). NaN for classes absent from both."""
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return tp / denom


def class_metrics(cm):
    """Classification metrics from a confusion matrix (rows = true class,
    columns = predicted class), with the names used in the course:

    - precision (user's accuracy) = TP / pixels predicted as the class
      (1 - commission error)
    - recall (producer's accuracy) = TP / pixels of the class (1 - omission error)
    - f1: harmonic mean of precision and recall (= Dice = 2 IoU / (1 + IoU))
    - overall_accuracy (OA): share of correctly classified pixels
    - average_accuracy (AA): mean recall over the classes, sensitive to small classes
    - kappa: Cohen's kappa, agreement corrected for the agreement expected by chance

    Per-class values are arrays (NaN for a class absent from labels/predictions)."""
    cm = np.asarray(cm, dtype=float)
    tp, n_pred, n_true, n = np.diag(cm), cm.sum(0), cm.sum(1), cm.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        precision, recall = tp / n_pred, tp / n_true
        f1 = 2 * tp / (n_pred + n_true)
    oa = tp.sum() / n
    chance = (n_pred * n_true).sum() / n ** 2
    return dict(precision=precision, recall=recall, f1=f1, overall_accuracy=oa,
                average_accuracy=np.nanmean(recall), kappa=(oa - chance) / (1 - chance))


def summarize(cms):
    """Metrics from a list of per-image confusion matrices.

    - glacier_iou: IoU of the glacier class with pixels pooled over all images
    - glacier_iou_mean_img: mean over images of the per-image glacier IoU
      (the "mIoU for the glacier class" of the project statement)
    - miou: mean IoU over the 4 classes (pooled)
    - accuracy: pixel accuracy (pooled), = overall accuracy
    - glacier precision / recall / F1, average accuracy, kappa: see class_metrics
    """
    total = np.sum(cms, axis=0)
    ious = iou_from_confusion(total)
    per_img = [iou_from_confusion(cm)[GLACIER_CLASS] for cm in cms]
    cl = class_metrics(total)
    return dict(
        glacier_iou=float(ious[GLACIER_CLASS]),
        glacier_iou_mean_img=float(np.nanmean(per_img)),
        miou=float(np.nanmean(ious)),
        accuracy=float(np.trace(total) / total.sum()),
        glacier_precision=float(cl["precision"][GLACIER_CLASS]),
        glacier_recall=float(cl["recall"][GLACIER_CLASS]),
        glacier_f1=float(cl["f1"][GLACIER_CLASS]),
        average_accuracy=float(cl["average_accuracy"]),
        kappa=float(cl["kappa"]),
        iou_per_class=[float(v) for v in ious],
        precision_per_class=[float(v) for v in cl["precision"]],
        recall_per_class=[float(v) for v in cl["recall"]],
        confusion_matrix=total.astype(int).tolist(),
    )


def plot_confusion_matrix(cm, path, title="", class_names=None):
    """Save a confusion matrix figure, row-normalized (= recall per true
    class), with the raw pixel counts written in each cell."""
    names = class_names or CLASS_NAMES
    cm = np.asarray(cm)
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]:.1e})", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
