import torch
import torch.nn.functional as F

METRICS = ['dice', 'iou', 'accuracy', 'sensitivity', 'specificity', 'precision']


def confusion(logits, y_true):
    # If binary, use masks
    if logits.shape[1] == 1:
        pred, true = logits > 0, y_true > 0.5
    else:
        C = logits.shape[1]
        pred = F.one_hot(logits.argmax(1), C).permute(0, 3, 1, 2).bool()
        true = F.one_hot(y_true.long(), C).permute(0, 3, 1, 2).bool()
    dims = (0, 2, 3)
    tp = (pred & true).sum(dims)
    fp = (pred & ~true).sum(dims)
    fn = (~pred & true).sum(dims)
    tn = (~pred & ~true).sum(dims)
    return torch.stack([tp, fp, fn, tn]).cpu().double()


def metrics(counts, eps=1e-8):
    tp, fp, fn, tn = counts
    m = {
        'dice': 2 * tp / (2 * tp + fp + fn + eps),
        'iou': tp / (tp + fp + fn + eps),
        'accuracy': (tp + tn) / (tp + fp + fn + tn + eps),
        'sensitivity': tp / (tp + fn + eps),
        'specificity': tn / (tn + fp + eps),
        'precision': tp / (tp + fp + eps),
    }
    return {k: v.mean().item() for k, v in m.items()}


@torch.no_grad()
def evaluate(model, loader, device, loss_fn=None):
    model.eval()
    counts, loss = 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        counts = counts + confusion(logits, y)
        if loss_fn is not None:
            loss += loss_fn(logits, y).item() / len(loader)
    model.train()
    return metrics(counts), loss


@torch.no_grad()
def evaluate_native(model, dataset, device):
    """Metrics at the original image resolution: logits are upsampled (bilinear) to the native
    label size and, if the dataset provides a field-of-view mask, only pixels inside it count."""
    return metrics(collect_counts(model, dataset, device)['native_fov'][0.5])


def _counts(pred, true, region):
    return torch.stack([(pred & true & region).sum(), (pred & ~true & region).sum(),
                        (~pred & true & region).sum(), (~pred & ~true & region).sum()]).double()[:, None]


@torch.no_grad()
def collect_counts(model, dataset, device, thresholds=(0.5,), modes=('native_fov',)):
    """Confusion counts (tp, fp, fn, tn) pooled over the whole split, for several evaluation
    variants and probability thresholds from a single forward pass per image.

    Modes:
      native_fov    logits upsampled (bilinear) to the native label size, FOV pixels only  <- report protocol
      native_whole  native size, every pixel (identical to native_fov when there is no FOV mask)
      model_whole   model input resolution, every pixel (what `evaluate` / train.py 'metrics' does)
      model_fov     model input resolution, FOV mask resized (nearest) to it
    Returns {mode: {threshold: counts tensor of shape (4, 1)}}.
    """
    model.eval()
    out = {m: {t: 0 for t in thresholds} for m in modes}
    cuts = {t: torch.logit(torch.tensor(float(t))).item() for t in thresholds}  # p > t  <=>  logit > logit(t)
    for i in range(len(dataset)):
        x, y = dataset[i]
        label, fov = dataset.native(i)
        logits = model(x[None].to(device)).cpu()
        native_logits = F.interpolate(logits, size=label.shape, mode='bilinear', align_corners=False)[0, 0]
        true_native = label > 0.5
        true_model = y[0] > 0.5
        fov_native = torch.ones_like(true_native) if fov is None else fov
        fov_model = (torch.ones_like(true_model) if fov is None else
                     F.interpolate(fov[None, None].float(), size=true_model.shape, mode='nearest')[0, 0] > 0.5)
        for t, c in cuts.items():
            for m in modes:
                if m == 'native_fov':
                    out[m][t] = out[m][t] + _counts(native_logits > c, true_native, fov_native)
                elif m == 'native_whole':
                    out[m][t] = out[m][t] + _counts(native_logits > c, true_native, torch.ones_like(true_native))
                elif m == 'model_whole':
                    out[m][t] = out[m][t] + _counts(logits[0, 0] > c, true_model, torch.ones_like(true_model))
                elif m == 'model_fov':
                    out[m][t] = out[m][t] + _counts(logits[0, 0] > c, true_model, fov_model)
                else:
                    raise ValueError(m)
    model.train()
    return out


def print_table(title, results):
    print(f'\n{title}')
    print(' | '.join(f'{k:>11}' for k in METRICS))
    print(' | '.join(f'{results[k]:>11.4f}' for k in METRICS))
