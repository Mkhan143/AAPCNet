"""Historical objective and a separately identified corrected alternative."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLossV1(nn.Module):
    def __init__(self, alpha=0.5, gamma=2, reduction='mean', eps=1e-8):
        super(FocalLossV1, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.eps = eps
        self.crit = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, logits, label):
        logits = logits.float()
        with torch.no_grad():
            alpha = torch.empty_like(logits).fill_(1 - self.alpha)
            alpha[label == 1] = self.alpha

        probs = torch.sigmoid(logits)
        probs = torch.clamp(probs, self.eps, 1-self.eps)  # Ensuring numerical stability
        pt = torch.where(label == 1, probs, 1 - probs)
        ce_loss = self.crit(logits, label.float())
        loss = (alpha * torch.pow(1 - pt, self.gamma) * ce_loss)
        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()
        return loss

class HistoricalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, smooth=1e-5, beta=0.5):
        super(HistoricalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smooth = smooth
        self.beta = beta
        self.focal_loss = FocalLossV1(alpha=alpha, gamma=gamma)

    def dice_loss(self, pred, mask):
        pred = torch.sigmoid(pred)
        intersection = (pred * mask).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + mask.sum(dim=(2, 3))
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice

    def tversky_loss(self, pred, mask):
        pred = torch.sigmoid(pred)
        tp = (pred * mask).sum(dim=(2, 3))
        fp = (pred * (1 - mask)).sum(dim=(2, 3))
        fn = ((1 - pred) * mask).sum(dim=(2, 3))
        tversky = (tp + self.smooth) / (tp + self.beta * fp + (1 - self.beta) * fn + self.smooth)
        return 1 - tversky

    def forward(self, pred, mask):
        weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
        focal = self.focal_loss(pred, mask)
        focal = (focal * weit).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

        dice = self.dice_loss(pred, mask)
        tversky = self.tversky_loss(pred, mask)
        #loss = self.alpha * focal + (1 - self.alpha) * tversky

        loss = self.alpha * focal + (1 - self.alpha) * (dice + tversky) / 2
        return loss.mean()

class CorrectedFocalTversky(nn.Module):
    """Pixelwise focal + Tversky; proposed corrected variant, not verified paper reproduction."""
    def __init__(self, alpha=0.5, beta=0.4, gamma=2., smooth=1e-5, boundary_weight=5.):
        super().__init__()
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.smooth, self.boundary_weight = smooth, boundary_weight
    def forward(self, logits, mask):
        p = logits.float().sigmoid()
        mask = mask.float()
        w = 1 + self.boundary_weight * (F.avg_pool2d(mask, 31, 1, 15) - mask).abs()
        pt = torch.where(mask == 1, p, 1-p)
        a = torch.where(mask == 1, self.alpha, 1-self.alpha)
        focal = a * (1-pt).pow(self.gamma) * F.binary_cross_entropy_with_logits(logits.float(), mask, reduction="none")
        focal = (w*focal).sum((2,3)) / w.sum((2,3))
        tp = (p*mask).sum((2,3)); fp = (p*(1-mask)).sum((2,3)); fn = ((1-p)*mask).sum((2,3))
        tv = 1 - (tp+self.smooth)/(tp+self.beta*fp+(1-self.beta)*fn+self.smooth)
        return (self.alpha*focal+(1-self.alpha)*tv).mean()

class PaperEquationLoss(nn.Module):
    """Reconstruction of Eqs. 19–21, not an authenticated historical training loss.

    Equation 20 uses alpha for FP and beta for FN (not beta and 1-beta).
    The paper does not specify the exact reduction/smoothing, so use a
    pixel-mean focal loss, per-image Tversky average and epsilon=1e-5.
    """
    def __init__(self, alpha=.5, beta=.4, gamma=2., eps=1e-5):
        super().__init__(); self.alpha=alpha; self.beta=beta; self.gamma=gamma; self.eps=eps
    def forward(self, logits, mask):
        logits=logits.float(); mask=mask.float()
        p=logits.sigmoid(); pt=torch.where(mask==1,p,1-p)
        at=torch.where(mask==1,self.alpha,1-self.alpha)
        focal=(at*(1-pt).pow(self.gamma)*F.binary_cross_entropy_with_logits(logits,mask,reduction="none")).mean()
        tp=(p*mask).sum((2,3)); fp=(p*(1-mask)).sum((2,3)); fn=((1-p)*mask).sum((2,3))
        tv=(1-(tp+self.eps)/(tp+self.alpha*fp+self.beta*fn+self.eps)).mean()
        return self.alpha*focal+(1-self.alpha)*tv

def make_loss(name):
    if name == "historical": return HistoricalLoss()
    if name == "corrected": return CorrectedFocalTversky()
    if name == "paper_equations": return PaperEquationLoss()
    raise ValueError(name)
