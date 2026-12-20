
import torch
import torch.nn as nn

from src.fisher.fisher_utils import vmf_loss as fisher_NLL
from src.fisher.fisher_utils import fisher_CE, fisher_entropy
from src.fisher.fisher_utils import batch_torch_A_to_R

# matrices batch*3*3
# both matrix are orthogonal rotation matrices
# out theta between 0 to 180 degree batch
class GeodesicLoss(nn.Module):
    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, m1, m2):
        m = torch.bmm(m1, m2.transpose(1,2)) # batch*3*3
        
        cos = (  m[:,0,0] + m[:,1,1] + m[:,2,2] - 1 )/2        
        theta = torch.acos(torch.clamp(cos, -1+self.eps, 1-self.eps))
         
        return torch.mean(theta)


class FisherMatrixLoss(nn.Module):
    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, m1, m2):
        gt, out = m1, m2
        losses, pred_orth = fisher_NLL(out, gt, overreg=1.025)  # negative log likelihood (NLL) loss
        # losses = fisher_CE(out, gt)  # cross entropy (CE) loss (inferior to NLL reported by FisherMatch)

        return torch.mean(losses)  # the loss value is a negative float number


########################################################################################################
# Route 1: K-view consistency training.
#
# The dataset hands over K differently augmented views of the same face. Each
# view is predicted independently, the views are fused on SO(3), and the loss
# asks for two things at once:
#
#   L = L_fuse(R_bar, R_gt)  +  lambda * L_compact(R_1..R_K, R_bar)
#
#   * L_fuse     -- the fused rotation must be right;
#   * L_compact  -- the views must agree, i.e. the spread around the fused
#                   rotation is penalised. Without it the views are only
#                   pushed to be individually correct, which is exactly the
#                   single-view objective again.
#
# This works because the K views are *different inputs*: the gradient
# dL/dtheta = sum_k (dR_k/dtheta)^T dL/dR_k differs per view, so the model is
# pushed to be invariant rather than to collapse. (Replacing the K views by K
# models would give each arm the same gradient and collapse instead.)
########################################################################################################

class _ProcrustesSTE(torch.autograd.Function):
    """Project a batch of matrices onto SO(3): forward is the exact Procrustes
    solution of  argmin_R ||R - M||_F , backward is the identity.

    The exact SVD backward has a 1/(s_i^2 - s_j^2) term that blows up when the
    singular values coincide -- which is precisely the collapsed configuration
    the compactness term is fighting against. Straight-through keeps training
    stable; for small spreads the Procrustes Jacobian is close to the identity
    anyway.
    """

    @staticmethod
    def forward(ctx, M):
        U, _, Vh = torch.linalg.svd(M.float())
        det = torch.det(U @ Vh)
        D = torch.eye(3, device=M.device, dtype=U.dtype).expand_as(M).clone()
        D[:, 2, 2] = det.sign()
        return (U @ D @ Vh).to(M.dtype)

    @staticmethod
    def backward(ctx, grad):
        return grad


def project_to_so3(M, ste=True):
    """Chordal (Frobenius) mean: project matrices onto SO(3) with an SVD.

    ``ste=True`` uses a straight-through estimator. That is a good approximation
    when the inputs are already rotations (the Procrustes Jacobian is then close
    to the identity), which is the case for the geodesic route.

    It is *wrong* when the inputs are Fisher parameters A: the mode of Fisher(A)
    is invariant to the scale of A, so the true Jacobian has no radial
    component, while the identity backward happily pushes ||A|| up -- which
    inflates the normaliser log c(A) and diverges. Use ``ste=False`` there so
    autograd uses the exact SVD derivative.
    """
    if ste:
        return _ProcrustesSTE.apply(M)
    U, _, Vh = torch.linalg.svd(M.float())
    det = torch.det(U @ Vh)
    D = torch.eye(3, device=M.device, dtype=U.dtype).expand_as(M).clone()
    D[:, 2, 2] = det.sign()
    return (U @ D @ Vh).to(M.dtype)


def _geodesic(m1, m2, eps=1e-7):
    """Angle (radians) between batches of rotation matrices, shape (...,)."""
    m = m1.transpose(-2, -1) @ m2
    cos = (m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2] - 1) / 2
    return torch.acos(torch.clamp(cos, -1 + eps, 1 - eps))


def unmirror_views(pred, flip_from=None):
    """Map the mirrored views back into the original frame: R -> S R S.

    ``flip_from`` is the first view index that was horizontally mirrored by the
    dataset (``None`` disables the operation). S = diag(-1, 1, 1), and
    S R S is exactly "negate yaw and roll", i.e. the rotation expressed in the
    un-mirrored frame.
    """
    if flip_from is None or flip_from <= 0:
        return pred
    S = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=pred.device, dtype=pred.dtype))
    return torch.cat([pred[:, :flip_from], S @ pred[:, flip_from:] @ S], 1)


class GeodesicLossRouteK(nn.Module):
    """Geodesic loss for K augmented views of the same image (route 1).

    Three terms, all geodesic distances on SO(3):

    1. fused       d(R_bar, R_gt)                 -- R_bar = Procrustes mean of the views
    2. compact     d(R_k, R_bar), averaged over k -- view agreement (weight lam)
    3. per-view    d(R_k, R_gt),  averaged over k -- direct supervision (weight beta)

    The third term has the same functional form as the second one but measures
    against the label, so it corrects every view directly instead of only through
    the 1/K-averaged fused mean. ``beta=0`` disables it and reproduces the
    original two-term loss exactly. Unlike the compactness term it is always a
    plain (non-squared) distance, whatever ``square`` says, so that ``beta=1``
    keeps the same scale as the fused term.

    The fused rotation is the Procrustes projection of the mean view rotation.
    Its backward uses a straight-through estimator: the views are already
    rotations, so the Procrustes Jacobian is close to 1/K * identity, and the
    exact SVD derivative would blow up exactly at the collapsed configuration
    (identical views) that the compactness term drives towards.

    Parameters
    ----------
    K : int
        Number of views; the prediction tensor is expected as (B, K, 3, 3).
    lam : float
        Weight of the compactness (view agreement) term. 0 recovers "average
        the views and compare to GT" with no diversity pressure.
    square : bool
        If True the compactness term uses the squared geodesic distance
        (a variance penalty); otherwise the plain mean distance (radians),
        which keeps it on the same scale as the fused term so that lam ~ O(1)
        is meaningful. Default False.
    beta : float
        Weight of the per-view supervision term ``mean_k d(R_k, R_gt)``. It has
        the same functional form as the compactness term, but its reference is
        the *label* instead of the fused prediction, so it supervises every view
        directly (including the common-mode error that the 1/K-averaged fused
        term corrects only weakly). Being a supervised quantity it lives on the
        same scale as the fused term, hence the default weight 1.0 rather than a
        searched lam-like value; ``beta=0`` recovers the original two-term loss
        exactly.
    """

    def __init__(self, K=2, lam=0.5, square=False, eps=1e-7, flip_equivariant=False,
                 beta=1.0):
        super().__init__()
        self.K = K
        self.lam = lam
        self.square = square
        self.eps = eps
        self.beta = float(beta)
        # views [K//2:] were horizontally mirrored by the dataset; un-mirror their
        # predictions (S R S) before fusing, which turns the compactness term into
        # an explicit flip-equivariance constraint.
        self.flip_from = (K // 2) if flip_equivariant else None
        # components of the most recent forward pass (detached), for logging/ablation
        self.last_parts = {}

    def forward(self, gt, pred):
        # gt: (B, 3, 3) ; pred: (B, K, 3, 3)
        pred = pred.reshape(-1, self.K, 3, 3).float()
        gt = gt.reshape(-1, 3, 3).float()
        # this un-mirroring must happen before any comparison with gt: the mirrored
        # views are brought back into the original frame (S R S) first, otherwise
        # the per-view term below would supervise them against the wrong target
        pred = unmirror_views(pred, self.flip_from)

        R_bar = project_to_so3(pred.mean(1))            # chordal mean of the view rotations
        loss_fuse = _geodesic(R_bar, gt, self.eps).mean()

        dist = _geodesic(pred, R_bar[:, None], self.eps)  # (B, K)
        loss_compact = (dist ** 2).mean() if self.square else dist.mean()

        # per-view supervision: same form as the compactness term, but each view is
        # compared with the label rather than with the fused prediction. It always
        # uses the plain (non-squared) distance, so beta=1 keeps it on the same
        # scale as the fused term regardless of `square`, which stays a property of
        # the compactness term only.
        dist_gt = _geodesic(pred, gt[:, None], self.eps)  # (B, K)
        loss_view = dist_gt.mean()

        self.last_parts = {'fuse': loss_fuse.detach(),
                           'compact': loss_compact.detach(),
                           'view': loss_view.detach()}

        return loss_fuse + self.lam * loss_compact + self.beta * loss_view


class FisherMatrixLossRouteK(nn.Module):
    """Matrix-Fisher loss for K augmented views of the same image (route 1).

    Each view predicts a Fisher parameter A_k. The K predictive distributions are
    combined by the product rule -- the product of matrix-Fisher densities is
    again matrix-Fisher with summed parameters -- so the fused parameter is
    ``A_bar = sum_k A_k / beta``. Dividing by ``beta`` keeps the fused
    concentration on the scale the single-view head was trained for; with the
    default ``beta = K`` the fusion is the *mean* of the parameters.

    Loss = NLL(A_bar, R_gt) + lam * mean_k d(mode(A_k), mode(A_bar))

    ``fuse_mode`` selects how the K views are combined:

    ``average``
        ``A_bar = sum_k A_k / beta`` then one NLL. Product-of-experts fusion.
    ``split``
        mean of the per-view NLLs (each view gets 1/K of the gradient).
    ``split_sum``
        sum of the per-view NLLs -- the control for that 1/K dilution.
    ``entropy_view``
        per-view NLLs weighted per sample by ``softmax(-fisher_entropy(A_k) / tau)``,
        i.e. views whose predicted distribution is more concentrated are trusted
        more.
    ``entropy_fuse``
        entropy-weighted fusion ``A_bar = sum_k w_k A_k`` (w sums to 1) then one
        NLL on the fused distribution.

    ``use_compact`` adds ``lam * mean_k d(mode(A_k), mode(A_bar))`` on top
    (off by default so the fusion variants can be compared on their own).
    """

    def __init__(self, K=2, lam=0.5, beta=None, square=False, overreg=1.025, eps=1e-7,
                 fuse_mode="average", tau=0.5, entropy_detach=True, use_compact=False,
                 flip_equivariant=False):
        super().__init__()
        self.K = K
        self.lam = lam
        self.beta = float(K) if beta is None else float(beta)
        self.square = square
        self.overreg = overreg
        self.eps = eps
        # split | split_sum | average | entropy_view | entropy_fuse
        self.fuse_mode = fuse_mode
        self.tau = tau
        self.entropy_detach = entropy_detach
        self.use_compact = use_compact
        # mirrored views are brought back with the same congruence A -> S A S,
        # which is how the Fisher parameter of a mirrored distribution transforms
        self.flip_from = (K // 2) if flip_equivariant else None

    # ------------------------------------------------------------------ utils
    def _entropy_weights(self, A):
        """Per-view confidence weights from the Fisher entropy.

        A: (B, K, 3, 3) -> w: (B, K) with sum_k w_k = 1, and the raw entropies.

        ``fisher_entropy`` returns H - log(2*pi^2); since softmax is invariant to
        a constant shift it only needs the *differences* between the views of one
        sample. Lower entropy = more concentrated = more confident, hence the
        minus sign with tau: w = softmax(-H / tau).

        The weights are detached by default. Letting gradients flow into them
        would let the model buy weight by inflating its own entropy, and it
        would drag the expensive implicit-differentiation graph of bingham_dF
        into the loss.
        """
        B, K = A.shape[:2]
        if self.entropy_detach:
            with torch.no_grad():
                H = fisher_entropy(A.reshape(B * K, 9)).reshape(B, K)
        else:
            H = fisher_entropy(A.reshape(B * K, 9)).reshape(B, K)
        return torch.softmax(-H / self.tau, dim=1), H

    def _compactness(self, pred, R_bar):
        R_views = project_to_so3(pred.reshape(-1, 3, 3), ste=False).reshape(-1, self.K, 3, 3)
        dist = _geodesic(R_views, R_bar[:, None], self.eps)
        return (dist ** 2).mean() if self.square else dist.mean()

    def forward_v1(self, gt, pred):  # not optimal choice for the fisher Matrix loss
        # gt: (B, 3, 3) ; pred: (B, K, 9) or (B, K, 3, 3)
        pred = pred.reshape(-1, self.K, 3, 3).float()
        gt = gt.reshape(-1, 3, 3).float()

        A_bar = pred.sum(1) / self.beta
        A_bar = A_bar.reshape(-1, 9)

        losses, R_bar = fisher_NLL(A_bar, gt, overreg=self.overreg)
        loss_fuse = torch.mean(losses)

        # compactness in rotation space: modes of the views vs the fused mode.
        # ste=False: the exact SVD gradient, which respects the scale invariance
        # of the Fisher mode (see project_to_so3).
        R_views = project_to_so3(pred.reshape(-1, 3, 3), ste=False).reshape(-1, self.K, 3, 3)
        R_bar_p = project_to_so3(A_bar.reshape(-1, 3, 3), ste=False)
        dist = _geodesic(R_views, R_bar_p[:, None], self.eps)
        loss_compact = (dist ** 2).mean() if self.square else dist.mean()

        return loss_fuse + self.lam * loss_compact

    def forward_v2(self, gt, pred):  # still worse than GeodesicLossRouteK
        # gt: (B, 3, 3) ; pred: (B, K, 9) or (B, K, 3, 3)
        pred = pred.reshape(-1, self.K, 3, 3).float()
        gt = gt.reshape(-1, 3, 3).float()

        A_bar = pred.sum(1) / self.beta
        A_bar = A_bar.reshape(-1, 9)

        losses, R_bar = fisher_NLL(A_bar, gt, overreg=self.overreg)
        loss_fuse = torch.mean(losses)

        R_views_list = [ batch_torch_A_to_R(pred[:,k_id,:,:]) for k_id in range(self.K) ]
        R_views = torch.stack(R_views_list, dim=1)  # (B, K, 3, 3)
        dist = _geodesic(R_views, R_bar[:, None], self.eps)
        loss_compact = (dist ** 2).mean() if self.square else dist.mean()

        return loss_fuse + self.lam * loss_compact

    def forward_v3(self, gt, pred):  # still worse than GeodesicLossRouteK
        # gt: (B, 3, 3) ; pred: (B, K, 9) or (B, K, 3, 3)
        pred = pred.reshape(-1, self.K, 3, 3).float()
        gt = gt.reshape(-1, 3, 3).float()

        A_bar = pred.sum(1) / self.beta
        A_bar = A_bar.reshape(-1, 9)

        losses, R_bar = fisher_NLL(A_bar, gt, overreg=self.overreg)
        loss_fuse = torch.mean(losses)

        loss_compact_list = [ fisher_NLL(pred[:,k_id,:,:], R_bar)[0] for k_id in range(self.K) ]
        loss_compact = sum(loss_compact_list).mean() * (1.0 / self.K)

        return loss_fuse + self.lam * loss_compact

    def forward(self, gt, pred):
        # gt: (B, 3, 3) ; pred: (B, K, 9) or (B, K, 3, 3)
        pred = pred.reshape(-1, self.K, 3, 3).float()
        gt = gt.reshape(-1, 3, 3).float()
        pred = unmirror_views(pred, self.flip_from)

        R_bar = None

        if self.fuse_mode == "split":
            # per-view NLL, averaged: each view gets 1/K of the gradient
            losses = [fisher_NLL(pred[:, k], gt, overreg=self.overreg)[0] for k in range(self.K)]
            loss_fuse = torch.stack(losses, 1).mean()

        elif self.fuse_mode == "split_sum":
            # Control for the 1/K dilution: same as split but summed, so every
            # view gets the full gradient (like K=1 training on a K-times batch).
            losses = [fisher_NLL(pred[:, k], gt, overreg=self.overreg)[0] for k in range(self.K)]
            loss_fuse = torch.stack(losses, 1).sum(1).mean()

        elif self.fuse_mode == "average":
            A_bar = pred.sum(1) / self.beta
            losses, R_bar = fisher_NLL(A_bar.reshape(-1, 9), gt, overreg=self.overreg)
            loss_fuse = torch.mean(losses)

        elif self.fuse_mode == "entropy_view":
            # entropy-weighted per-view NLL: trust the confident views
            w, _ = self._entropy_weights(pred)
            losses = torch.stack([fisher_NLL(pred[:, k], gt, overreg=self.overreg)[0] for k in range(self.K)], 1)
            loss_fuse = (w * losses).sum(1).mean()

        elif self.fuse_mode == "entropy_fuse":
            # entropy-weighted fusion of the parameters, then one NLL on it
            w, _ = self._entropy_weights(pred)
            A_bar = (w[..., None, None] * pred).sum(1)  # weights sum to 1 -> weighted mean
            losses, R_bar = fisher_NLL(A_bar.reshape(-1, 9), gt, overreg=self.overreg)
            loss_fuse = torch.mean(losses)

        else:
            raise ValueError(f'unknown fuse_mode: {self.fuse_mode}')

        if self.use_compact and self.lam > 0:
            if R_bar is None:
                R_bar = project_to_so3(pred.sum(1) / self.beta, ste=False)
            loss_fuse = loss_fuse + self.lam * self._compactness(pred, R_bar)

        return loss_fuse

