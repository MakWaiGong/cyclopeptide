"""Standalone, explicitly labelled orientation-conditioned vector field.

Labels are supplied by the caller, not inferred or interpreted as CIP R/S.
The field is a geometric prototype, not a chemical validity test or a network
integration. Each row gives one unique center and three ordered neighbors.
"""

import math

import torch


def chiral_vector_field(coords, tetrahedra, sign, eps=1e-8):
    """Return ``(velocity[N,3], valid[K])`` for ordered tetrahedra [K,4].

    ``coords`` is finite floating [N,3] (N>0); indices and orientation labels
    are torch.long on the same device, with signs in {-1,0,1}. Each index in a
    row is distinct and each center occurs at most once. ``eps`` is a positive
    finite Python number. A row is valid exactly when its label is nonzero,
    its RMS center-neighbor distance L exceeds eps, and the magnitude of its
    dimensionless oriented area exceeds eps. Invalid rows contribute zero.

    For valid rows, add sign * L * cross((b-d)/L, (c-d)/L) at the
    center only. Under an improper orthogonal transform the input signs must
    also change sign for the vector field to transform as a polar vector. The
    discrete validity masks create threshold discontinuities; the field is
    differentiable in coordinates away from those thresholds. Extremely large
    finite inputs whose required output is not representable are rejected.
    """
    if not isinstance(coords, torch.Tensor):
        raise TypeError('coords must be a Tensor')
    if not coords.is_floating_point():
        raise TypeError('coords must have floating dtype')
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] == 0:
        raise ValueError('coords must have shape [N,3] with N>0')
    if not torch.isfinite(coords).all().item():
        raise ValueError('coords must be finite')
    for value, name in ((tetrahedra, 'tetrahedra'), (sign, 'sign')):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f'{name} must be a Tensor')
        if value.dtype != torch.long:
            raise TypeError(f'{name} must have dtype torch.long')
        if value.device != coords.device:
            raise ValueError(f'{name} must be on the coords device')
    if tetrahedra.ndim != 2 or tetrahedra.shape[1] != 4:
        raise ValueError('tetrahedra must have shape [K,4]')
    k = tetrahedra.shape[0]
    if sign.shape != (k,):
        raise ValueError('sign must have shape [K]')
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError('eps must be a positive finite number')
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError('eps must be a positive finite number')
    if tetrahedra.numel():
        if ((tetrahedra < 0) | (tetrahedra >= coords.shape[0])).any().item():
            raise ValueError('tetrahedra contains an out-of-range index')
        sorted_rows = tetrahedra.sort(dim=1).values
        if (sorted_rows[:, 1:] == sorted_rows[:, :-1]).any().item():
            raise ValueError('tetrahedron indices must be distinct')
        if torch.unique(tetrahedra[:, 0]).numel() != k:
            raise ValueError('each center must be unique')
    if ((sign < -1) | (sign > 1)).any().item():
        raise ValueError('sign values must be -1, 0, or 1')

    # Select labelled rows before any geometry, avoiding 0 * inf for ignored
    # extreme finite values. A zero dependency keeps empty results differentiable.
    velocity = coords * 0
    valid = torch.zeros(k, dtype=torch.bool, device=coords.device)
    labeled = torch.nonzero(sign != 0, as_tuple=True)[0]
    if not labeled.numel():
        return velocity, valid
    rows = tetrahedra[labeled]
    points = coords[rows]
    # Rescaling before differences avoids overflow for large finite coordinates.
    scale = points.abs().amax(dim=(1, 2))
    safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = points / safe_scale[:, None, None]
    offsets = q[:, 1:] - q[:, :1]
    relative_l = torch.linalg.vector_norm(offsets.reshape(-1, 9), dim=1) / math.sqrt(3)
    length = safe_scale * relative_l
    if not torch.isfinite(length).all().item():
        raise ValueError('geometry length is not representable in coords dtype')
    sized = length > eps
    safe_l = torch.where(sized, relative_l, torch.ones_like(relative_l))
    u = (q[:, 1] - q[:, 3]) / safe_l[:, None]
    v = (q[:, 2] - q[:, 3]) / safe_l[:, None]
    normal = torch.linalg.cross(u, v, dim=1)
    area = torch.linalg.vector_norm(normal, dim=1)
    good = sized & (area > eps)
    valid[labeled] = good
    # Index before multiplication so no invalid geometry is multiplied by zero.
    chosen = torch.nonzero(good, as_tuple=True)[0]
    vectors = normal[chosen] * sign[labeled[chosen], None].to(coords.dtype) * length[chosen, None]
    if not torch.isfinite(vectors).all().item():
        raise ValueError('geometry vector is not representable in coords dtype')
    velocity = velocity.index_add(0, rows[chosen, 0], vectors)
    return velocity, valid
