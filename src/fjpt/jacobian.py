"""Host projection hooks, unmixed Jacobian identification, and layer-trusted rank-K waves."""

from contextlib import contextmanager
from dataclasses import dataclass
import errno
import fcntl
import math
import mmap
import os
from pathlib import Path
import weakref

import torch
from torch import nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

from proposal_filter import rms


@dataclass
class Matrix:
    name: str
    parameter: torch.Tensor
    transposed: bool
    rows: slice
    cols: slice
    scale: torch.Tensor
    master: torch.Tensor
    fb: torch.Tensor
    fb_conf: torch.Tensor
    mapping: mmap.mmap | None = None

    @property
    def fb_blend(self):
        return self.fb_conf.clamp(0.0, 0.85)

    def native(self, tensor):
        return tensor.T if self.transposed else tensor

    def release_pages(self):
        if self.mapping is not None:
            self.mapping.madvise(mmap.MADV_DONTNEED)


@dataclass
class HighRank:
    u: torch.Tensor            # (output, K)
    v: torch.Tensor            # (K, input)
    enabled: torch.Tensor
    row_power: torch.Tensor
    col_power: torch.Tensor


@dataclass
class Waves:
    factors: list
    high: list
    directions: torch.Tensor    # (probes, matrices, K)
    high_mode: bool

    @property
    def probe_count(self):
        return len(self.directions)

    @property
    def count(self):
        return self.probe_count + 1

    def high_count(self):
        enabled = [factor.enabled for factor in self.high if factor is not None]
        return torch.stack(enabled).sum() if enabled else self.directions.new_zeros(())


def direction(activity, inertia, guide, noise, gate, mass, blend=None):
    def centered(v):
        mean = (v * gate).sum(dim=1, keepdim=True) / gate.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return gate * (v - mean)

    raw = centered(activity)
    act_strength = rms(raw, dim=1, keepdim=True)
    active = raw / act_strength
    raw_carry = centered(inertia)
    carry_strength = rms(raw_carry, dim=1, keepdim=True)
    carry = raw_carry - (raw_carry * active).mean(dim=1, keepdim=True) * active
    carry = carry / rms(carry, dim=1, keepdim=True)
    explore = centered(noise)
    explore = explore - (explore * active).mean(dim=1, keepdim=True) * active
    explore = explore - (explore * carry).mean(dim=1, keepdim=True) * carry
    explore = explore / rms(explore, dim=1, keepdim=True)

    w_carry = carry_strength / (carry_strength + act_strength + 1e-12)
    w_explore = (0.5 * (1.0 - blend)).clamp_min(0.05) if blend is not None else 0.5
    base = (1.0 - w_carry).clamp_min(0.1) * active + w_carry * carry + w_explore * explore
    base = base / rms(base, dim=1, keepdim=True)
    if guide is not None:
        guide = centered(guide)
        mix = (1.0 - blend) * base + blend * guide / rms(guide, dim=1, keepdim=True)
        base = torch.where(mix.any(dim=1, keepdim=True), mix / rms(mix, dim=1, keepdim=True), base)
    return mass.sqrt() * base


def rank_waves_cpu(x, y, a, b, rows):
    signs = a.new_tensor([1.0, -1.0]).view(1, 2, 1, 1)
    projection = (x.reshape(len(a), 2 * rows, x.shape[-1]).float() @ b.unsqueeze(-1))
    projection = projection.reshape(len(a), 2, rows, 1) * signs
    result = torch.addcmul(y.reshape(len(a), 2, rows, y.shape[-1]).float(),
                           projection, a[:, None, None, :])
    return result.to(y.dtype).reshape_as(y)


def rank_k(u, v):
    """Normalize UV to unit entry RMS using only K-by-K Gram matrices."""
    tiny = torch.finfo(u.dtype).tiny
    u_peak, v_peak = u.abs().amax(), v.abs().amax()
    u = u / u_peak.clamp_min(tiny)
    v = v / v_peak.clamp_min(tiny)
    gram_u, gram_v = u.T @ u, v @ v.T
    row_power = ((u @ gram_v) * u).sum(dim=1).clamp_min(0) / v.shape[1]
    col_power = ((gram_u @ v) * v).sum(dim=0).clamp_min(0) / u.shape[0]
    size = row_power.mean().sqrt()
    eps = torch.finfo(u.dtype).eps
    enabled = (size > eps) & (size * u_peak * v_peak > tiny)
    inv = enabled.to(u.dtype) / size.clamp_min(eps)
    factor = inv.sqrt()
    return HighRank(u * factor, v * factor, enabled, row_power * inv.square(), col_power * inv.square())


def scale_high_rank(candidate, gain):
    """Apply per-matrix layer trust outside unit-RMS normalization."""
    s = gain.sqrt()
    g2 = gain.square()
    return HighRank(candidate.u * s, candidate.v * s, candidate.enabled & (gain > 0),
                    candidate.row_power * g2, candidate.col_power * g2)


def add_rank_k(x, y, factors, amplitude, rows):
    """Apply only to the final pair, in the same pole order as the rank-one kernel."""
    columns = x.reshape(2, rows, -1)
    dtype = torch.bfloat16 if x.is_cuda else torch.float32
    delta = (columns.to(dtype) @ factors.v.T.to(dtype)) @ factors.u.T.to(dtype)
    signed = torch.stack((amplitude, -amplitude)).view(2, 1, 1)
    y.copy_(torch.addcmul(y.view(2, rows, -1).float(), delta.float(), signed).reshape_as(y))


def orthobasis(columns):
    q, r = torch.linalg.qr(columns, mode="reduced")
    return q * torch.where(r.diagonal() < 0.0, -1.0, 1.0)


class Weights:
    def __init__(self, model, fb_dim, seed, master_mmap_dir: Path | None = None):
        head = model.get_output_embeddings()
        if head is None or not hasattr(head, "weight") or head.weight.ndim != 2:
            raise ValueError("CausalLM needs an output head with a two-dimensional weight")
        device = head.weight.device
        hidden = head.weight.shape[0 if isinstance(head, Conv1D) else 1]
        self.fb_dim = min(hidden, fb_dim)
        rng = torch.Generator(device=device).manual_seed(seed + 991)
        self.q_top = orthobasis(torch.randn((hidden, self.fb_dim), device=device, generator=rng))
        self.fb_steps = 0
        self.feedback_batches = 0
        self._capture = None
        self._trial = None
        self.handles = []
        self.kernel = rank_waves_cpu
        if device.type == "cuda":
            from rank_cuda import rank_waves
            self.kernel = rank_waves

        params = {id(p): name for name, p in model.named_parameters()}
        targets = [(module, isinstance(module, Conv1D)) for _, module in model.named_modules()
                   if isinstance(module, (nn.Linear, Conv1D))
                   and module is not head and module.weight is not head.weight]
        unique = {id(module.weight): (module, transpose) for module, transpose in targets}
        if not unique:
            raise ValueError("CausalLM needs at least one internal linear projection")
        self.master_buffer = None
        self._master_lock = None
        if master_mmap_dir is not None:
            master_mmap_dir = Path(master_mmap_dir)
            master_mmap_dir.mkdir(parents=True, exist_ok=True)
            self._master_lock = (master_mmap_dir / ".fjpt-master.lock").open("a")
            try:
                fcntl.flock(self._master_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as err:
                self._master_lock.close()
                raise ValueError(f"Another FJPT instance owns {master_mmap_dir}") from err
            if device.type != "cpu":
                largest = max(module.weight.numel() for module, _ in unique.values())
                self.master_buffer = torch.empty(largest, dtype=torch.float32, device=device)
        width = sum(module.weight.shape[int(transpose)] for module, transpose in unique.values())
        self.feedback = self.q_top.new_zeros(width, self.fb_dim)
        self.confidence = self.q_top.new_zeros(len(unique))
        self.chan_conf = self.q_top.new_zeros(self.fb_dim)
        self.matrices = []
        self.lines = 0
        offset = 0
        by_param = {}
        for index, (pid, (module, transpose)) in enumerate(unique.items()):
            parameter = module.weight
            source = (parameter.T if transpose else parameter).detach()
            rows, cols = source.shape
            mapping = None
            if master_mmap_dir is None:
                master = source.to(torch.float32, copy=True).contiguous()
                work = master
            else:
                path = master_mmap_dir / f"matrix-{index:04d}.f32"
                size = parameter.numel() * 4
                with path.open("a+b") as file:
                    file.truncate(size)
                    try:
                        os.posix_fallocate(file.fileno(), 0, size)
                    except OSError as err:
                        if err.errno not in (errno.ENOSYS, errno.EOPNOTSUPP):
                            raise
                    mapping = mmap.mmap(file.fileno(), size, access=mmap.ACCESS_WRITE)
                master = torch.frombuffer(mapping, dtype=torch.float32).view(rows, cols)
                work = self._master_work(master)
                work.copy_(source)
                if self.master_buffer is not None:
                    master.copy_(work)
            output = slice(self.lines, self.lines + rows)
            inputs = slice(output.stop, output.stop + cols)
            scale = (torch.linalg.vector_norm(work) / math.sqrt(work.numel())).clamp_min(1e-8)
            matrix = Matrix(params[pid], parameter, transpose, output, inputs, scale, master,
                            self.feedback[offset:offset + rows], self.confidence[index], mapping)
            matrix.release_pages()
            by_param[pid] = (index, matrix)
            self.matrices.append(matrix)
            self.lines = inputs.stop
            offset += rows
        for module, _ in targets:
            self.handles.append(module.register_forward_hook(self._hook(*by_param[id(module.weight)]), with_kwargs=True))

    def _master_work(self, master):
        if self.master_buffer is None:
            return master
        return self.master_buffer[:master.numel()].view_as(master)

    def release_master_pages(self):
        for matrix in self.matrices:
            matrix.release_pages()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.release_master_pages()
        if self._master_lock is not None:
            self._master_lock.close()
            self._master_lock = None

    def _hook(self, index, matrix):
        def observe(_module, args, kwargs, output):
            capture, trial = self._capture, self._trial
            if capture is None and trial is None:
                return None
            x = args[0] if args else kwargs["input"]
            rows = capture[0].numel() if capture is not None else trial[4]
            groups = 1 if capture is not None else 2 * (trial[2] - trial[1])
            if x.numel() // x.shape[-1] != groups * rows:
                raise ValueError(f"{matrix.name} does not expose dense token-aligned input to its projection hook")
            if capture is not None:
                valid, response, counts, shared = capture
                source = x
                x = x.reshape(*valid.shape, x.shape[-1])
                y = output.reshape(*valid.shape, output.shape[-1])
                inbound = (x * valid[..., None]).sum(dim=1, dtype=torch.float32) / counts
                outbound = (y * valid[..., None]).sum(dim=1, dtype=torch.float32) / counts
                self.samples[:, matrix.rows].add_(outbound)
                self.samples[:, matrix.cols].add_(inbound)
                if response is not None:
                    key = (source.data_ptr(), source.shape, source.stride(), source.dtype)
                    cached = shared.get(key)
                    # A later layer can receive a recycled allocation at the same address.
                    if cached is None or cached[0]() is None:
                        cached = (weakref.ref(source), len(self.token_inputs))
                        self.token_inputs.append(x[response].to(torch.bfloat16))
                        shared[key] = cached
                    self.input_refs[index].append(cached[1])
                self.calls[index] += 1
                return None
            waves, start, stop, alpha, _ = trial
            a, b = waves.factors[index]
            amplitude = matrix.scale * alpha
            result = self.kernel(x, output, a[start:stop] * amplitude, b[start:stop], rows)
            high = waves.high[index]
            if high is not None and stop == waves.count:
                add_rank_k(x.reshape(-1, x.shape[-1])[-2 * rows:],
                           result.view(-1, output.shape[-1])[-2 * rows:], high, amplitude, rows)
            return result
        return observe

    @contextmanager
    def capture(self, batch, feedback):
        self.samples = self.q_top.new_zeros(batch.size, self.lines)
        self.calls = [0] * len(self.matrices)
        self.token_inputs = []
        self.input_refs = [[] for _ in self.matrices]
        valid = batch.valid
        response = (batch.response_row, batch.response_pos) if feedback else None
        self._capture = (valid, response, valid.sum(dim=1, keepdim=True).clamp_min(1), {})
        try:
            yield
        finally:
            self._capture = None
        if not any(self.calls):
            raise ValueError("The host forward did not invoke any hooked projection")
        for m, count in zip(self.matrices, self.calls, strict=True):
            if count > 1:
                self.samples[:, m.rows.start:m.cols.stop].div_(count)

    @contextmanager
    def trial(self, waves, start, stop, alpha, group_tokens):
        self._trial = (waves, start, stop, alpha, group_tokens)
        try:
            yield
        finally:
            self._trial = None

    def _shared_groups(self):
        groups = {}
        for i, ids in enumerate(self.input_refs):
            if ids:
                groups.setdefault(tuple(ids), []).append(i)
        return groups

    def input_products(self, b, z_weighted):
        """One input gather and one example-balanced correlation per unique source input."""
        projections = [z_weighted.new_zeros((len(b[0]), len(z_weighted)))] * len(b)
        correlations = [None] * len(b)
        top = z_weighted.T.to(torch.bfloat16) if z_weighted.is_cuda else z_weighted.T
        for ids, indices in self._shared_groups().items():
            if len(ids) == 1:
                shared = self.token_inputs[ids[0]]
            else:
                shared = torch.stack([self.token_inputs[j] for j in ids]).float().sum(dim=0)
            x32 = shared.float()
            all_b = torch.cat([b[i] for i in indices], dim=0)
            product = (all_b @ x32.T).split(len(b[0]))
            correlation = None
            if self.fb_steps:
                x_corr = shared.to(top.dtype) if z_weighted.is_cuda else x32
                correlation = (top @ x_corr).float()
            for i, p in zip(indices, product, strict=True):
                projections[i] = self.matrices[i].scale * p
                correlations[i] = correlation
        return projections, correlations

    def probe_projections(self, waves):
        """Evaluate probe projections on a disjoint verification batch."""
        probe_n = waves.probe_count
        n_tok = self.token_inputs[0].shape[0] if self.token_inputs else 0
        out = [self.q_top.new_zeros((probe_n, n_tok)) for _ in self.matrices]
        for ids, indices in self._shared_groups().items():
            if len(ids) == 1:
                x32 = self.token_inputs[ids[0]].float()
            else:
                x32 = torch.stack([self.token_inputs[j] for j in ids]).float().sum(dim=0)
            all_b = torch.cat([waves.factors[i][1][:probe_n] for i in indices], dim=0)
            for i, p in zip(indices, (all_b @ x32.T).split(probe_n), strict=True):
                out[i] = self.matrices[i].scale * p
        return torch.stack(out, dim=2)

    def factors(self, plan, noise, z_rel, batch, rng):
        signs = torch.where(torch.rand((len(noise), len(self.matrices)), device=z_rel.device, generator=rng) > 0.5,
                            1.0, -1.0)
        gate = plan.aperture.sqrt()
        peers = plan.peers.to(z_rel.dtype)
        peers = peers / peers.sum(dim=1, keepdim=True).clamp_min(1)
        resp_counts = batch.counts[1::2].to(z_rel.dtype)
        token_weights = (peers / resp_counts)[:, batch.response_row]
        ex_weights = (1.0 / (batch.size * resp_counts))[batch.response_row, None]
        z_weighted = z_rel * ex_weights

        columns = []
        for m in self.matrices:
            c = m.cols
            columns.append(direction(plan.contrast[:, c], plan.prior_dir[:, c], None, noise[:, c],
                                     gate[:, c], rms(plan.aperture[:, c], dim=1, keepdim=True)))
        # Orthogonalize probe column directions across sibling matrices that share an input tensor.
        for indices in self._shared_groups().values():
            if len(indices) > 1 and columns[indices[0]].shape[1] >= len(indices):
                for w_idx in range(len(noise) - 1):
                    sib = torch.stack([columns[i][w_idx] for i in indices], dim=1)
                    norms = rms(sib, dim=0)
                    q_sib = orthobasis(sib)
                    for k_idx, i in enumerate(indices):
                        columns[i][w_idx] = q_sib[:, k_idx] * (norms[k_idx] * math.sqrt(sib.shape[0]))
        projections, correlations = self.input_products(columns, z_weighted)
        valve = self.valve
        active = valve > 1e-4
        has_open = bool(active.any().item()) if self.fb_steps else False
        v_open = valve[active] if has_open else None

        factors, raw_candidates, directions = [], [], []
        for i, (m, b, p, corr) in enumerate(zip(self.matrices, columns, projections, correlations, strict=True)):
            rows = m.rows
            guide = -(((token_weights * p) @ z_rel) @ m.fb.T)
            a = (self.calls[i] > 0) * signs[:, i, None] * direction(
                plan.contrast[:, rows], plan.prior_dir[:, rows], guide, noise[:, rows],
                gate[:, rows], rms(plan.aperture[:, rows], dim=1, keepdim=True), m.fb_blend,
            )
            if self.calls[i] > 0 and a.shape[1] >= len(a) - 1:
                row_rms = rms(a[:-1], dim=1, keepdim=True)
                a[:-1] = orthobasis(a[:-1].T).T * (row_rms * math.sqrt(a.shape[1]))
            directions.append(a[:-1] @ m.fb)
            candidate = None
            if corr is not None and has_open and self.calls[i] > 0:
                u = -gate[-1, rows, None] * (m.fb[:, active] * v_open[None, :])
                v = gate[-1, None, m.cols] * corr[active, :]
                candidate = rank_k(u, v)
            raw_candidates.append(candidate)
            factors.append((a, b))

        blends = self.blend
        enabled_mask = torch.stack([
            (cand.enabled & (blends[i] > 0)) if cand is not None else blends.new_zeros((), dtype=torch.bool)
            for i, cand in enumerate(raw_candidates)
        ])
        ok_list = enabled_mask.tolist()
        high_mode = any(ok_list)
        if high_mode:
            pos_rms = blends[enabled_mask].square().mean().clamp_min(1e-12).sqrt().clamp_min(0.25)
            gains = torch.where(enabled_mask, (blends / pos_rms).clamp_max(2.0), torch.zeros_like(blends))
            high = []
            for (a, b), cand, ok, gain in zip(factors, raw_candidates, ok_list, gains, strict=True):
                a[-1].zero_()
                b[-1].zero_()
                high.append(scale_high_rank(cand, gain) if (cand is not None and ok) else None)
        else:
            high = [None] * len(factors)
        return Waves(factors, high, torch.stack(directions, dim=1), high_mode)

    def calibrate_feedback(self, waves, projections, observed, unit_errors, move):
        a_norms = torch.stack([a[:-1].norm(dim=1) for a, _ in waves.factors], dim=1)
        inv_a = torch.where(a_norms > 0, 1.0 / a_norms.clamp_min(1e-8), torch.zeros_like(a_norms))
        tilde_p = projections * a_norms[:, None, :]
        tilde_dirs = waves.directions * inv_a[:, :, None]
        total = tilde_p @ tilde_dirs
        align = F.cosine_similarity(total.flatten(), observed.flatten(), dim=0)

        tp64 = tilde_p.double()
        gram = tp64.transpose(1, 2) @ tp64
        diag = gram.diagonal(dim1=-2, dim2=-1)
        n_tok = max(observed.shape[1], 1)
        lam = (diag.sum(dim=-1, keepdim=True) / n_tok).clamp_min(1e-8)
        reg = gram + torch.diag_embed(lam.expand_as(diag))
        chol, info = torch.linalg.cholesky_ex(reg)
        if info.any():
            raise ValueError("Non-SPD projection Gram matrix in calibrate_feedback")
        rhs = tp64.transpose(1, 2) @ torch.cat((observed, observed - total), dim=-1).double()
        mid = torch.linalg.solve_triangular(chol, rhs, upper=False)
        sol = torch.linalg.solve_triangular(chol.transpose(-1, -2), mid, upper=True).to(tilde_dirs.dtype)
        d_obs, delta_d = sol.chunk(2, dim=-1)

        pw = diag.to(tilde_dirs.dtype).clamp_min(0.0).sqrt().unsqueeze(-1)
        local = F.cosine_similarity((pw * tilde_dirs).permute(1, 0, 2).flatten(1),
                                    (pw * d_obs).permute(1, 0, 2).flatten(1), dim=1)

        # Gershgorin overlap normalization: unit gain for orthogonal probes, strictly contractive under any collinearity.
        if not torch.isfinite(sol).all():
            raise ValueError("Non-finite feedback calibration solve")
        for m_idx, (m, (a, _)) in enumerate(zip(self.matrices, waves.factors, strict=True)):
            u_a = a[:-1] * inv_a[:, m_idx:m_idx + 1]
            overlap = (u_a @ u_a.T).abs().sum(dim=1, keepdim=True).clamp_min(1.0)
            m.fb.addmm_((u_a / overlap).T, delta_d[:, m_idx, :])

        self.feedback_batches += 1
        rate_ema = 1.0 / min(self.feedback_batches, 16)
        self.confidence.lerp_(local, rate_ema)
        chan_align = F.cosine_similarity(total.flatten(0, 1), observed.flatten(0, 1), dim=0)
        self.chan_conf.lerp_(chan_align, rate_ema)
        self.fb_steps += waves.probe_count

        z = unit_errors @ self.q_top
        tangent = unit_errors.T @ z - self.q_top @ (z.T @ z)
        q_new = orthobasis(self.q_top + (0.15 / len(unit_errors)) * tangent)
        self.transport(q_new, move)
        return align

    def transport(self, q_new, move):
        overlap = self.q_top.T @ q_new
        decay = torch.exp(-move)
        rotated = self.feedback @ overlap
        self.feedback.copy_(rotated.mul_(decay))
        self.confidence.mul_(decay)
        self.chan_conf.copy_((self.chan_conf @ overlap.square()).mul_(decay))
        self.q_top.copy_(q_new)

    @property
    def valve(self):
        return self.chan_conf.clamp(0.0, 1.0)

    @property
    def pipe_rank(self):
        v = self.valve
        denom = v.square().sum()
        return torch.where(denom > 0, v.sum().square() / denom, v.new_zeros(()))

    def install(self, waves, amplitudes):
        for matrix, (a, b), high in zip(self.matrices, waves.factors, waves.high, strict=True):
            scales = matrix.scale * amplitudes
            left = a.T * scales
            if high is not None:
                left = torch.cat((left, high.u * scales[-1]), dim=1)
                b = torch.cat((b, high.v), dim=0)
            work = self._master_work(matrix.master)
            if self.master_buffer is not None:
                work.copy_(matrix.master)
            # Keep the full original GEMM geometry and dtype for both storage modes.
            work.addmm_(left, b)
            matrix.parameter.copy_(matrix.native(work))
            if self.master_buffer is not None:
                matrix.master.copy_(work)
            matrix.release_pages()

    @property
    def blend(self):
        return self.confidence.clamp(0.0, 0.85)
