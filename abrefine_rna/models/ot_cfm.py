"""N8: Explicit Optimal-Transport Conditional Flow Matching (OT-CFM) wrapper & ODE sampler.

Defines a continuous probability path between input prediction `x_0` and native target `x_1`:
    x_t = (1 - t) * x_0 + t * x_1,   t ~ U[0, 1] (or Beta-weighted toward t=0..1)
    v*(x_t, t) = x_1 - x_0
    x_1_hat = x_t + (1 - t) * v_theta(x_t, t)

Advantages over naive iterative 1-step inference:
  - Eliminates train/test distribution shift along multi-step trajectories;
  - Enforces C1 flat-bottom RNA-RB physical guardrail directly on endpoint prediction `x_1_hat`;
  - Supports deterministic Euler and 2nd-order Heun ODE integration at NFE = 1, 2, 4, 8.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, Optional, Tuple

import torch
from torch import nn

from abrefine_rna.data.dataset import build_dynamic_edges_gpu

if TYPE_CHECKING:
    from abrefine_rna.losses.rna_rb_loss import RNARigidBodyLoss
    from abrefine_rna.losses.shift_loss import ABRefineShiftLoss


class OTCFMRefiner(nn.Module):
    """Training loss and multi-step Euler/Heun ODE sampler for time-conditioned RNA flow matching."""

    def __init__(
        self,
        velocity_model: nn.Module,
        max_radius: float = 6.0,
        max_neighbors: int = 24,
        t_min: float = 0.0,
        t_max: float = 0.98,
    ) -> None:
        super().__init__()
        self.model = velocity_model
        self.max_radius = float(max_radius)
        self.max_neighbors = int(max_neighbors)
        self.t_min = float(t_min)
        self.t_max = float(t_max)

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        batch_dict: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rebuild dynamic radius graph at x_t and predict SE(3)-equivariant velocity v_theta(x_t, t)."""
        b_idx = batch_dict["batch"]
        static_e = batch_dict.get("static_edge_index", None)
        ei = build_dynamic_edges_gpu(
            x_t, b_idx, max_radius=self.max_radius, max_neighbors=self.max_neighbors, static_edge_index=static_e
        )
        kwargs = {
            "extra_node_feat": batch_dict.get("extra_node_feat", None),
            "t": t,
        }
        # Pass residue_index / res_batch transparently if backbone supports hierarchical meso graph
        if hasattr(self.model, "meso_blocks") and "residue_index" in batch_dict:
            kwargs["residue_index"] = batch_dict["residue_index"]
            if "res_batch" in batch_dict:
                kwargs["res_batch"] = batch_dict["res_batch"]

        v_pred = self.model(
            x_t,
            batch_dict["atomic_numbers"],
            batch_dict["atom_name_id"],
            batch_dict["residue_type_atom"],
            ei,
            b_idx,
            **kwargs,
        )
        return v_pred, ei

    def training_loss(
        self,
        batch_dict: Dict[str, torch.Tensor],
        shift_loss_fn: ABRefineShiftLoss,
        rb_loss_fn: Optional[RNARigidBodyLoss] = None,
        beta_rb: float = 0.8,
        t_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute OT-CFM velocity loss + endpoint RNA-RB physical guardrail loss."""
        x0 = batch_dict["pos_pred"].float()
        x1 = batch_dict["pos_gt"].float()
        tmask = batch_dict["target_mask"]
        b_idx = batch_dict["batch"]
        num_graphs = int(b_idx.max().item()) + 1

        if t_override is not None:
            t_graph = t_override.to(x0.device, dtype=torch.float32).reshape(-1)
        else:
            # Low-variance stratified uniform sampling in [t_min, t_max] with 15% t=0 anchor for crisp 1/2/4-NFE starts
            u = (torch.arange(num_graphs, device=x0.device, dtype=torch.float32) + torch.rand(num_graphs, device=x0.device)) / float(num_graphs)
            t_graph = self.t_min + u[torch.randperm(num_graphs, device=x0.device)] * (self.t_max - self.t_min)
            anchor_zero = torch.rand(num_graphs, device=x0.device) < 0.15
            t_graph = torch.where(anchor_zero, torch.zeros_like(t_graph), t_graph)

        t_atom = t_graph[b_idx].unsqueeze(-1)  # [N, 1]
        # Interpolate only on valid target atoms (unobserved atoms stay anchored at x0)
        x_t = torch.where(tmask.unsqueeze(-1), (1.0 - t_atom) * x0 + t_atom * x1, x0)
        v_target = x1 - x0

        v_pred, ei = self.predict_velocity(x_t, t_graph, batch_dict)
        loss_vel, vel_metrics = shift_loss_fn(v_pred, v_target, tmask, b_idx)

        # Endpoint prediction x1_hat = x_t + (1 - t) * v_pred receives the flat-bottom RB guardrail
        x1_hat = x_t + (1.0 - t_atom) * v_pred.float()
        loss_rb = x0.new_zeros(())
        rb_metrics: Dict[str, torch.Tensor] = {}
        if rb_loss_fn is not None and beta_rb > 0.0:
            loss_rb, rb_metrics = rb_loss_fn(
                x1_hat,
                res_type_id=batch_dict["residue_type_seq"],
                base_atom_idx=batch_dict["base_atom_idx"],
                ribose_atom_idx=batch_dict["ribose_atom_idx"],
                phos_atom_idx=batch_dict["phos_atom_idx"],
                r2_mode=False,
                bond_index=batch_dict["bond_index"],
                ideal_bond_length=batch_dict["ideal_bond_length"],
                angle_triplets=batch_dict["angle_triplets"],
                angle_type_id=batch_dict["angle_type_id"],
                edge_index=ei,
                clash_exclusion_index=batch_dict["clash_exclusion_index"],
            )

        # Consistent endpoint RB guardrail across full t in [0, 1] (0.6 at t=0 -> 1.0 at t=1)
        rb_time_scale = float((0.60 + 0.40 * t_graph.mean()).item())
        total = loss_vel + float(beta_rb) * rb_time_scale * loss_rb
        metrics = {
            "cfm_total": total.detach(),
            "cfm_vel": loss_vel.detach(),
            "cfm_rb": loss_rb.detach(),
            "t_mean": t_graph.mean().detach(),
            **vel_metrics,
            **rb_metrics,
        }
        return total, metrics

    @torch.inference_mode()
    def sample_ode(
        self,
        batch_dict: Dict[str, torch.Tensor],
        nfe: int = 4,
        method: str = "euler",
        step_scale: float = 1.0,
    ) -> torch.Tensor:
        """Integrate dx/dt = v_theta(x, t) from t=0 to t=1 using Euler or 2nd-order Heun."""
        if nfe < 1:
            raise ValueError(f"nfe must be >= 1, got {nfe}")
        method = method.lower().strip()
        if method not in ("euler", "heun"):
            raise ValueError(f"Unsupported ODE solver method={method!r}; use 'euler' or 'heun'")

        x = batch_dict["pos_pred"].float().clone()
        num_graphs = int(batch_dict["batch"].max().item()) + 1
        device = x.device

        if method == "euler":
            dt = 1.0 / float(nfe)
            for step in range(nfe):
                t_val = torch.full((num_graphs,), step * dt, device=device, dtype=torch.float32)
                v, _ = self.predict_velocity(x, t_val, batch_dict)
                x = x + (dt * step_scale) * v.float()
            return x

        # Heun's 2nd-order predictor-corrector (uses 2 NFEs per macro-step if nfe>=2, else falls back to 1 Euler)
        if nfe == 1:
            t0 = torch.zeros((num_graphs,), device=device, dtype=torch.float32)
            v0, _ = self.predict_velocity(x, t0, batch_dict)
            return x + step_scale * v0.float()

        n_steps = max(1, nfe // 2)
        dt = 1.0 / float(n_steps)
        for step in range(n_steps):
            t0 = torch.full((num_graphs,), step * dt, device=device, dtype=torch.float32)
            t1 = torch.full((num_graphs,), min(1.0, (step + 1) * dt), device=device, dtype=torch.float32)
            v0, _ = self.predict_velocity(x, t0, batch_dict)
            x_pred = x + (dt * step_scale) * v0.float()
            v1, _ = self.predict_velocity(x_pred, t1, batch_dict)
            x = x + (0.5 * dt * step_scale) * (v0.float() + v1.float())
        return x
