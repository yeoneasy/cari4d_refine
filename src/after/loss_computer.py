from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn.functional as F
from pytorch3d.transforms.so3 import so3_log_map


@dataclass
class LossResult:
    """Loss 계산 결과를 구조화하는 데이터클래스.

    기존: loss, loss_r, loss_t, loss_acc를 각각 별도 변수로 관리하며
          loss_dict를 수동으로 구성.
    개선: frozen=False로 설정하여 accumulation 허용, 모든 loss 항목을
          dict로 관리하여 WandB 로깅에 직접 전달 가능.
    """
    loss_r: torch.Tensor = None
    loss_t: torch.Tensor = None
    loss_acc: torch.Tensor = None
    total: torch.Tensor = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def as_tuple(self):
        """기존 forward_step 반환값과의 호환성 유지."""
        zero = torch.tensor(0.0, device=self.loss_r.device) if self.loss_r is not None else torch.tensor(0.0)
        return (
            self.total if self.total is not None else zero,
            self.loss_r if self.loss_r is not None else zero,
            self.loss_t if self.loss_t is not None else zero,
            self.loss_acc if self.loss_acc is not None else zero,
        )

class BaseLoss(abc.ABC):
    """모든 loss 계산기의 기반 추상 클래스.

    단일책임: 하나의 loss 유형에 대한 계산만 담당.
    ABC를 사용하여 구현 강제.
    """

    @abc.abstractmethod
    def compute(self, pred: dict, gt: dict, cfg, **kwargs) -> LossResult:
        """loss를 계산하고 LossResult를 반환."""
        ...


class LossRegistry:
    """Loss 클래스를 이름으로 등록하고 조회하는 Registry.

    기존: forward_step 내부에서 if cfg['loss_type'] == 'l1': ... elif ... 반복
    개선: @LossRegistry.register('l1') 데코레이터로 등록,
          LossRegistry.get('l1')로 조회. 새 loss 추가 시 O(1) 수정.
    """
    _registry: dict[str, type[BaseLoss]] = {}

    @classmethod
    def register(cls, name: str):
        """클래스 데코레이터: loss 이름으로 등록."""
        def decorator(loss_cls: type[BaseLoss]):
            cls._registry[name] = loss_cls
            return loss_cls
        return decorator

    @classmethod
    def get(cls, name: str) -> BaseLoss:
        if name not in cls._registry:
            raise KeyError(f"Unknown loss type: '{name}'. "
                          f"Available: {list(cls._registry.keys())}")
        return cls._registry[name]()

    @classmethod
    def available(cls) -> list[str]:
        return list(cls._registry.keys())

def _compute_delta_loss(pred, gt, loss_fn, w_rot: float, w_transl: float = 1.0,
                        frame_mask=None, bs=None, t=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Delta rotation/translation loss 계산 공통 로직.

    기존: 10개 분기에서 동일한 패턴 반복
        loss_t = torch.abs(trans_pred - trans_gt).mean()  또는
        loss_t = ((trans_pred - trans_gt)**2).mean()
    개선: loss_fn (F.l1_loss or F.mse_loss)을 인자로 받아 한 번만 구현.
    """
    if frame_mask is not None and bs is not None and t is not None:
        loss_t = (loss_fn(pred['trans'], gt['trans'], reduction='none')
                  .reshape(bs, t, -1) * frame_mask).mean() * w_transl
        loss_r = (loss_fn(pred['rot'], gt['rot'], reduction='none')
                  .reshape(bs, t, -1) * frame_mask).mean() * w_rot
    else:
        loss_t = loss_fn(pred['trans'], gt['trans']) * w_transl
        loss_r = loss_fn(pred['rot'], gt['rot']) * w_rot
    return loss_r, loss_t


def _compute_abs_rot_loss(out_dict, batch, cfg, loss_fn, frame_mask, bs, t) -> torch.Tensor:
    """Absolute rotation loss 계산.

    기존: l1-abs-delta, l2-abs-delta, l1-absrot-delta 등에서
          rot_rep에 따른 분기가 동일하게 반복됨.
    개선: 한 함수로 통합, rot_rep 분기를 한 곳에서만 관리.
    """
    pose_gt = batch['pose_gt']
    if cfg.rot_rep == 'axis_angle':
        rot_gt = so3_log_map(
            pose_gt[:, :, :3, :3].reshape(-1, 3, 3).permute(0, 2, 1)
        )
    elif cfg.rot_rep == '6d':
        rot_gt = pose_gt[:, :, :3, 0:2].reshape(-1, 3, 2).reshape(-1, 6)
    else:
        raise NotImplementedError(f"Unknown rot_rep: {cfg.rot_rep}")

    loss = (loss_fn(out_dict['rot_abs'], rot_gt, reduction='none')
            .reshape(bs, t, -1) * frame_mask).mean() * cfg.w_abs_rot
    return loss


def _apply_uncertainty_weighting(raw_loss, uncertainty, beta_nll, var_epsilon,
                                 frame_mask, bs, t, fix_loss=20):
    """Beta-NLL uncertainty weighting 적용.

    기존: rotation, translation, human pose 각각에 대해 동일한
          uncertainty weighting 코드가 3회 이상 반복됨.
    개선: 공통 함수로 추출하여 1회만 구현.
    """
    uncert = F.softplus(uncertainty) + var_epsilon
    weighted = 0.5 * (raw_loss / uncert + uncert.log() + fix_loss)
    weighted = ((weighted * (uncert.detach() ** beta_nll))
                .reshape(bs, t, -1) * frame_mask).mean()
    return weighted, uncert

@LossRegistry.register('l1')
class L1DeltaLoss(BaseLoss):
    """가장 단순한 L1 delta loss."""
    def compute(self, pred, gt, cfg, **kwargs) -> LossResult:
        loss_r, loss_t = _compute_delta_loss(
            pred, gt, F.l1_loss, w_rot=cfg['w_rot']
        )
        return LossResult(
            loss_r=loss_r, loss_t=loss_t,
            total=loss_r + loss_t,
            loss_acc=torch.tensor(0, device=loss_r.device),
        )


@LossRegistry.register('l2')
class L2DeltaLoss(BaseLoss):
    """L2 delta loss."""
    def compute(self, pred, gt, cfg, **kwargs) -> LossResult:
        loss_r, loss_t = _compute_delta_loss(
            pred, gt, F.mse_loss, w_rot=cfg['w_rot']
        )
        return LossResult(
            loss_r=loss_r, loss_t=loss_t,
            total=loss_r + loss_t,
            loss_acc=torch.tensor(0, device=loss_r.device),
        )


@LossRegistry.register('l1-abs-delta')
class L1AbsDeltaLoss(BaseLoss):
    """L1 loss with both delta and absolute pose prediction."""
    def compute(self, pred, gt, cfg, **kwargs) -> LossResult:
        out_dict = kwargs['out_dict']
        batch = kwargs['batch']
        frame_mask = batch.get('frame_mask', None)
        bs, t = pred['rot'].shape[0], 1

        loss_r, loss_t = _compute_delta_loss(
            pred, gt, F.l1_loss, w_rot=cfg['w_rot']
        )
        loss_r_abs = _compute_abs_rot_loss(
            out_dict, batch, cfg, F.l1_loss,
            frame_mask=torch.ones(1, device=loss_r.device) if frame_mask is None else frame_mask.unsqueeze(-1),
            bs=bs, t=t,
        )

        pose_gt = batch['pose_gt']
        trans_gt = pose_gt[:, :, :3, 3].reshape(-1, 3)
        if cfg.loss_abs_trans_rela:
            trans_gt_rela = pose_gt[:, :, :3, 3].clone() - pose_gt[:, 0:1, :3, 3]
            loss_t_abs = torch.abs(out_dict['trans_abs_rela'] - trans_gt_rela).mean() * cfg.w_abs_trans
        else:
            loss_t_abs = torch.abs(out_dict['trans_abs'] - trans_gt).mean() * cfg.w_abs_trans

        total = loss_r + loss_t + loss_r_abs + loss_t_abs
        return LossResult(
            loss_r=loss_r, loss_t=loss_t,
            total=total,
            loss_acc=torch.tensor(0, device=loss_r.device),
            details={'loss_r_abs': loss_r_abs, 'loss_t_abs': loss_t_abs},
        )

class HumanLossComputer:
    """SMPL human body에 대한 loss 계산을 담당하는 클래스.

    기존: forward_step 내부에 human loss 관련 코드가 ~100행 차지하며
          object loss 계산 코드와 혼재.
    개선: 독립 클래스로 분리하여 human loss 계산의 단일 책임 보장.
    """

    def __init__(self, smpl_male, smpl_female, cfg):
        self.smpl_male = smpl_male
        self.smpl_female = smpl_female
        self.cfg = cfg

    def compute_joint_loss(self, batch, out_dict, loss_fn, frame_mask, bs, t,
                           uncert_pose=None) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """SMPL joint position loss 계산.

        기존: trainer.py 448-474행에서 male/female 분리-계산-재결합 로직이
              inline으로 작성됨.
        개선: 독립 메서드로 분리, 재사용 가능.
        """
        from lib_smpl import pose72to156

        betas, pred_pose, pred_r, pred_t = self._smpl_params_from_pred(batch, out_dict)
        male_mask = batch['is_male'].reshape(-1).bool()
        idx_m = male_mask.nonzero(as_tuple=True)[0]
        idx_f = (~male_mask).nonzero(as_tuple=True)[0]

        jts_parts, idx_parts = [], []
        if idx_m.numel() > 0:
            jts_m = self.smpl_male.get_joints(
                pose72to156(pred_pose[idx_m]), betas[idx_m], pred_t[idx_m]
            )
            jts_parts.append(jts_m)
            idx_parts.append(idx_m)
        if idx_f.numel() > 0:
            jts_f = self.smpl_female.get_joints(
                pose72to156(pred_pose[idx_f]), betas[idx_f], pred_t[idx_f]
            )
            jts_parts.append(jts_f)
            idx_parts.append(idx_f)

        jts_all = torch.cat(jts_parts, dim=0)
        perm = torch.argsort(torch.cat(idx_parts, dim=0))
        jts_pr = jts_all[perm]

        jts_gt = batch['smpl_jtrs_gt'].reshape(-1, jts_pr.shape[-2], 3)

        if uncert_pose is None:
            loss = (loss_fn(jts_pr, jts_gt, reduction='none')
                    .reshape(bs, t, -1) * frame_mask).mean() * self.cfg.w_hum_j
        else:
            loss, _ = _apply_uncertainty_weighting(
                loss_fn(jts_pr, jts_gt, reduction='none'),
                uncert_pose, self.cfg.beta_nll, self.cfg.var_epsilon,
                frame_mask, bs, t,
            )
            loss = loss * self.cfg.w_hum_j

        return loss, jts_pr

    def _smpl_params_from_pred(self, batch, out_dict):
        """Prediction에서 SMPL 파라미터를 추출."""
        import tools.geometry_utils as geom_utils
        J = 24
        nlf_poses = batch['nlf_rotmat'].reshape(-1, J, 3, 3)
        pred_t = batch['nlf_transl'].reshape(-1, 3) + out_dict['hum_trans']
        delta_r = geom_utils.rot6d_to_rotmat(
            out_dict['hum_pose'].reshape(-1, 6)
        ).reshape(-1, J, 3, 3)
        pred_r = delta_r @ nlf_poses
        pred_pose = geom_utils.rotation_matrix_to_angle_axis(
            pred_r.reshape(-1, 3, 3)
        ).reshape(-1, J * 3)

        if 'hum_shape' in out_dict:
            betas = out_dict['hum_shape'] + batch['betas_nlf'].reshape(-1, 10)
        else:
            betas = batch['betas_nlf'].reshape(-1, 10)
        return betas, pred_pose, pred_r, pred_t

class VelocityLossComputer:
    """시간적 일관성을 위한 velocity loss 계산.

    기존: forward_step 내 482-495행에서 inline 계산.
    개선: 별도 클래스로 분리, human/object velocity를 통합 관리.
    """

    @staticmethod
    def compute(jts_pr, jts_gt_batch, obj_poses_pred, obj_poses_gt,
                bs, t, w_velo) -> torch.Tensor:
        jts_pr = jts_pr.reshape(bs, t, -1, 3)
        jts_gt = jts_gt_batch

        velo_pr_hj = jts_pr[:, 1:] - jts_pr[:, :-1]
        velo_gt_hj = jts_gt[:, 1:] - jts_gt[:, :-1]
        velo_pr_ot = obj_poses_pred[:, 1:, :3, 3] - obj_poses_pred[:, :-1, :3, 3]
        velo_gt_ot = obj_poses_gt[:, 1:, :3, 3] - obj_poses_gt[:, :-1, :3, 3]

        loss_hj = F.mse_loss(velo_pr_hj, velo_gt_hj, reduction='none').sum(-1).mean()
        loss_ot = F.mse_loss(velo_pr_ot, velo_gt_ot, reduction='none').sum(-1).mean()
        return (loss_hj + loss_ot) * w_velo

class ContactLossComputer:
    """Human-object contact 예측을 위한 loss 계산.

    기존: forward_step 내 497-511행에서 binary/distance 분기 inline 처리.
    개선: 별도 클래스로 분리, 확장 가능한 구조.
    """

    @staticmethod
    def compute(batch, out_dict, cfg, frame_mask, bs, t) -> torch.Tensor:
        if cfg.cont_out_dim <= 0:
            return torch.tensor(0.0)

        cont_gt = batch['contact_dist_gt']
        cont_gt_hands = cont_gt[:, :, [22, 23 + 15]]
        cont_pred = out_dict['contact'].reshape(bs, t, -1)

        if cfg.cont_out_type == 'binary':
            target = (cont_gt_hands < cfg.cont_mask_thres).float()
            loss = (F.binary_cross_entropy_with_logits(
                cont_pred, target, reduction='none'
            ) * frame_mask).mean() * cfg.w_contact
        elif cfg.cont_out_type == 'distance':
            loss = (F.mse_loss(
                cont_pred, cont_gt_hands, reduction='none'
            ) * frame_mask).mean() * cfg.w_contact
        else:
            raise ValueError(f"Unknown cont_out_type: {cfg.cont_out_type}")

        return loss
