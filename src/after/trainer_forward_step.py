import torch
import wandb

from loss_computer import (
    LossRegistry,
    LossResult,
    HumanLossComputer,
    VelocityLossComputer,
    ContactLossComputer,
    _compute_delta_loss,
    _compute_abs_rot_loss,
    _apply_uncertainty_weighting,
)
from decorators import timing
import torch.nn.functional as F


class TrainerRefactored:
    """forward_step만 리팩터링된 Trainer.

    변경 사항 요약 (카테고리 C):
    1. LossRegistry.get(loss_type)으로 loss 계산기를 동적 조회
    2. HumanLossComputer, VelocityLossComputer, ContactLossComputer를
       각각 독립 클래스로 분리
    3. forward_step은 ~50행으로 축소 (기존 ~330행)
    4. 새 loss 유형 추가 시 @LossRegistry.register만 하면 됨
    """

    def __init__(self, cfg, smpl_male=None, smpl_female=None):
        self.cfg = cfg
        if smpl_male is not None:
            self.human_loss = HumanLossComputer(smpl_male, smpl_female, cfg)
        else:
            self.human_loss = None

    @timing(name="forward_step")
    def forward_step(self, batch, cfg, model, vis=False):
        """리팩터링된 forward_step.

        기존 구조:
            if cfg['loss_type'] == 'l1': ...
            elif cfg['loss_type'] == 'l1+self-acc': ...
            elif cfg['loss_type'] == 'l1-abs': ...
            elif cfg['loss_type'] == 'l1-abs-delta': ...
            elif cfg['loss_type'] == 'l2-abs-delta': ...
            elif cfg['loss_type'] in ['l1-absrot-delta', ...]: ...  # 170행
            elif cfg['loss_type'] == 'l1+geo-acc': ...
            elif cfg['loss_type'] == 'l2': ...
            else: raise RuntimeError

        개선된 구조:
            loss_computer = LossRegistry.get(base_type)
            result = loss_computer.compute(pred, gt, cfg, ...)
            if needs_human_loss:
                result += human_loss.compute(...)
            if needs_velocity_loss:
                result += velocity_loss.compute(...)
        """
        rot_delta_pred, rot_delta_gt, trans_delta_gt, trans_delta_pred, out_dict = \
            self.forward_batch(batch, cfg, model, vis, ret_dict=True)

        pred = {'rot': rot_delta_pred, 'trans': trans_delta_pred}
        gt = {'rot': rot_delta_gt, 'trans': trans_delta_gt}

        loss_type = cfg['loss_type']
        frame_mask = batch.get('frame_mask', torch.ones(1, device=rot_delta_gt.device))
        if frame_mask.ndim < 3:
            frame_mask = frame_mask.unsqueeze(-1)
        bs, t = frame_mask.shape[:2]

        base_type = self._get_base_type(loss_type)
        loss_fn = F.l1_loss if 'l1' in loss_type else F.mse_loss

        if base_type in LossRegistry.available():
            loss_computer = LossRegistry.get(base_type)
            result = loss_computer.compute(pred, gt, cfg, batch=batch, out_dict=out_dict)
        else:
            loss_r, loss_t = _compute_delta_loss(
                pred, gt, loss_fn, w_rot=cfg['w_rot'], w_transl=cfg.get('w_transl', 1.0),
                frame_mask=frame_mask, bs=bs, t=t,
            )
            loss_r_abs = _compute_abs_rot_loss(out_dict, batch, cfg, loss_fn, frame_mask, bs, t)
            result = LossResult(
                loss_r=loss_r, loss_t=loss_t,
                total=loss_r + loss_t + loss_r_abs,
                loss_acc=torch.tensor(0, device=loss_r.device),
                details={'loss_r_abs': loss_r_abs},
            )

        loss_dict = dict(result.details)
        if self.human_loss is not None and cfg.nlf_root is not None:
            if 'hum' in loss_type:
                hum_result = self._compute_human_losses(
                    batch, out_dict, loss_fn, frame_mask, bs, t
                )
                result.total = result.total + hum_result['total']
                loss_dict.update(hum_result['details'])

        if not self.cfg.no_wandb and self.accelerator.is_main_process:
            key = 'train' if self.model.training else 'val'
            prefixed = {f'{key}/{k}': v for k, v in loss_dict.items()}
            wandb.log(prefixed, step=self.train_state.step)

        return result.as_tuple

    def _compute_human_losses(self, batch, out_dict, loss_fn, frame_mask, bs, t):
        """Human SMPL loss + velocity + contact를 한 곳에서 조합.

        각 loss 계산은 전용 클래스에 위임하고, 여기서는 조합만 담당.
        """
        details = {}
        total = torch.tensor(0.0, device=batch['pose_gt'].device)

        # Joint loss
        if self.cfg.w_hum_j > 0:
            loss_j, jts_pr = self.human_loss.compute_joint_loss(
                batch, out_dict, loss_fn, frame_mask, bs, t
            )
            total = total + loss_j
            details['loss_hum_j'] = loss_j

            # Velocity loss
            if self.cfg.w_velo > 0:
                loss_velo = VelocityLossComputer.compute(
                    jts_pr, batch['smpl_jtrs_gt'],
                    out_dict.get('obj_poses_pred'), batch['pose_gt'],
                    bs, t, self.cfg.w_velo,
                )
                total = total + loss_velo
                details['loss_velo'] = loss_velo

        # Contact loss
        if self.cfg.cont_out_dim > 0:
            loss_contact = ContactLossComputer.compute(
                batch, out_dict, self.cfg, frame_mask, bs, t
            )
            total = total + loss_contact
            details['loss_contact'] = loss_contact

        return {'total': total, 'details': details}

    @staticmethod
    def _get_base_type(loss_type: str) -> str:
        """복합 loss 이름에서 기본 유형을 추출."""
        if loss_type in ('l1', 'l2'):
            return loss_type
        if 'abs-delta' in loss_type:
            return 'l1-abs-delta' if 'l1' in loss_type else 'l2-abs-delta'
        return loss_type
