# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import functools
import numpy as np
import torch

# Lazy-cached imports (unchanged)
from .const import SMPL_MODEL_ROOT, SMPL_ASSETS_ROOT
from .th_hand_prior import GRAB_MEAN_HAND
from .smpl_module import SMPLLayer

_smpl_cache: dict[tuple[str, bool], SMPLLayer] = {}

def get_smpl(gender, hands, model_root=SMPL_MODEL_ROOT, num_betas=300):
    """Factory with dict-based singleton cache.

    기존 코드: 매 호출마다 SMPLLayer를 새로 생성 → 파일 I/O + 텐서 할당 반복.
    개선: (gender, hands) 키로 dict 캐싱하여 O(1) 조회, 동일 모델 재생성 방지.
    """
    key = (gender, hands, model_root, num_betas)
    if key not in _smpl_cache:
        _smpl_cache[key] = SMPLLayer(
            model_root=model_root, gender=gender,
            hands=hands, num_betas=num_betas,
        )
    return _smpl_cache[key]

_TEMPLATE_156_NP = np.zeros(156, dtype=np.float32)
_TEMPLATE_156_NP[66:] = GRAB_MEAN_HAND

@functools.lru_cache(maxsize=16)
def _template_156_torch(device: str) -> torch.Tensor:
    """device별 템플릿 텐서를 캐싱하여 반복 생성 방지."""
    return torch.from_numpy(_TEMPLATE_156_NP.copy()).float().to(device)


def pose72to156(pose72):
    """72차원 body pose → 156차원 SMPL-H pose 변환.

    개선 사항 (카테고리 A):
    1. 템플릿 배열을 모듈 수준에서 사전 할당 (매 호출 np.zeros 제거)
    2. torch 텐서 템플릿을 device별 lru_cache로 캐싱
    3. torch/numpy 공통 로직을 인덱스 슬라이싱으로 통합
    """
    if isinstance(pose72, torch.Tensor):
        template = _template_156_torch(str(pose72.device))
        if pose72.ndim == 2:
            pose156 = template.unsqueeze(0).expand(pose72.shape[0], -1).clone()
            pose156[:, :69] = pose72[:, :69]
            pose156[:, 114:117] = pose72[:, 69:72]
            return pose156
        elif pose72.ndim == 1:
            pose156 = template.clone()
            pose156[:69] = pose72[:69]
            pose156[114:117] = pose72[69:72]
            return pose156
        raise ValueError(f'pose72 must be 1D or 2D tensor, got {pose72.shape}')

    elif isinstance(pose72, np.ndarray):
        if pose72.ndim == 2:
            pose156 = np.tile(_TEMPLATE_156_NP, (pose72.shape[0], 1)).copy()
            pose156[:, :69] = pose72[:, :69]
            pose156[:, 114:117] = pose72[:, 69:72]
            return pose156
        elif pose72.ndim == 1:
            pose156 = _TEMPLATE_156_NP.copy()
            pose156[:69] = pose72[:69]
            pose156[114:117] = pose72[69:72]
            return pose156
        raise ValueError(f'pose72 must be 1D or 2D array, got {pose72.shape}')

    raise TypeError(f'Expected torch.Tensor or np.ndarray, got {type(pose72)}')


def pose156to72(pose156):
    """156차원 SMPL-H pose → 72차원 body pose 변환.

    개선 사항 (카테고리 A):
    원래 코드는 torch/numpy에 따라 각각 2개 분기(batched/single)로 총 4개 분기.
    ndim 체크와 concat/cat 호출을 통합하여 코드 중복 제거.
    """
    if isinstance(pose156, torch.Tensor):
        return torch.cat([pose156[..., :69], pose156[..., 114:117]], dim=-1)
    elif isinstance(pose156, np.ndarray):
        return np.concatenate([pose156[..., :69], pose156[..., 114:117]], axis=-1)
    raise TypeError(f'Expected torch.Tensor or np.ndarray, got {type(pose156)}')
