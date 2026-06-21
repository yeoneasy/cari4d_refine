import time
import functools
import logging
from collections import defaultdict
from typing import Optional

import torch
import numpy as np


# Timing Decorator: 함수별 실행 시간 측정 및 통계 수집
class TimingStats:
    """실행 시간 통계를 수집하는 싱글턴 저장소."""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._stats = defaultdict(list)
        return cls._instance

    def record(self, name: str, elapsed: float):
        self._stats[name].append(elapsed)

    def summary(self) -> dict[str, dict[str, float]]:
        result = {}
        for name, times in self._stats.items():
            arr = np.array(times)
            result[name] = {
                'count': len(arr),
                'mean': float(arr.mean()),
                'std': float(arr.std()),
                'total': float(arr.sum()),
                'min': float(arr.min()),
                'max': float(arr.max()),
            }
        return result

    def reset(self):
        self._stats.clear()


def timing(func=None, *, name: Optional[str] = None, log: bool = False):
    """Parameterized timing decorator.

    사용 예:
        @timing
        def train_step(...): ...

        @timing(name="smpl_forward", log=True)
        def forward(...): ...

    functools.wraps를 사용하여 원본 함수의 __name__, __doc__ 등 메타데이터를 보존한다.
    """
    def decorator(fn):
        label = name or fn.__qualname__

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            elapsed = time.perf_counter() - start
            TimingStats().record(label, elapsed)
            if log:
                logging.info(f"[timing] {label}: {elapsed:.4f}s")
            return result

        wrapper._timing_label = label
        return wrapper

    if func is not None:
        return decorator(func)
    return decorator


# Tensor Cache Decorator: 동일 shape/device 입력에 대한 캐싱
def tensor_cache(maxsize: int = 32):
    """텐서 입력의 data_ptr + shape를 키로 하는 캐시 데코레이터.

    functools.lru_cache는 torch.Tensor를 해싱할 수 없으므로,
    텐서의 data pointer와 shape를 키로 사용하는 커스텀 캐시를 구현한다.

    동일한 텐서(같은 메모리 주소)에 대해 반복 호출 시 캐시 히트.
    학습 루프에서 매 step마다 동일한 텐서로 pose 변환 등을 반복 호출하는 경우에 유용하다.
    """
    def decorator(fn):
        cache = {}
        hits = 0
        misses = 0

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            nonlocal hits, misses
            key_parts = []
            for a in args:
                if isinstance(a, torch.Tensor):
                    key_parts.append((a.data_ptr(), a.shape, str(a.device)))
                elif isinstance(a, np.ndarray):
                    key_parts.append((a.ctypes.data, a.shape))
                else:
                    key_parts.append(a)
            for k, v in sorted(kwargs.items()):
                key_parts.append((k, v))
            key = tuple(key_parts)

            if key in cache:
                hits += 1
                return cache[key]

            misses += 1
            result = fn(*args, **kwargs)
            if len(cache) >= maxsize:
                oldest = next(iter(cache))
                del cache[oldest]
            cache[key] = result
            return result

        wrapper.cache_info = lambda: {'hits': hits, 'misses': misses, 'size': len(cache)}
        def _cache_clear():
            nonlocal hits, misses
            cache.clear()
            hits = 0
            misses = 0
        wrapper.cache_clear = _cache_clear
        return wrapper

    return decorator


# Inference Mode Decorator: torch.no_grad + eval 모드 래퍼
def inference_mode(func):
    """PyTorch inference 전용 데코레이터.

    기존 코드에서 with torch.no_grad(): 블록이 여러 곳에 반복되며,
    model.eval()/model.train() 전환도 수동으로 관리됨.

    이 데코레이터는:
    1. torch.inference_mode()로 gradient 계산 비활성화
    2. model 인자가 있으면 자동으로 eval 모드 전환 후 복원
    3. functools.wraps로 원본 메타데이터 보존
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        model = kwargs.get('model', None)
        if model is None:
            for a in args:
                if isinstance(a, torch.nn.Module):
                    model = a
                    break

        was_training = model.training if model is not None else False
        if model is not None and was_training:
            model.eval()

        with torch.inference_mode():
            result = func(*args, **kwargs)

        if model is not None and was_training:
            model.train()

        return result

    return wrapper

# Validation Decorator: 입력 텐서 shape/dtype 검증
def validate_pose_input(expected_last_dim: int):
    """포즈 텐서의 마지막 차원 크기를 검증하는 파라미터화된 데코레이터.

    연구 코드에서 빈번하게 발생하는 shape 불일치 오류를 조기에 감지한다.
    """
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(pose, *args, **kwargs):
            if isinstance(pose, (torch.Tensor, np.ndarray)):
                actual = pose.shape[-1]
                if actual != expected_last_dim:
                    raise ValueError(
                        f"{fn.__name__}: expected last dim {expected_last_dim}, "
                        f"got {actual} (shape={pose.shape})"
                    )
            return fn(pose, *args, **kwargs)
        return wrapper
    return decorator
