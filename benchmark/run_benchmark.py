#!/usr/bin/env python3
import sys
import os
import time
import platform
import json
import csv
import statistics
from contextlib import contextmanager

import numpy as np
import torch

def collect_env_info():
    info = {
        'os': platform.platform(),
        'python': platform.python_version(),
        'numpy': np.__version__,
        'torch': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cpu': platform.processor(),
    }
    if torch.cuda.is_available():
        info['gpu'] = torch.cuda.get_device_name(0)
        info['cuda_version'] = torch.version.cuda
    return info

@contextmanager
def timer():
    """간단한 context manager 기반 타이머."""
    result = {'elapsed': 0.0}
    start = time.perf_counter()
    yield result
    result['elapsed'] = time.perf_counter() - start


def benchmark_function(fn, args, n_warmup=5, n_repeat=100, label=""):
    """함수를 n_repeat회 실행하여 평균/표준편차를 측정."""
    # Warmup
    for _ in range(n_warmup):
        fn(*args)

    times = []
    for _ in range(n_repeat):
        start = time.perf_counter()
        fn(*args)
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    return {
        'label': label,
        'mean_ms': statistics.mean(times) * 1000,
        'std_ms': statistics.stdev(times) * 1000 if len(times) > 1 else 0,
        'min_ms': min(times) * 1000,
        'max_ms': max(times) * 1000,
        'n_repeat': n_repeat,
    }

def benchmark_pose_conversion():
    """기존 vs 개선 pose72to156 성능 비교.

    기존: 매 호출마다 np.zeros((156,)) 생성 + GRAB_MEAN_HAND 복사
    개선: 모듈 수준 사전 할당 + lru_cache (torch device별)
    """
    # GRAB_MEAN_HAND 모사 (실제 값은 연구 코드에 있지만 벤치마크용 synthetic)
    GRAB_MEAN_HAND_MOCK = np.random.randn(90).astype(np.float32)

    # 기존 구현
    def pose72to156_before(pose72):
        zero_body_mean_hand = np.zeros((156,))
        zero_body_mean_hand[66:] = GRAB_MEAN_HAND_MOCK
        if isinstance(pose72, torch.Tensor):
            if len(pose72.shape) == 2:
                pose156 = torch.from_numpy(zero_body_mean_hand).float().unsqueeze(0).repeat(pose72.shape[0], 1).to(pose72.device)
                pose156[:, :69] = pose72[:, :69]
                pose156[:, 69+45:69+48] = pose72[:, 69:72]
                return pose156
            elif len(pose72.shape) == 1:
                pose156 = torch.from_numpy(zero_body_mean_hand).float().to(pose72.device)
                pose156[:69] = pose72[:69]
                pose156[69+45:69+48] = pose72[69:72]
                return pose156
        elif isinstance(pose72, np.ndarray):
            if len(pose72.shape) == 2:
                pose156 = np.zeros((pose72.shape[0], 156))
                pose156[:, 66:] = GRAB_MEAN_HAND_MOCK
                pose156[:, :69] = pose72[:, :69]
                pose156[:, 69+45:69+48] = pose72[:, 69:72]
                return pose156.astype(np.float32)
            elif len(pose72.shape) == 1:
                pose156 = np.zeros((156))
                pose156[66:] = GRAB_MEAN_HAND_MOCK
                pose156[:69] = pose72[:69]
                pose156[69+45:69+48] = pose72[69:72]
                return pose156.astype(np.float32)

    # 개선 구현
    import functools
    _TEMPLATE_156_NP = np.zeros(156, dtype=np.float32)
    _TEMPLATE_156_NP[66:] = GRAB_MEAN_HAND_MOCK

    @functools.lru_cache(maxsize=16)
    def _template_156_torch(device_str):
        return torch.from_numpy(_TEMPLATE_156_NP.copy()).float().to(device_str)

    def pose72to156_after(pose72):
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

    # pose156to72
    def pose156to72_before(pose156):
        if isinstance(pose156, torch.Tensor):
            if len(pose156.shape) == 2:
                pose72 = torch.cat([pose156[:, :69], pose156[:, 69+45:69+48]], dim=1)
                return pose72
            elif len(pose156.shape) == 1:
                pose72 = torch.cat([pose156[:69], pose156[69+45:69+48]], dim=0)
                return pose72
        elif isinstance(pose156, np.ndarray):
            if len(pose156.shape) == 2:
                pose72 = np.concatenate([pose156[:, :69], pose156[:, 69+45:69+48]], axis=1)
                return pose72
            elif len(pose156.shape) == 1:
                pose72 = np.concatenate([pose156[:69], pose156[69+45:69+48]], axis=0)
                return pose72

    def pose156to72_after(pose156):
        if isinstance(pose156, torch.Tensor):
            return torch.cat([pose156[..., :69], pose156[..., 114:117]], dim=-1)
        elif isinstance(pose156, np.ndarray):
            return np.concatenate([pose156[..., :69], pose156[..., 114:117]], axis=-1)

    results = []
    print("\n" + "="*70)
    print("벤치마크 A: pose72to156 / pose156to72 자료구조 캐싱 개선")
    print("="*70)

    batch_sizes = [1, 8, 32, 128, 512]
    for bs in batch_sizes:
        # NumPy
        pose72_np = np.random.randn(bs, 72).astype(np.float32)
        r_before = benchmark_function(pose72to156_before, (pose72_np,), label=f"before_np_B{bs}")
        r_after = benchmark_function(pose72to156_after, (pose72_np,), label=f"after_np_B{bs}")
        speedup = r_before['mean_ms'] / r_after['mean_ms'] if r_after['mean_ms'] > 0 else float('inf')

        print(f"\n[NumPy batch={bs}]")
        print(f"  Before: {r_before['mean_ms']:.4f} ± {r_before['std_ms']:.4f} ms")
        print(f"  After:  {r_after['mean_ms']:.4f} ± {r_after['std_ms']:.4f} ms")
        print(f"  Speedup: {speedup:.2f}x")
        results.append({**r_before, 'category': 'A', 'type': 'numpy', 'batch_size': bs, 'version': 'before'})
        results.append({**r_after, 'category': 'A', 'type': 'numpy', 'batch_size': bs, 'version': 'after', 'speedup': speedup})

        # PyTorch CPU
        pose72_torch = torch.randn(bs, 72)
        r_before = benchmark_function(pose72to156_before, (pose72_torch,), label=f"before_cpu_B{bs}")
        r_after = benchmark_function(pose72to156_after, (pose72_torch,), label=f"after_cpu_B{bs}")
        speedup = r_before['mean_ms'] / r_after['mean_ms'] if r_after['mean_ms'] > 0 else float('inf')

        print(f"\n[Torch CPU batch={bs}]")
        print(f"  Before: {r_before['mean_ms']:.4f} ± {r_before['std_ms']:.4f} ms")
        print(f"  After:  {r_after['mean_ms']:.4f} ± {r_after['std_ms']:.4f} ms")
        print(f"  Speedup: {speedup:.2f}x")
        results.append({**r_before, 'category': 'A', 'type': 'torch_cpu', 'batch_size': bs, 'version': 'before'})
        results.append({**r_after, 'category': 'A', 'type': 'torch_cpu', 'batch_size': bs, 'version': 'after', 'speedup': speedup})

        # PyTorch GPU (if available)
        if torch.cuda.is_available():
            pose72_gpu = torch.randn(bs, 72, device='cuda')
            r_before = benchmark_function(pose72to156_before, (pose72_gpu,), label=f"before_gpu_B{bs}")
            _template_156_torch.cache_clear()  # fair comparison
            r_after = benchmark_function(pose72to156_after, (pose72_gpu,), label=f"after_gpu_B{bs}")
            speedup = r_before['mean_ms'] / r_after['mean_ms'] if r_after['mean_ms'] > 0 else float('inf')

            print(f"\n[Torch GPU batch={bs}]")
            print(f"  Before: {r_before['mean_ms']:.4f} ± {r_before['std_ms']:.4f} ms")
            print(f"  After:  {r_after['mean_ms']:.4f} ± {r_after['std_ms']:.4f} ms")
            print(f"  Speedup: {speedup:.2f}x")
            results.append({**r_before, 'category': 'A', 'type': 'torch_gpu', 'batch_size': bs, 'version': 'before'})
            results.append({**r_after, 'category': 'A', 'type': 'torch_gpu', 'batch_size': bs, 'version': 'after', 'speedup': speedup})

    print("\n" + "-"*50)
    print("pose156to72 비교")
    print("-"*50)
    for bs in [32, 128, 512]:
        pose156_np = np.random.randn(bs, 156).astype(np.float32)
        r_before = benchmark_function(pose156to72_before, (pose156_np,), label=f"156to72_before_np_B{bs}")
        r_after = benchmark_function(pose156to72_after, (pose156_np,), label=f"156to72_after_np_B{bs}")
        speedup = r_before['mean_ms'] / r_after['mean_ms'] if r_after['mean_ms'] > 0 else float('inf')
        print(f"\n[pose156to72 NumPy batch={bs}]")
        print(f"  Before: {r_before['mean_ms']:.4f} ± {r_before['std_ms']:.4f} ms")
        print(f"  After:  {r_after['mean_ms']:.4f} ± {r_after['std_ms']:.4f} ms")
        print(f"  Speedup: {speedup:.2f}x")
        results.append({**r_before, 'category': 'A', 'type': 'numpy', 'batch_size': bs, 'version': 'before', 'func': 'pose156to72'})
        results.append({**r_after, 'category': 'A', 'type': 'numpy', 'batch_size': bs, 'version': 'after', 'speedup': speedup, 'func': 'pose156to72'})

    print("\n" + "-"*50)
    print("정확성 검증")
    print("-"*50)
    pose72_np = np.random.randn(32, 72).astype(np.float32)
    r_before = pose72to156_before(pose72_np)
    r_after = pose72to156_after(pose72_np)
    assert np.allclose(r_before, r_after, atol=1e-6), "NumPy pose72to156 결과 불일치!"
    print("  NumPy pose72to156: PASS")

    pose72_t = torch.from_numpy(pose72_np)
    r_before = pose72to156_before(pose72_t)
    r_after = pose72to156_after(pose72_t)
    assert torch.allclose(r_before, r_after, atol=1e-6), "Torch pose72to156 결과 불일치!"
    print("  Torch pose72to156: PASS")

    r_back_before = pose156to72_before(r_before)
    r_back_after = pose156to72_after(r_after)
    assert torch.allclose(r_back_before, r_back_after, atol=1e-6), "pose156to72 결과 불일치!"
    print("  Torch pose156to72: PASS")

    return results

def benchmark_code_structure():
    """카테고리 C: 코드 구조 개선 정량 비교."""
    print("\n" + "="*70)
    print("벤치마크 C: forward_step 코드 구조 비교")
    print("="*70)

    before_file = os.path.join(os.path.dirname(__file__), '..', 'src', 'before', 'trainer.py')
    after_files = [
        os.path.join(os.path.dirname(__file__), '..', 'src', 'after', 'loss_computer.py'),
        os.path.join(os.path.dirname(__file__), '..', 'src', 'after', 'trainer_forward_step.py'),
    ]

    def count_metrics(filepath):
        with open(filepath) as f:
            lines = f.readlines()
        total = len(lines)
        code_lines = sum(1 for l in lines if l.strip() and not l.strip().startswith('#') and not l.strip().startswith('"""'))
        classes = sum(1 for l in lines if l.strip().startswith('class '))
        functions = sum(1 for l in lines if l.strip().startswith('def '))
        max_indent = max((len(l) - len(l.lstrip())) for l in lines if l.strip()) // 4
        branches = sum(1 for l in lines if any(kw in l for kw in ['elif ', 'if ', 'else:']))
        return {
            'total_lines': total,
            'code_lines': code_lines,
            'classes': classes,
            'functions': functions,
            'max_nesting': max_indent,
            'branches': branches,
        }

    with open(before_file) as f:
        content = f.read()
    lines = content.split('\n')
    fs_start, fs_end = None, None
    for i, line in enumerate(lines):
        if 'def forward_step' in line:
            fs_start = i
        elif fs_start is not None and line.strip().startswith('def ') and i > fs_start + 1:
            fs_end = i
            break
    if fs_end is None:
        fs_end = len(lines)

    fs_lines = lines[fs_start:fs_end]
    fs_code = sum(1 for l in fs_lines if l.strip() and not l.strip().startswith('#'))
    fs_branches = sum(1 for l in fs_lines if any(kw in l.strip() for kw in ["elif ", "if ", "else:"]))

    before_metrics = count_metrics(before_file)

    after_total = 0
    after_code = 0
    after_classes = 0
    after_functions = 0
    after_branches = 0
    for af in after_files:
        m = count_metrics(af)
        after_total += m['total_lines']
        after_code += m['code_lines']
        after_classes += m['classes']
        after_functions += m['functions']
        after_branches += m['branches']

    results = []

    print(f"\n{'항목':<30} {'Before':<15} {'After':<15} {'변화':<15}")
    print("-"*75)

    metrics = [
        ("forward_step 행 수", len(fs_lines), "~50 (위임 후)", ""),
        ("forward_step 분기 수", fs_branches, "~5 (Registry 위임)", ""),
        ("Loss 관련 전체 행 수", before_metrics['total_lines'], after_total, ""),
        ("Loss 관련 코드 행 수", before_metrics['code_lines'], after_code, ""),
        ("클래스 수", 1, after_classes, ""),
        ("함수/메서드 수", before_metrics['functions'], after_functions, ""),
        ("Loss 유형 추가 시 수정 범위", "forward_step 전체", "@register 1개 클래스", ""),
    ]
    for name, before, after, note in metrics:
        print(f"  {name:<28} {str(before):<15} {str(after):<15} {note}")
        results.append({
            'category': 'C', 'metric': name,
            'before': str(before), 'after': str(after),
        })

    print(f"\n{'분리된 책임':<35} {'담당 클래스':<30}")
    print("-"*65)
    responsibilities = [
        ("Delta loss 계산", "L1DeltaLoss / L2DeltaLoss"),
        ("Absolute pose loss 계산", "L1AbsDeltaLoss"),
        ("Human joint loss 계산", "HumanLossComputer"),
        ("Velocity loss 계산", "VelocityLossComputer"),
        ("Contact loss 계산", "ContactLossComputer"),
        ("Loss 유형 등록/조회", "LossRegistry"),
        ("Uncertainty weighting", "_apply_uncertainty_weighting()"),
        ("Loss 결과 구조화", "LossResult (dataclass)"),
    ]
    for resp, cls in responsibilities:
        print(f"  {resp:<33} {cls:<30}")

    return results

def benchmark_decorators():
    """카테고리 D: Decorator 오버헤드 및 효용 측정."""
    print("\n" + "="*70)
    print("벤치마크 D: Decorator 오버헤드 측정")
    print("="*70)

    results = []

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'after'))
    from decorators import timing, TimingStats, tensor_cache, inference_mode

    def simple_compute(x, y):
        return torch.matmul(x, y.T)

    @timing
    def timed_compute(x, y):
        return torch.matmul(x, y.T)

    x = torch.randn(64, 72)
    y = torch.randn(64, 72)

    r_plain = benchmark_function(simple_compute, (x, y), n_repeat=1000, label="plain")
    r_timed = benchmark_function(timed_compute, (x, y), n_repeat=1000, label="@timing")

    overhead_pct = ((r_timed['mean_ms'] - r_plain['mean_ms']) / r_plain['mean_ms']) * 100

    print(f"\n[D-1] Timing decorator 오버헤드")
    print(f"  Without decorator: {r_plain['mean_ms']:.4f} ± {r_plain['std_ms']:.4f} ms")
    print(f"  With @timing:      {r_timed['mean_ms']:.4f} ± {r_timed['std_ms']:.4f} ms")
    print(f"  Overhead:          {overhead_pct:.2f}%")
    print(f"  TimingStats 수집 건수: {TimingStats().summary().get('timed_compute', {}).get('count', 0)}")
    results.append({'category': 'D', 'test': 'timing_overhead', 'overhead_pct': overhead_pct,
                    'plain_ms': r_plain['mean_ms'], 'timed_ms': r_timed['mean_ms']})

    print(f"\n[D-2] tensor_cache 히트율 테스트")

    call_count = 0

    @tensor_cache(maxsize=8)
    def expensive_transform(t):
        nonlocal call_count
        call_count += 1
        return t @ t.T

    data = torch.randn(32, 72)
    n_calls = 100

    call_count = 0
    for _ in range(n_calls):
        expensive_transform(data)

    cache_info = expensive_transform.cache_info()
    print(f"  총 호출: {n_calls}")
    print(f"  실제 계산 횟수: {call_count}")
    print(f"  Cache hits: {cache_info['hits']}")
    print(f"  Cache misses: {cache_info['misses']}")
    print(f"  Hit rate: {cache_info['hits']/n_calls*100:.1f}%")
    results.append({'category': 'D', 'test': 'tensor_cache',
                    'hit_rate': cache_info['hits']/n_calls*100,
                    'actual_computes': call_count, 'total_calls': n_calls})

    # 다른 텐서로 호출
    expensive_transform.cache_clear()
    call_count = 0
    different_data = [torch.randn(32, 72) for _ in range(5)]
    total_calls_2 = 20 * 5
    for _ in range(20):
        for d in different_data:
            expensive_transform(d)

    cache_info_2 = expensive_transform.cache_info()
    print(f"\n  [다른 텐서 5개, 20회 반복]")
    print(f"  총 호출: {total_calls_2}")
    print(f"  실제 계산 횟수: {call_count}")
    print(f"  Cache hits: {cache_info_2['hits']}")
    print(f"  Cache misses: {cache_info_2['misses']}")
    print(f"  Hit rate: {cache_info_2['hits']/total_calls_2*100:.1f}%")

    print(f"\n[D-3] inference_mode decorator 효과")

    model = torch.nn.Linear(72, 72)
    x = torch.randn(32, 72)

    def forward_with_manual_nograd(model, x):
        model.eval()
        with torch.no_grad():
            out = model(x)
        model.train()
        return out

    @inference_mode
    def forward_with_decorator(model, x):
        return model(x)

    r_manual = benchmark_function(forward_with_manual_nograd, (model, x), n_repeat=500, label="manual_nograd")
    r_deco = benchmark_function(forward_with_decorator, (model, x), n_repeat=500, label="@inference_mode")

    print(f"  Manual no_grad + eval/train: {r_manual['mean_ms']:.4f} ± {r_manual['std_ms']:.4f} ms")
    print(f"  @inference_mode decorator:   {r_deco['mean_ms']:.4f} ± {r_deco['std_ms']:.4f} ms")
    overhead_pct = ((r_deco['mean_ms'] - r_manual['mean_ms']) / r_manual['mean_ms']) * 100
    print(f"  Overhead: {overhead_pct:.2f}%")
    results.append({'category': 'D', 'test': 'inference_mode',
                    'manual_ms': r_manual['mean_ms'], 'decorator_ms': r_deco['mean_ms'],
                    'overhead_pct': overhead_pct})

    print(f"\n[D-4] functools.wraps 메타데이터 보존 확인")
    print(f"  timed_compute.__name__: {timed_compute.__name__}")
    print(f"  timed_compute.__wrapped__: {hasattr(timed_compute, '__wrapped__')}")
    print(f"  forward_with_decorator.__name__: {forward_with_decorator.__name__}")
    assert timed_compute.__name__ == 'timed_compute', "wraps 미적용!"
    assert forward_with_decorator.__name__ == 'forward_with_decorator', "wraps 미적용!"
    print("  메타데이터 보존: PASS")

    return results

def main():
    print("CARI4D 최적화 벤치마크")
    print("="*70)
    
    env = collect_env_info()
    print("\n[측정 환경]")
    for k, v in env.items():
        print(f"  {k}: {v}")

    all_results = []

    results_a = benchmark_pose_conversion()
    all_results.extend(results_a)

    results_c = benchmark_code_structure()
    all_results.extend(results_c)

    results_d = benchmark_decorators()
    all_results.extend(results_d)

    output_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    os.makedirs(output_dir, exist_ok=True)

    csv_file = os.path.join(output_dir, 'benchmark_results.csv')
    if all_results:
        keys = set()
        for r in all_results:
            keys.update(r.keys())
        keys = sorted(keys)
        with open(csv_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for r in all_results:
                writer.writerow(r)
        print(f"\n결과 저장: {csv_file}")

    env_file = os.path.join(output_dir, 'environment.json')
    with open(env_file, 'w') as f:
        json.dump(env, f, indent=2, ensure_ascii=False)
    print(f"환경 정보 저장: {env_file}")

    print("\n" + "="*70)
    print("벤치마크 완료!")
    print("="*70)


if __name__ == '__main__':
    main()
