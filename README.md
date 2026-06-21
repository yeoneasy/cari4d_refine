# CARI4D 코드 최적화 과제

## 연구 코드 소개

**CARI4D** (Category Agnostic 4D Reconstruction of Human-Object Interaction)는 비디오에서 4D 인간-물체 상호작용을 복원하는 CVPR 2026 논문의 구현체이다.

### 파이프라인 구조
```
Video → Depth Estimation → Human Pose (NLF) → Pose Alignment
     → Object Pose (FoundationPose) → Temporal Refinement (CoCoNet) → 4D Output
```

### 최적화 대상
- `lib_smpl/__init__.py`: SMPL 포즈 변환 함수 (`pose72to156`, `pose156to72`)
- `learning/training/trainer.py`: 학습 루프의 loss 계산 (`forward_step`, 330행)
- Decorator 기반 부가 로직 분리 (timing, caching, inference mode)

## 프로젝트 구조

```
submission/
├── README.md
├── requirements.txt
├── src/
│   ├── before/          # 최적화 전 원본 코드
│   │   ├── lib_smpl_init.py
│   │   ├── trainer.py
│   │   └── Utils.py
│   └── after/           # 최적화 후 코드
│       ├── lib_smpl_init.py    # 카테고리 A: 자료구조 캐싱
│       ├── loss_computer.py    # 카테고리 C: Loss 클래스 분리
│       ├── trainer_forward_step.py  # 카테고리 C: 리팩터링된 forward_step
│       └── decorators.py       # 카테고리 D: 데코레이터
├── benchmark/
│   └── run_benchmark.py        # 벤치마크 스크립트
└── results/
    ├── benchmark_results.csv   # 벤치마크 결과
    └── environment.json        # 실행 환경 정보
```

## 적용 카테고리

### A. 자료구조 및 복잡도 기반 개선
- `pose72to156()`: 매 호출 `np.zeros((156,))` 생성 → 모듈 수준 사전 할당 + `lru_cache`
- `get_smpl()`: 매 호출 SMPLLayer 생성 → `dict` 기반 싱글턴 캐시
- `pose156to72()`: torch/numpy × batched/single 4개 분기 → `...` 연산자로 통합

### C. Class 기반 구조 개선 및 단일책임원칙
- `forward_step()` 330행 → `LossRegistry` + 개별 Loss 클래스로 분리
- `LossResult` dataclass로 결과 구조화
- `HumanLossComputer`, `VelocityLossComputer`, `ContactLossComputer` 분리
- 새 loss 유형 추가 시 `@LossRegistry.register` 한 줄로 등록

### D. Decorator 기반 개선
- `@timing`: 실행 시간 측정 + 통계 수집 (TimingStats 싱글턴)
- `@tensor_cache`: 텐서 data_ptr 기반 캐시 (lru_cache의 tensor 버전)
- `@inference_mode`: `torch.no_grad` + `model.eval/train` 자동 전환
- `@validate_pose_input`: 포즈 텐서 shape 검증

## 실행 방법

### 환경 설정
```bash
conda activate cari4d
pip install -r requirements.txt
```

### 벤치마크 실행
```bash
cd submission
conda run -n cari4d python benchmark/run_benchmark.py
```

## 주요 결과 요약

### 카테고리 A: pose72to156 성능
| 환경 | Batch Size | Before (ms) | After (ms) | Speedup |
|------|-----------|-------------|------------|---------|
| GPU  | 1         | 0.178       | 0.062      | 2.88x   |
| GPU  | 128       | 0.153       | 0.055      | 2.81x   |
| GPU  | 512       | 0.289       | 0.072      | 4.02x   |
| NumPy| 512       | 0.070       | 0.033      | 2.12x   |

### 카테고리 C: 코드 구조
| 항목 | Before | After |
|------|--------|-------|
| forward_step 행 수 | 331 | ~50 |
| 분기(if/elif) 수 | 50 | ~5 |
| 책임 분리된 클래스 수 | 1 | 10 |

### 카테고리 D: Decorator
| 항목 | 결과 |
|------|------|
| tensor_cache 히트율 (동일 텐서) | 99.0% |
| tensor_cache 히트율 (5종 텐서) | 95.0% |
| inference_mode 오버헤드 | ~0% |
| functools.wraps 메타데이터 보존 | PASS |

## 측정 환경
- OS: Ubuntu 24.04 (Linux 6.8.0)
- Python: 3.10.20
- PyTorch: 2.6.0+cu124
- GPU: NVIDIA RTX 6000 Ada Generation
- CUDA: 12.4
