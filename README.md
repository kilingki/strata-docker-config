# strata-docker-config

**Qwen4-35B-A3B** 등 대형 MoE 모델을 Strata 계열 오프로딩 엔진으로 구동해 **입출력 컨텍스트 길이를 최대한 확보**하면서도, **InferSwap**과 호환되는 상주 도커 컨테이너(VRAM load/unload 제어)로 운영하기 위한 런타임 구성 프로젝트입니다.

## 대상 하드웨어

- **GPU**: NVIDIA GeForce RTX 3090 (24 GB VRAM, Ampere / SM86)
- **CPU**: Intel Core i5-12600K (16 threads, AVX2 / AVX-VNNI)
- **RAM**: 47 GiB (WSL2) + 32 GiB Swap
- **Docker**: 29.2.1 (NVIDIA Container Runtime)

## 디렉토리 구조

```text
strata-docker-config/
├── .env.example              # 호스트 포트, 모델 경로, 프로필, 엔진 백엔드 예시 설정
├── .dockerignore
├── .gitignore
├── LICENSE
├── README.md
├── pytest.ini
├── benchmarks/               # 성능 및 컨텍스트 길이 벤치마크 스크립트/결과
├── configs/
│   └── models/               # 모델별 실행 프로필
├── controller/               # InferSwap 호환 라이프사이클 컨트롤러 (예정)
├── docs/                     # 설계 및 분석 문서 (Git 제외, 로컬 전용)
├── local/                    # 로컬 전용 실험/메모 (Git 제외)
└── tests/                    # Stage 1 CPU 계약/설정 테스트 및 GPU 통합 테스트
```

## 로컬 문서 및 환경 설정

- 설계/분석 문서(`docs/`), 로컬 메모(`local/`), 실제 환경 변수 파일(`.env`)은 `.gitignore`로 Git 추적에서 제외되어 있습니다.
- 실행 전 `.env.example`을 `.env`로 복사해 호스트 모델 경로(`HOST_MODELS_DIR`) 등을 환경에 맞게 설정하세요.

## 진행 로드맵

1. **프로젝트 초기화 및 엔진 선정**: 스캐폴드 구성 완료 → `Strata` vs `PolyStrata` 최종 결정
2. **스토리지 점검 및 정리**: 기존 `Strata-data` (`Qwen3.8-Flash-Next`, ~72 GB) 유지/삭제 여부 결정
3. **InferSwap 아키텍처 설계**: 상주 컨테이너 + VRAM load/unload 컨트롤러 및 `prepare-inferswap` 계약 설계
4. **구현 및 검증**: `Dockerfile`, `docker-compose.yml`, 컨트롤러, 모델 팩 구성 및 장문 컨텍스트/VRAM unload 검증
