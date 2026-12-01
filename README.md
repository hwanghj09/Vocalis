# Vocalis

Vocalis는 음성의 진동·공명 특성을 측정하고, 그 특성을 설명하는 가상 성도 모델을 탐색하는 연구 스튜디오입니다. 웹 앱의 음성 분석과 합성은 브라우저에서 실행됩니다. CHIMERA의 실제 Rust 엔진을 WebAssembly로 빌드하며, 교육용 균일관 FDTD 계산은 별도로 구현했습니다.

## 웹 개발

Node.js 24, Git, Rust 1.96.0이 필요합니다.

```sh
rustup toolchain install 1.96.0 --profile minimal --target wasm32-unknown-unknown
rustup override set 1.96.0
npm ci
npm run engine
npm run dev
```

Vite가 표시한 주소를 엽니다. 마이크 녹음에는 HTTPS 또는 localhost와 브라우저 권한이 필요합니다. WAV, MP3, M4A, FLAC, OGG의 디코딩 지원은 운영체제와 브라우저에 따라 달라집니다. 단일 화자의 음성 사용 동의를 먼저 확인하고 파일을 올리거나 녹음하세요. 오디오는 웹 앱의 서버로 전송되지 않으며, 세션을 저장하면 현재 브라우저의 IndexedDB에 보관됩니다.

| 작업 공간 | 기능 |
| --- | --- |
| Dashboard | 예제 분석, 품질, 최근 세션 저장 및 복원 |
| Audio Lab | 녹음, 파일 가져오기, 5·10·20·40·60초 분석, 오디오 삭제 |
| Voice Anatomy | CHIMERA 성도 단면과 3D, 지속 모음·IPA·음표 합성, WAV 내보내기 |
| Physics Lab | 질량–용수철, 반사 및 투과, 균일관 공명과 FDTD 진행파 |
| Analysis Lab | F0, F1–F4, HNR, Jitter, Shimmer, 배음, 강도, 역추정 |
| Experiment Lab | A–G 반복 실험, 비교 그래프, JSON·CSV |
| Research Report | 세션 및 실험 결과, MD·JSON·PDF, 세션 전체 삭제 |

합성 WAV는 파일명과 WAV INFO 메타데이터에 합성 음성으로 표시합니다. IPA 입력 예시는 `ma mi mu`와 `a i u e o`입니다. 한국어 텍스트를 연결 발화용 조음 시퀀스로 바꾸는 기능은 이 인터페이스의 검증 범위 밖입니다.

## 선택형 로컬 연구 도구

Python 3.12에서 실행합니다. SciPy와 Praat/Parselmouth 측정값을 웹 알고리즘과 독립적으로 비교할 수 있습니다. 로컬 실험 API는 설정과 수치 데이터를 SQLite에 저장합니다.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r research/requirements.txt
python -m research 녹음.wav --seconds 20
python -m uvicorn research.app:app --host 127.0.0.1 --port 8765
```

API 문서는 로컬 서버의 `/docs`에서 확인할 수 있습니다. `POST /analyze?seconds=20`은 요청 본문의 오디오를 분석하고 원본을 저장하지 않습니다. `POST /runs`, `GET /runs/{id}`, `DELETE /runs/{id}`는 실험 기록을 관리합니다. `VOCALIS_DB`로 SQLite 경로를 지정할 수 있습니다. 정적 Pages 사이트는 이 로컬 서버 없이 동작합니다.

## 검증 및 배포

```sh
npm run engine -- --test
npm test
npm run build
npx playwright-core install chromium
npm run test:browser
python -m pytest research
```

기기에 설치된 Chromium을 사용하려면 `CHROMIUM_PATH=/path/to/chromium npm run test:browser`로 실행합니다. 테스트는 알려진 주파수와 공명, 격자 수렴, 경계 반사, 역추정, 합성 WAV 메타데이터 및 브라우저의 주요 사용 흐름을 검증합니다.

GitHub에서 **Settings → Pages → Build and deployment → Source → GitHub Actions**를 선택하면 `Vocalis CI and Pages` 워크플로가 `main`을 검증한 후 Pages에 게시합니다. 처음 활성화한 뒤 **Actions → Vocalis CI and Pages → Run workflow**로 다시 실행할 수 있습니다. 프로젝트 경로 배포를 위해 JS, CSS, 워커와 WASM을 상대 경로로 번들링합니다.

연구 방법과 해석 범위는 [연구 방법](docs/research-methods.md)에 기록했습니다. CHIMERA는 [고정 리비전](https://github.com/jamesondh/chimera-vocal-synth/tree/9ce7771455630d616f29a4aa5cf1e152643ddb75)을 빌드하며, 배포 파일에 원본 MIT 라이선스를 포함합니다.
