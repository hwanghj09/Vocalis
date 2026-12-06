# Vocalis

Vocalis는 목소리를 녹음해 3D 발성 모델을 만들고, 원하는 문장이나 다른 녹음을 그 목소리로 들려주는 웹 앱입니다. 한국어 텍스트는 한국어를 학습한 발음 모델로 읽고, OpenVoice V2가 기준 녹음에서 측정한 화자의 음색을 적용합니다. CHIMERA는 3D 성도와 물리 합성에 사용합니다. 모든 계산은 브라우저에서 실행합니다.

## 내 목소리로 말하기

1. **Voice Studio**에서 모델 생성에 동의받은 목소리로 화면의 대본을 편한 속도로 읽습니다. 조용한 환경에서 **아·에·이·오·우·어·으**를 1–2초씩 발음하고 모음 사이에 잠깐 쉽니다. 문장은 자연스럽게 읽습니다. 약 40–90초 분량을 권장하며, **다음 문장**으로 직접 넘기거나 대본 전체를 이어 읽을 수 있습니다.
2. **녹음 끝내기**를 누르면 최대 120초의 녹음에서 배경 잡음을 줄이고 여러 발성 구간을 비교해 3D 성도와 화자 특징을 추정합니다. 음성 파일을 올려도 처음 120초까지 사용합니다. 3D 성도를 돌려보고 모델의 예시 문장을 들을 수 있습니다.
3. **텍스트로 말하기**에서 한글이나 영어 문장을 입력하거나, **녹음 따라 말하기**에서 변환에 동의받은 별도 화자의 음성을 불러옵니다. 음높이를 조절한 뒤 생성한 결과를 재생하거나 WAV로 저장합니다.

기준 음성과 내용 음성에서 잡음을 줄인 뒤 **원본**과 **잡음 제거**로 들어보고, 정제한 음성을 WAV로 저장할 수 있습니다. 예전에 저장한 목소리에 기준 녹음이 있으면 생성할 때 화자 특징을 자동으로 추가합니다. **녹음으로 모델 다시 맞추기**로도 갱신할 수 있습니다.

텍스트는 180자까지 입력할 수 있습니다. 녹음 따라 말하기는 최대 60초의 발화를 같은 길이로 변환하고, 원래 쉼 구간을 유지합니다. 변환한 짧은 구간에서 기준 화자와의 유사도와 발화의 시간 변화를 비교해 음색을 보정할 수 있습니다. 한국어 텍스트 합성은 기준 녹음의 대역별 에너지 비율을 반영합니다. 결과에 **녹음 기반 합성** 또는 **물리 모델 합성**을 표시합니다. 브라우저가 녹음 기반 엔진을 실행할 수 없으면 물리 모델을 사용합니다. 처음 한국어 합성과 녹음 변환을 사용할 때 모델과 실행 파일을 각각 약 98 MB와 58 MB 불러옵니다. 처리 시간은 기기와 음성 길이에 따라 달라집니다. 내용 음성과 변환 결과는 열린 세션의 메모리에 보관합니다. 기준 모델은 **목소리 저장**으로 다시 불러올 수 있습니다.

## 웹 개발

Node.js 24, Git, Rust 1.96.0, Python 3.12가 필요합니다.

```sh
rustup toolchain install 1.96.0 --profile minimal --target wasm32-unknown-unknown
rustup override set 1.96.0
npm ci
npm run engine
python3 -m pip install onnx==1.23.2
npm run voice-models
npm run dev
```

Vite가 표시한 주소를 엽니다. 마이크 녹음에는 HTTPS 또는 localhost와 브라우저 권한이 필요합니다. WAV, MP3, M4A, FLAC, OGG의 디코딩 지원은 운영체제와 브라우저에 따라 달라집니다. 단일 화자의 음성 사용 동의를 먼저 확인하고 파일을 올리거나 녹음하세요. 오디오는 웹 앱의 서버로 전송되지 않으며, 세션을 저장하면 현재 브라우저의 IndexedDB에 보관됩니다.

| 작업 공간 | 기능 |
| --- | --- |
| Voice Studio | 녹음 대본, 자동 3D 발성 모델, 한글·영어 TTS, 음높이 조절, 녹음 따라 말하기 |
| Dashboard | 예제 분석, 품질, 최근 세션 저장 및 복원 |
| Audio Lab | 녹음, 파일 가져오기, 5·10·20·40·60초 분석, 오디오 삭제 |
| Voice Anatomy | CHIMERA 성도 단면과 3D, 지속 모음·IPA·음표 합성, WAV 내보내기 |
| Physics Lab | 질량–용수철, 반사 및 투과, 균일관 공명과 FDTD 진행파 |
| Analysis Lab | F0, F1–F4, HNR, Jitter, Shimmer, 배음, 강도, 역추정 |
| Experiment Lab | A–G 반복 실험, 비교 그래프, JSON·CSV |
| Research Report | 세션 및 실험 결과, MD·JSON·PDF, 세션 전체 삭제 |

연구 화면은 **분석·실험 도구**에서 열 수 있습니다. 합성 WAV는 파일명과 WAV INFO 메타데이터에 합성 음성으로 표시합니다. 영어 TTS는 빌드에 포함된 CMU 발음 사전을 사용합니다.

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

`npm run voice-models`는 고정된 OpenVoice V2·CAM++ ONNX 그래프, Supertonic 3 INT8 배포본, 한국어 Mimic 3 VITS 자료의 SHA-256을 확인합니다. 모델은 필요할 때 브라우저에서 불러옵니다. 배포 파일의 `licenses/`에는 모델과 ONNX Runtime의 라이선스를 넣습니다. [OpenVoice V2](https://github.com/myshell-ai/OpenVoice) · [OpenVoice ONNX 그래프](https://github.com/santiquiroz/port-openvoice-onnx/releases/tag/models-v1.0) · [CAM++ ONNX 그래프](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) · [Supertonic 3](https://github.com/supertone-oss-archive/supertonic) · [Mimic 3 한국어 모델](https://github.com/MycroftAI/mimic3-voices/tree/master/voices/ko_KO/kss_low)

한국어 발음은 Supertonic 3에서 생성합니다. 모델을 불러오지 못하거나 음색 변환 후 발화 검사에서 탈락하면 Mimic 3 VITS와 eSpeak NG Emscripten 0.3.5로 합성합니다. [Emscripten 배포본과 빌드 방법](https://github.com/echogarden-project/espeak-ng-emscripten/tree/ea36b43595facf07f1c5dc487b9f0de3340c1b5e) · [해당 eSpeak NG 소스](https://github.com/echogarden-project/espeak-ng/tree/fork)

연구 방법과 해석 범위는 [연구 방법](docs/research-methods.md)에 기록했습니다. CHIMERA는 [고정 리비전](https://github.com/jamesondh/chimera-vocal-synth/tree/9ce7771455630d616f29a4aa5cf1e152643ddb75)을 빌드하며, 배포 파일에 원본 MIT 라이선스를 포함합니다.
