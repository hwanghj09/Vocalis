# 한국어 읽기의 기준 음색 비교

후속 개선과 미사용 음성 검증은 [한국어 음색 유사도 2차 평가](round-2.md)에 있습니다.

**모델 소리 듣기**와 **텍스트 음성 만들기**가 공유하는 한국어 합성을 비교했습니다. 기준 음성·모델용 녹음·평가 음원은 모두 합성입니다. 현준님의 녹음과 통화 음성은 사용하지 않았습니다.

## 기준 녹음으로부터 발화 스타일 추정

기존 한국어 합성은 고정된 Supertonic 스타일로 초안을 만들고 OpenVoice로 녹음 음색을 입혔습니다. 새 경로는 먼저 기준 녹음의 CAM++ 특징을 네 개의 별도 한국어 문장으로 구축한 스타일 특징과 비교합니다. 한 스타일 또는 두 스타일의 혼합으로 목소리를 설명할 수 있으면, 그 비율로 음색과 발화 길이 설정을 합성 단계부터 적용합니다. 이후 기준 녹음의 대역별 에너지를 약하게 적용하고 음색과 자음의 시간적 변화를 확인합니다. 모델이 설명하기 어려운 목소리에는 기존 변환을 사용합니다. 새 경로의 음높이 조절은 사용자가 설정한 반음을 적용하며, 기본값에서는 선택한 스타일의 자연스러운 억양을 사용합니다.

## 평가 방법

- 이전 평균 0.720의 재현에는 [기존 발음 평가](../pronunciation-comparison/README.md)의 프리셋 A, C, D와 네 문장 12건을 그대로 사용했습니다. 기준선은 `b8bc5d8`에서 도입한 합성이며 `2748107` 공개판까지 한국어 경로가 같습니다.
- 별도 평가는 표준 프리셋 특징에 넣지 않은 네 가지 합성 음색을 미리 고정했습니다. Supertonic 스타일 벡터를 각각 1·6번 64:36, 3·8번 55:45, 5·9번 75:25, 6·8번 55:45로 혼합해 만들었습니다. 같은 계열 모델에서 만든 새로운 음색이라는 범위가 있습니다. 각 음색의 다섯 문장으로 기준 녹음을 만든 뒤, 평가에는 그 녹음에 없는 세 문장을 사용했습니다. [문장과 합성 음원 생성 코드](../../scripts/voice-likeness-fixtures.py)
- 모델 계열이 달라지는 경우를 확인하기 위해 Mimic 3 KSS의 합성 음성도 같은 다섯 문장으로 모델을 만들고, 별도 평가 문장 세 개를 추가로 생성했습니다. 두 버전 모두 같은 기준 모델을 사용했습니다. [Mimic 3 KSS 모델](https://github.com/MycroftAI/mimic3-voices/tree/master/voices/ko_KO/kss_low)
- 유사도는 WAV를 16kHz로 맞춘 뒤, 별도 낭독과 비교한 WeSpeaker ResNet34 임베딩의 코사인 유사도를 발화별로 계산해 평균했습니다. WeSpeaker는 앱의 스타일 추정이나 합성 후보 선택에 사용하지 않습니다. [WeSpeaker 배포본](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models)
- 발음은 기존과 같은 한국어 Zipformer 및 Whisper Tiny 두 자동 인식기에서 비교했습니다. 공백과 문장부호를 제외한 문자 편집 거리를 문장별로 계산해 평균했습니다. 이 수치는 실제 청취 평가와 차이가 있을 수 있습니다. [한국어 Zipformer와 Whisper Tiny](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models)

## 기존 12건 결과

| 지표 | 수정 전 | 수정 후 |
| --- | ---: | ---: |
| WeSpeaker 코사인 유사도 | 0.720 | **0.926** |
| Zipformer 문자 오류율 | 16.2% | 8.0% |
| Whisper Tiny 문자 오류율 | 25.2% | 18.1% |

개별 사례로 화자 A의 “옷을 입고 밖으로 나갑니다”에서 Zipformer는 문장 끝을 “나간다”로 인식했고 Whisper Tiny는 같은 문장을 두 번 출력했습니다. 화자 C의 예시에서는 Zipformer가 “제”를 한 번 빠뜨렸습니다. 문자 오류율은 두 인식기 모두 평균적으로 낮아졌습니다.

## 튜닝에 쓰지 않은 15건 결과

| 평가 음성 | 문장 수 | WeSpeaker 수정 전 → 후 | Zipformer 문자 오류율 | Whisper Tiny 문자 오류율 |
| --- | ---: | ---: | ---: | ---: |
| Supertonic 혼합 음색 4종 | 12 | 0.720 → **0.887** | 30.4% → 11.2% | 36.2% → 20.5% |
| Mimic 3 KSS 1종 | 3 | 0.788 → 0.788 | 6.7% → 6.7% | 22.8% → 22.8% |
| 전체 5종 | 15 | 0.733 → **0.867** | 25.6% → 10.3% | 33.5% → 21.0% |

평가 15건에서 두 인식기의 문자 오류율은 발화별로 같거나 낮아졌습니다. 전체 평균은 목표인 0.80을 넘겼습니다. 혼합 음색 H1의 세 문장은 평균 0.7989였고, Mimic 3의 세 문장은 기존 경로를 사용해 WAV가 그대로였습니다. 실제 사람의 목소리에서 얻는 점수와 자연스러움은 이번 합성 음성 평가의 범위 밖입니다. [발화별 점수와 전사](metrics.json)

## 비교 WAV

| 문장과 화자 | 기준 낭독 | 수정 전 | 수정 후 |
| --- | --- | --- | --- |
| 화자 A · 안녕하세요. 제 목소리입니다. | [WAV](../pronunciation-comparison/short-reference.wav) | [WAV](../pronunciation-comparison/short-after.wav) | [WAV](preview-after.wav) |
| 화자 A · 창문 밖에 꽃이 예쁘게 피었어요. 국물은 식기 전에 드세요. 책을 읽고 나면 같이 산책할까요? | [WAV](../pronunciation-comparison/long-reference.wav) | [WAV](../pronunciation-comparison/long-after.wav) | [WAV](long-after.wav) |
| 별도 합성 음색 H2 · 안녕하세요. 제 목소리입니다. | [WAV](holdout-preview-reference.wav) | [WAV](holdout-preview-before.wav) | [WAV](holdout-preview-after.wav) |

화자 A의 수정 후 WAV는 Chromium의 Voice Studio에서 기준 음성을 불러와 만들었습니다. 예시 문장은 **모델 소리 듣기**와 **텍스트 음성 만들기**에서 바이트 단위로 일치했습니다. H2는 브라우저에서 두 버튼이 공유하는 합성 작업을 같은 기준 모델로 실행했습니다.
