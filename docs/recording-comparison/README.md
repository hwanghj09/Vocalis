# 녹음 정제와 합성음 비교

기준 버전은 `11ad284`입니다. Chromium Voice Studio에서 음높이 조절을 0반음으로 두고 **“안녕하세요. 제 목소리입니다.”**를 사용했습니다. 모든 기준 음성과 내용 음성은 모델 프리셋으로 생성한 녹음입니다.

| 기능과 입력 | 수정 전 | 수정 후 |
| --- | --- | --- |
| 모델 소리 듣기 · 텍스트 읽기 | [WAV](preview-before.wav) | [WAV](preview-after.wav) |
| 녹음 따라 말하기 | [WAV](repeat-before.wav) | [WAV](repeat-after.wav) |
| 녹음 따라 말하기 · 다른 합성 화자 | [WAV](mixed-repeat-before.wav) | [WAV](mixed-repeat-after.wav) |

두 버전 각각에서 예시 버튼과 직접 입력한 텍스트의 WAV가 바이트 단위로 일치해서 표에는 한 쌍만 실었습니다.

## 입력과 재현

기준 모델에는 [합성 녹음 다섯 문장](../voice-comparison/calibration-synthetic.flac)을 사용했습니다. 따라 말하기에는 [첫 번째 낭독](../pronunciation-comparison/short-reference.wav)과 [혼합 화자 H1의 낭독](../timbre-comparison/round-2-audio/mixed-preview-reference.wav)을 각각 사용했습니다. 세 입력 모두 아래 명령으로 분홍색 잡음을 더했습니다.

```sh
ffmpeg -i "$input" -f lavfi -i 'anoisesrc=color=pink:amplitude=0.045:seed=42:sample_rate=48000' \
  -filter_complex '[0:a]aresample=48000,apad=pad_dur=0.4[s];[s][1:a]amix=duration=first:normalize=0' "$output"
```

각 버전에서 같은 기준 파일로 모델을 만든 뒤 예시를 듣고 같은 문장을 입력했습니다. 이어서 녹음 따라 말하기에서 두 내용 파일을 각각 선택하고 기준 목소리로 변환했습니다.

## 잡음과 울림

- 첫 번째 내용 파일을 16 kHz로 변환하고 정제 함수에 입력했습니다. 끝에 추가한 0.4초 중 처음 500개 샘플을 제외한 구간의 잡음 감쇠량은 11.69 dB에서 12.91 dB로, 원래 발화 구간의 신호 대 오차 비율은 22.90 dB에서 23.02 dB로 바뀌었습니다.
- 받침·연음이 있는 [긴 합성 문장](../pronunciation-comparison/long-reference.wav)에 고정 백색 잡음을 더한 별도 시험에서 한국어 오프라인 Zipformer 전사는 두 버전 모두 “창문밖에 꽃이 예쁘게 비었어요. 국물은 씻기 전에 드세요. 책을 읽고 나면 같이 산책할까요?”였습니다. “피었어요”와 “식기”의 기존 오인식은 남았습니다.
- 400 Hz 성분에 3.1 kHz 공진을 더한 시험 신호에서 두 성분의 상대 레벨은 기존 보정 뒤 −6.94 dB, 수정 후 −7.94 dB였습니다. 이 시험은 기준보다 과한 공진에 대한 필터 응답을 보여 줍니다. 실제 음성의 금속성에 대한 사람의 청취 평가는 별도로 진행하지 않았습니다.

## 발음과 화자 유사도

화자 유사도는 앱의 후보 선택에 쓰지 않는 WeSpeaker ResNet34로 평가했습니다. 비교 대상은 [기준 화자의 같은 문장](../voice-comparison/reference-synthetic.wav)이며 숫자는 임베딩의 코사인 유사도입니다. 전사는 한국어 Zipformer 오프라인 모델과 스트리밍 모바일 모델로 각각 확인했습니다. 아래 표의 일치는 띄어쓰기와 문장부호를 제외한 결과입니다. [인식 모델](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) · [WeSpeaker 평가 모델](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx)

| 출력 | 화자 유사도 전 → 후 | 오프라인 전 → 후 | 스트리밍 전 → 후 |
| --- | ---: | --- | --- |
| 모델 예시 · 텍스트 | 0.898 → 0.899 | 원문 일치 → 일치 | 원문 일치 → 일치 |
| 녹음 따라 말하기 | 0.427 → 0.431 | “제 목소리 인다” → 원문 일치 | “목소리다” → 원문 일치 |
| 혼합 화자 H1 따라 말하기 | 0.289 → 0.283 | “제 목소리가” → 동일 | “젤 못 보드립니다” → “목소리다” |

문자 오류 수(원문 12음절)는 첫 번째 따라 말하기에서 오프라인 2 → 0, 스트리밍 3 → 0이며, H1에서는 오프라인 3 → 3, 스트리밍 5 → 3입니다. H1의 출력은 중앙 음높이가 217.4 Hz에서 209.0 Hz로 바뀌어 기준 낭독의 204.9 Hz에 가까워졌습니다. 다만 화자 유사도는 소폭 낮아졌고 두 인식기 모두 문장 끝에 오류가 있습니다.

KSS 파형의 겹침 위치를 더 세밀하게 찾는 변경은 추가 인사말에서 끝음절 인식을 악화시켜 제외했습니다. 기준과 비슷한 입력을 직접 필터링하면 화자 점수는 올랐지만 예시 문장의 후반부 인식이 나빠져 제외했습니다.
