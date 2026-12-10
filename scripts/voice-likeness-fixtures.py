"""Generate the synthetic anchors and held-out Korean recordings for the likeness comparison."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import sherpa_onnx
from scipy.io.wavfile import write
from scipy.signal import resample_poly


ANCHOR_TEXT = [
    '얇은 구름 사이로 해가 비칩니다.',
    '어제 시장에 가서 사과와 포도를 샀어요.',
    '밖에서 들리는 바람 소리가 조금 커졌네요.',
    '이번 주말에는 새로운 요리를 배울까요?',
]
CALIBRATION_TEXT = [
    '작은 강을 따라 걸으며 멀리 보이는 산을 바라봤어요.',
    '점심을 먹고 친구에게 도착했다고 연락했습니다.',
    '이런 맑은 날에는 자전거를 타러 가고 싶어요.',
    '냉장고에 넣어 둔 과일을 아침에 꺼냈습니다.',
    '한동안 쓴 가방을 깨끗하게 손질했어요.',
]
EVALUATION_TEXT = {
    'preview': '안녕하세요. 제 목소리입니다.',
    'read': '밤늦게 옆집에 택배가 왔어요. 상자를 열어 안에 든 책을 읽어 볼까요?',
    'request': '젖은 옷은 밖에 널고, 식탁 위에 따뜻한 국을 놓아 주세요.',
}
HOLDOUT = {
    'h1': {1: 0.64, 6: 0.36},
    'h2': {3: 0.55, 8: 0.45},
    'h3': {5: 0.75, 9: 0.25},
    'h4': {6: 0.55, 8: 0.45},
}
BLEND_ANCHOR_TEXT = [
    '도시의 골목마다 오래된 이야기가 숨어 있습니다.',
    '연필로 표시한 곳을 다시 한 번 읽어 주세요.',
    '날씨가 좋으면 나무 아래에서 책을 펼칠까요?',
]
UNSEEN_CALIBRATION_TEXT = [
    '창고를 열어 선반 위의 상자를 내려놓았습니다.',
    '우산을 접고 현관 앞에 잠시 서 있었어요.',
    '우리 동네에는 작은 꽃집이 두 군데 있습니다.',
    '물에 씻은 사과를 반으로 나누어 먹었어요.',
    '새로 배운 방법을 공책에 정리해 두었습니다.',
]
UNSEEN_EVALUATION_TEXT = {
    'intro': '처음 인사드립니다. 오늘도 반갑습니다.',
    'read': '강 건너 마을에 작은 축제가 열렸어요. 같이 다리를 건너 구경할까요?',
    'request': '접은 종이를 책 사이에 끼우고, 남은 붓은 깨끗이 씻어 주세요.',
}
UNSEEN = {
    'n1': {0: 0.73, 2: 0.18, 5: 0.09},
    'n2': {1: 0.57, 9: 0.43},
    'n3': {2: 0.44, 4: 0.32, 0: 0.24},
    'n4': {6: 0.28, 7: 0.49, 9: 0.23},
}
CONFIRMATION_CALIBRATION_TEXT = [
    '학교 앞 정류장에서 버스를 기다렸습니다.',
    '정원에 물을 뿌리고 걷는 길을 쓸었어요.',
    '시계를 보니 돌아갈 시간이 되었습니다.',
    '따뜻한 이불을 접어서 옷장에 넣어 두었어요.',
    '소리를 조금 낮추고 다시 한 번 읽어 봅시다.',
]
CONFIRMATION_EVALUATION_TEXT = {
    'intro': '안녕하십니까. 만나 뵙게 되어 반갑습니다.',
    'read': '비바람이 세져서 창고 문을 닫았어요. 정문으로 돌아가서 다시 만날까요?',
    'request': '책상 위에 남은 접시를 닦고, 바닥에 떨어진 종이는 주워 주세요.',
}
CONFIRMATION = {
    'p1': {0: 0.55, 3: 0.28, 2: 0.17},
    'p2': {1: 0.58, 7: 0.42},
    'p3': {2: 0.59, 5: 0.41},
    'p4': {6: 0.55, 8: 0.22, 9: 0.23},
}


def runtime(model_dir, style):
    names = ('duration_predictor', 'text_encoder', 'vector_estimator', 'vocoder')
    config = sherpa_onnx.OfflineTtsSupertonicModelConfig()
    config.tts_json = str(model_dir / 'tts.json')
    config.unicode_indexer = str(model_dir / 'unicode_indexer.bin')
    config.voice_style = str(style)
    for name in names:
        setattr(config, name, str(model_dir / f'{name}.int8.onnx'))
    model = sherpa_onnx.OfflineTtsModelConfig()
    model.num_threads = 2
    model.supertonic = config
    return sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=model))


def speak(engine, preset, text):
    config = sherpa_onnx.GenerationConfig()
    config.sid = preset
    config.num_steps = 8
    config.extra = {'lang': 'ko'}
    pcm = np.asarray(engine.generate(text, config).samples, dtype=np.float32)
    return resample_poly(pcm, 160, 441)


def recording(engine, preset, texts):
    pause = np.zeros(3200, dtype=np.float32)
    return np.concatenate([part for text in texts for part in (speak(engine, preset, text), pause)])


def write_wav(path, signal):
    write(path, 16000, np.round(np.clip(signal, -1, 1) * 32767).astype(np.int16))


def mixed_style(source, weights):
    count, timbre, duration, header = 10, 50 * 256, 8 * 16, 48
    if len(source) != header + count * (timbre + duration) * 4:
        raise ValueError('Expected the Supertonic 3 INT8 style bank')
    result = bytearray(source)
    for size, offset in [(timbre, header), (duration, header + count * timbre * 4)]:
        bank = np.frombuffer(source, '<f4', count=count * size, offset=offset).reshape(count, size)
        slot = np.frombuffer(result, '<f4', count=size, offset=offset)
        slot[:] = sum(weight * bank[index] for index, weight in weights.items())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='unpacked Supertonic 3 INT8 distribution')
    parser.add_argument('output', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--anchors', action='store_true')
    mode.add_argument('--blend-anchors', action='store_true')
    mode.add_argument('--unseen', action='store_true')
    mode.add_argument('--confirmation', action='store_true')
    mode.add_argument('--manifest', type=Path, help='synthesize the Supertonic voices in a fixed evaluation manifest')
    options = parser.parse_args()
    output, model = options.output, options.model
    output.mkdir(parents=True, exist_ok=True)
    voice_file = model / 'voice.bin'
    if options.anchors:
        engine = runtime(model, voice_file)
        for preset in range(10):
            write_wav(output / f'anchor-{preset}.wav', recording(engine, preset, ANCHOR_TEXT))
        return

    if options.blend_anchors:
        voices = {f'pair-{a}-{b}': {a: 0.5, b: 0.5} for a, b in combinations(range(10), 2)}
        for a in range(6):
            for b in range(6, 10):
                for percent in (35, 65):
                    weight = percent / 100
                    voices[f'pair-{a}-{b}-{percent}'] = {a: 1 - weight, b: weight}
        calibration, evaluation = BLEND_ANCHOR_TEXT, {}
    elif options.unseen:
        voices = UNSEEN
        calibration, evaluation = UNSEEN_CALIBRATION_TEXT, UNSEEN_EVALUATION_TEXT
    elif options.confirmation:
        voices = CONFIRMATION
        calibration, evaluation = CONFIRMATION_CALIBRATION_TEXT, CONFIRMATION_EVALUATION_TEXT
    elif options.manifest:
        manifest = json.loads(options.manifest.read_text(encoding='utf-8'))
        calibration, evaluation = manifest['calibration'], manifest['evaluation']
        voices = {name: {int(preset): weight for preset, weight in voice['weights'].items()}
                  for name, voice in manifest['voices'].items() if voice['family'] == 'Supertonic'}
    else:
        voices = HOLDOUT
        calibration, evaluation = CALIBRATION_TEXT, EVALUATION_TEXT

    bank = voice_file.read_bytes()
    for name, weights in voices.items():
        style = output / f'{name}-style.bin'
        style.write_bytes(mixed_style(bank, weights))
        engine = runtime(model, style)
        phrases = calibration[:2] if options.blend_anchors and name.count('-') == 3 else calibration
        write_wav(output / f'{name}-calibration.wav', recording(engine, 0, phrases))
        for label, text in evaluation.items():
            write_wav(output / f'{name}-{label}-ref.wav', speak(engine, 0, text))
    if not options.manifest:
        (output / 'holdout.json').write_text(json.dumps({
            'calibration': calibration, 'evaluation': evaluation, 'voices': voices,
        }, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
