"""Generate the synthetic anchors and held-out Korean recordings for the likeness comparison."""

import argparse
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
    parser.add_argument('--anchors', action='store_true')
    options = parser.parse_args()
    output, model = options.output, options.model
    output.mkdir(parents=True, exist_ok=True)
    voice_file = model / 'voice.bin'
    if options.anchors:
        engine = runtime(model, voice_file)
        for preset in range(10):
            write_wav(output / f'anchor-{preset}.wav', recording(engine, preset, ANCHOR_TEXT))
        return

    bank = voice_file.read_bytes()
    for name, weights in HOLDOUT.items():
        style = output / f'{name}-style.bin'
        style.write_bytes(mixed_style(bank, weights))
        engine = runtime(model, style)
        write_wav(output / f'{name}-calibration.wav', recording(engine, 0, CALIBRATION_TEXT))
        for label, text in EVALUATION_TEXT.items():
            write_wav(output / f'{name}-{label}-ref.wav', speak(engine, 0, text))
    (output / 'holdout.json').write_text(json.dumps({
        'calibration': CALIBRATION_TEXT, 'evaluation': EVALUATION_TEXT, 'voices': HOLDOUT,
    }, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
