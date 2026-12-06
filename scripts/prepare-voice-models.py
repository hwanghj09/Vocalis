"""Prepare the pinned speaker conversion and Korean speech models."""

import hashlib
from pathlib import Path
from shutil import copyfileobj
from tarfile import open as open_tar
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import onnx
from onnx import helper, numpy_helper

RELEASE = 'https://github.com/santiquiroz/port-openvoice-onnx/releases/download/models-v1.0/'
SPEAKER_SHA = 'f1fc0df76c84f705eb085e7ac73eda6946970db4c60fc475cb339d0ef8f38ffc'
CONVERTER_SHA = '2bb579392dff2e821fd8bd60ab3758b3cfd30a6c3b1d9b0553eebc99a7b06361'
SPEAKER_VERIFIER_RELEASE = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/'
SPEAKER_VERIFIER_ASSET = '3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx'
SPEAKER_VERIFIER_SHA = '53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b'
KOREAN_PACKAGE = 'vits-mimic3-ko_KO-kss_low'
KOREAN_RELEASE = f'https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{KOREAN_PACKAGE}.tar.bz2'
KOREAN_SHA = 'f015d1d15a52ed00d6fe22757c5ef4a74283c53daf829c838fa5c22616ed789c'
SUPERTONIC_PACKAGE = 'sherpa-onnx-supertonic-3-tts-int8-2026-05-11'
SUPERTONIC_RELEASE = f'https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{SUPERTONIC_PACKAGE}.tar.bz2'
SUPERTONIC_SHA = '82fa96f91c4ef8abaae3a14a3f4153facf88bed821d1f7331cec2700f432c427'
SUPERTONIC_FILES = ('duration_predictor.int8.onnx', 'text_encoder.int8.onnx', 'vector_estimator.int8.onnx',
                    'vocoder.int8.onnx', 'unicode_indexer.bin', 'voice.bin')
ESPEAK_RELEASE = 'https://raw.githubusercontent.com/echogarden-project/espeak-ng-emscripten/ea36b43595facf07f1c5dc487b9f0de3340c1b5e/'
ESPEAK_ASSETS = {
    'espeak-ng.js': '3502d997af2640e54518a06845776c8507bfeebd8ff75f80176370e35de9896b',
    'espeak-ng.data': 'f7f8eff5685c709db9dae81e88a0e0556867d60514f7308ae99e0579369397b5',
}
OUTPUT = Path(__file__).resolve().parents[1] / 'public' / 'voice-models'


def download(url, name, sha, directory):
    output = directory / name
    with urlopen(url, timeout=45) as response, output.open('wb') as file:
        copyfileobj(response, file)
    with output.open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != sha:
            raise ValueError(f'Checksum mismatch for {name}')
    return output


def pack_weights(source, output):
    # Store convolution kernels as per-channel int8. Dequantize them to FP32
    # inside ONNX so the converter can use the same CPU/WASM operators.
    model = onnx.load(source)
    graph = model.graph
    weights = {node.input[1] for node in graph.node if node.op_type in ('Conv', 'ConvTranspose')}
    original_weights = list(graph.initializer)
    original_nodes = list(graph.node)
    del graph.initializer[:]
    del graph.node[:]
    for tensor in original_weights:
        if tensor.name not in weights or tensor.data_type != onnx.TensorProto.FLOAT or len(tensor.raw_data) < 4096:
            graph.initializer.append(tensor)
            continue
        values = numpy_helper.to_array(tensor)
        scale = np.maximum(np.max(np.abs(values), axis=tuple(range(1, values.ndim))) / 127, 1e-12)
        divisors = scale.reshape((-1,) + (1,) * (values.ndim - 1))
        quantized = np.clip(np.rint(values / divisors), -127, 127).astype(np.int8)
        name = tensor.name
        graph.initializer.extend([
            numpy_helper.from_array(quantized, name + '.q8'),
            numpy_helper.from_array(scale, name + '.scale'),
            numpy_helper.from_array(np.zeros(scale.shape, dtype=np.int8), name + '.zero'),
        ])
        graph.node.append(helper.make_node('DequantizeLinear', [name + '.q8', name + '.scale', name + '.zero'], [name], axis=0))
    graph.node.extend(original_nodes)
    for index, node in enumerate(graph.node):
        if node.op_type == 'RandomNormalLike' and all(attribute.name != 'seed' for attribute in node.attribute):
            node.attribute.append(helper.make_attribute('seed', float(2026 + index)))
    onnx.checker.check_model(model)
    onnx.save(model, output)


if __name__ == '__main__':
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as directory:
        work = Path(directory)
        speaker = download(RELEASE + 'openvoice_speaker.onnx', 'openvoice_speaker.onnx', SPEAKER_SHA, work)
        converter = download(RELEASE + 'openvoice_converter.onnx', 'openvoice_converter.onnx', CONVERTER_SHA, work)
        packed = work / 'openvoice_converter_q8.onnx'
        pack_weights(converter, packed)
        verifier = download(SPEAKER_VERIFIER_RELEASE + SPEAKER_VERIFIER_ASSET, 'campplus.onnx', SPEAKER_VERIFIER_SHA, work)
        packed_verifier = work / 'campplus_q8.onnx'
        pack_weights(verifier, packed_verifier)
        korean_archive = download(KOREAN_RELEASE, 'korean-voice.tar.bz2', KOREAN_SHA, work)
        korean_original = work / 'korean-voice.onnx'
        korean_tokens = work / 'korean_vits_tokens.txt'
        with open_tar(korean_archive, 'r:bz2') as archive:
            for name, output in [('ko_KO-kss_low.onnx', korean_original), ('tokens.txt', korean_tokens)]:
                member = archive.getmember(f'{KOREAN_PACKAGE}/{name}')
                with archive.extractfile(member) as source, output.open('wb') as target:
                    copyfileobj(source, target)
        korean = work / 'korean_vits_q8.onnx'
        pack_weights(korean_original, korean)
        phonemizer = [download(ESPEAK_RELEASE + name, name, sha, work) for name, sha in ESPEAK_ASSETS.items()]
        for asset in [speaker, packed, packed_verifier, korean, korean_tokens, *phonemizer]:
            asset.replace(OUTPUT / asset.name)
        supertonic_archive = download(SUPERTONIC_RELEASE, 'supertonic.tar.bz2', SUPERTONIC_SHA, work)
        supertonic = work / 'supertonic'
        supertonic.mkdir()
        wanted = {f'{SUPERTONIC_PACKAGE}/{name}': name for name in SUPERTONIC_FILES}
        with open_tar(supertonic_archive, 'r|bz2') as archive:
            for member in archive:
                name = wanted.get(member.name)
                if not name or not member.isfile():
                    continue
                with archive.extractfile(member) as source, (supertonic / name).open('wb') as target:
                    copyfileobj(source, target)
        destination = OUTPUT / supertonic.name
        destination.mkdir(exist_ok=True)
        for name in SUPERTONIC_FILES:
            (supertonic / name).replace(destination / name)
        print('OpenVoice V2, CAM++, Supertonic 3 and Korean fallback models ready.')
