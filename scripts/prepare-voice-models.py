"""Prepare the pinned OpenVoice V2 ONNX models for browser delivery."""

import hashlib
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import onnx
from onnx import helper, numpy_helper

RELEASE = 'https://github.com/santiquiroz/port-openvoice-onnx/releases/download/models-v1.0/'
SPEAKER_SHA = 'f1fc0df76c84f705eb085e7ac73eda6946970db4c60fc475cb339d0ef8f38ffc'
CONVERTER_SHA = '2bb579392dff2e821fd8bd60ab3758b3cfd30a6c3b1d9b0553eebc99a7b06361'
OUTPUT = Path(__file__).resolve().parents[1] / 'public' / 'voice-models'


def download(name, sha, directory):
    output = directory / name
    with urlopen(RELEASE + name, timeout=45) as response, output.open('wb') as file:
        copyfileobj(response, file)
    with output.open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != sha:
            raise ValueError(f'Checksum mismatch for {name}')
    return output


def pack_converter(source, output):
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
    onnx.checker.check_model(model)
    onnx.save(model, output)


if __name__ == '__main__':
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as directory:
        work = Path(directory)
        speaker = download('openvoice_speaker.onnx', SPEAKER_SHA, work)
        converter = download('openvoice_converter.onnx', CONVERTER_SHA, work)
        packed = work / 'openvoice_converter_q8.onnx'
        pack_converter(converter, packed)
        speaker.replace(OUTPUT / speaker.name)
        packed.replace(OUTPUT / packed.name)
        print(f'OpenVoice V2 models ready ({(OUTPUT / packed.name).stat().st_size / 1024 ** 2:.1f} MiB converter).')
