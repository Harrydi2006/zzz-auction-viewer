from hud import grid_runtime_label, paint


def test_runtime_label():
    assert '检测中' in grid_runtime_label(None)
    v=dict(runtime='cuda',device='NVIDIA GeForce RTX 5070',used=False)
    assert grid_runtime_label(v)=='GPU · NVIDIA GeForce RTX 5070 · 待识别'
    v.update(used=True)
    assert grid_runtime_label(v).endswith('已识别')
    v.update(runtime='numpy-cpu',cudaError='private')
    assert grid_runtime_label(v)=='CPU · CUDA 不可用 · 已识别'
    assert grid_runtime_label(dict(runtime='numpy-cpu',used=True))=='CPU · 已识别'
    assert '备用模型' in grid_runtime_label(dict(model='legacy-v28'))


def test_menu():
    for active in (False,True):
        for scale in (.8,1,1.5):
            menu=(dict(alpha=90,role='auto',reach='auto'),active,None,dict(runtime='cuda',device='NVIDIA GeForce RTX 5090 Laptop GPU',used=True))
            image,buttons=paint({},scale,expanded=True,settings=menu)
            assert image.height==round(304*scale)
            assert 'diagnose' in str(buttons) and ('opponent' in str(buttons))==active


def test_runtime_fallback():
    from contour_v2 import Decoder
    decoder=Decoder()
    decoder.used=True
    decoder.disable_cuda(RuntimeError('device lost'))
    assert not decoder.status()['used']
    assert '待识别' in grid_runtime_label(decoder.status())
