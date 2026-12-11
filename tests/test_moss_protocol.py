"""Protocol edge cases that do not require the image engine or a GPU."""
import json
from unittest.mock import Mock

import pytest

from imagegen.moss import MossClient, MossPaintError


def test_turbo_default_and_distill_fallback(tmp_path, monkeypatch):
    turbo = tmp_path / 'turbo.safetensors'
    turbo.write_bytes(b'x')
    monkeypatch.setenv('MOSS_PAINT_TURBO_LORA', str(turbo))
    client = MossClient()
    assert client.turbo_ready
    params = client._generation_params('a fox', 512, 512, tmp_path / 'o.png')
    assert params['loras'] == [{'path': str(turbo), 'strength': 1.0}]
    assert (params['steps'], params['cfg'], params['sampler'],
            params['scheduler']) == (4, 1.0, 'euler', 'simple')
    assert 'distill' not in params

    monkeypatch.setenv('MOSS_PAINT_TURBO', '0')
    fallback = MossClient()
    assert not fallback.turbo_ready
    params = fallback._generation_params('a fox', 512, 512, tmp_path / 'o.png')
    assert params['distill'] == str(fallback.distill_dir)
    assert 'loras' not in params


def test_edit_params_use_edit_lora(tmp_path, monkeypatch):
    edit = tmp_path / 'edit.safetensors'
    edit.write_bytes(b'x')
    ref = tmp_path / 'ref.png'
    ref.write_bytes(b'\x89PNG\r\n\x1a\n')
    monkeypatch.setenv('MOSS_PAINT_EDIT_LORA', str(edit))
    client = MossClient()
    assert client.edit_ready
    params = client._edit_params('Change only the background.', 704, 400,
                                 tmp_path / 'o.png', ref)
    assert params['loras'] == [{'path': str(edit), 'strength': 1.0}]
    assert (params['steps'], params['cfg'], params['sampler'],
            params['scheduler']) == (30, 4.0, 'euler', 'normal')
    assert 'skip_layers' not in params
    assert params['uncond_skip_layers'] == [22]
    assert params['references'] == {'images': [str(ref)], 'max_edge': 512}
    assert 'reference_images' not in params
    assert 'init_image' not in params
    # ~1 MP, 16-pixel grid: a 704-wide placement becomes 1024 on the long side.
    assert max(params['width'], params['height']) == 1024
    assert params['width'] % 16 == 0 and params['height'] % 16 == 0


def test_edit_size_is_about_one_megapixel():
    from imagegen.moss import edit_size
    assert edit_size(512, 512) == (1024, 1024)
    width, height = edit_size(704, 400)
    assert max(width, height) == 1024
    assert width % 16 == 0 and height % 16 == 0
    assert edit_size('bad', None) == (1024, 1024)


def test_edit_mode_validates_reference_and_lora(tmp_path, monkeypatch):
    monkeypatch.setenv('MOSS_PAINT_EDIT_LORA',
                       str(tmp_path / 'missing.safetensors'))
    client = MossClient()
    assert not client.edit_ready
    with pytest.raises(MossPaintError, match='Edit LoRA'):
        client.generate('x', 1024, 1024, mode='edit', reference='ref.png')

    edit = tmp_path / 'edit.safetensors'
    edit.write_bytes(b'x')
    monkeypatch.setenv('MOSS_PAINT_EDIT_LORA', str(edit))
    client = MossClient()
    with pytest.raises(MossPaintError, match='reference'):
        client.generate('x', 1024, 1024, mode='edit')
    with pytest.raises(MossPaintError, match='only for edit'):
        client.generate('x', 512, 512, reference='ref.png')
    with pytest.raises(MossPaintError, match='img2img'):
        client.generate('x', 512, 512, mode='edit', reference='ref.png',
                        strength=0.5)


def test_img2img_params_require_turbo(tmp_path, monkeypatch):
    ref = tmp_path / 'ref.png'
    ref.write_bytes(b'\x89PNG\r\n\x1a\n')
    mask = tmp_path / 'mask.png'
    mask.write_bytes(b'\x89PNG\r\n\x1a\n')
    turbo = tmp_path / 'turbo.safetensors'
    turbo.write_bytes(b'x')
    monkeypatch.setenv('MOSS_PAINT_TURBO_LORA', str(turbo))
    client = MossClient()
    params = client._image_params(ref, 0.35, mask, 'fit')
    assert params['init_image'] == str(ref)
    assert params['denoise_strength'] == 0.35
    assert params['mask'] == str(mask)
    assert params['resize'] == 'fit'
    # img2img needs more steps than the 4-step txt2img default
    assert params['steps'] == max(client.turbo_steps, client.i2i_steps)
    assert params['steps'] >= 8

    monkeypatch.setenv('MOSS_PAINT_TURBO', '0')
    fallback = MossClient()
    with pytest.raises(MossPaintError, match='turbo'):
        fallback._image_params(ref, 0.5, None, None)


def test_expired_budget_does_not_send_generation_request():
    client = MossClient()
    client._process = Mock()
    client._send = Mock()
    with pytest.raises(MossPaintError, match='budget'):
        client._call('generate', {}, 0, wait_done=True)
    client._send.assert_not_called()


@pytest.mark.parametrize('message', [
    {'id': 1, 'error': 'GPU unavailable'},
    {'id': 1, 'event': 'done', 'status': 'error', 'error': 'GPU unavailable'},
    {'id': 1, 'event': 'done', 'status': 'error', 'error': None},
])
def test_non_object_sidecar_errors_are_reported_as_paint_errors(message):
    client = MossClient()
    client._process = Mock()
    client._send = Mock(return_value=1)
    client._read_line = Mock(return_value=json.dumps(message))
    with pytest.raises(MossPaintError):
        client._call('generate', {}, 1, wait_done=True)
