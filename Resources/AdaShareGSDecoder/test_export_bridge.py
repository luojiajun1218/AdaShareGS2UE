"""Exercise a genuine My4DGS motion packet through the UE PLY bridge."""
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from export_ply_sequence import export
from pipeline.model.frame_stream_decode import decode_motion
from pipeline.model.frame_stream_encode import encode_motion, compress_motion_packet
from pipeline.model.frame_stream_format import DecodedState, reference_digest, write_reference_npz


def main():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        count = 4
        raw = dict(xyz=torch.tensor([[0., 0., 1.], [.1, 0., 1.], [0., .1, 1.], [.1, .1, 1.]]),
            rotation=torch.tensor([[1., 0., 0., 0.]] * count),
            logscale=torch.full((count, 3), -3.), opacity=torch.ones(count, 1),
            sh_dc=torch.arange(count * 3, dtype=torch.float32).reshape(count, 1, 3) / 10,
            sh_rest=torch.arange(count * 9, dtype=torch.float32).reshape(count, 3, 3) / 100)
        state = DecodedState(raw['xyz'], raw['rotation'], torch.ones(count, dtype=torch.long),
                             torch.tensor([-1, 0], dtype=torch.long), 0)
        fields = {name: value.numpy() for name, value in raw.items()}
        fields.update(owner=state.owner.numpy(), parents=state.parents.numpy(), frame_index=np.array(0))
        reference = root / 'reference_frame0.npz'
        write_reference_npz(reference, fields)
        # Keep three points and move one: verifies changing point count and actual motion decoding.
        rows = torch.tensor([0, 2, 3], dtype=torch.long)
        regions = torch.zeros((2, 3), dtype=torch.int16)
        shifts = torch.zeros((3, 3), dtype=torch.int16)
        shifts[0, 0] = 3
        packet = encode_motion(state, 1, 1., rows, state.owner[rows], state.parents,
            regions, regions, shifts, torch.zeros_like(shifts),
            torch.empty(0, dtype=torch.long), torch.empty((0, 3)), torch.empty((0, 4)), .01, .01)
        packet = compress_motion_packet(packet)
        (root / 'motion_001.bin').write_bytes(packet)
        decoded = decode_motion(packet, state)
        current = {name: value[rows].clone() for name, value in raw.items()}
        current['xyz'], current['rotation'] = decoded.xyz, decoded.rotation
        manifest = dict(frame=1, decoded_state_sha256=decoded.digest().hex(),
                        raw_state_sha256=reference_digest(current))
        (root / 'frame_001.json').write_text(json.dumps(manifest), encoding='utf-8')
        output = root / 'frames'
        export(root, reference, output, 1, 30.)
        data = (output / 'frame_000001.ply').read_bytes()
        header, binary = data.split(b'end_header\n', 1)
        assert b'element vertex 3\n' in header
        values = np.frombuffer(binary, dtype='<f4').reshape(3, -1)
        np.testing.assert_allclose(values[:, :3], decoded.xyz.numpy())
        np.testing.assert_allclose(values[:, 6:15], current['sh_rest'].numpy().transpose(0, 2, 1).reshape(3, 9))
        assert json.loads((output / 'sequence.json').read_text())['last_frame'] == 1
        manifest['raw_state_sha256'] = 'bad'
        (root / 'frame_001.json').write_text(json.dumps(manifest), encoding='utf-8')
        try:
            export(root, reference, root / 'bad', 1, 30.)
            raise AssertionError('Corrupt digest was accepted')
        except ValueError as error:
            assert 'digest mismatch' in str(error)
        print('My4DGS decode/export checks passed')


if __name__ == '__main__':
    main()
