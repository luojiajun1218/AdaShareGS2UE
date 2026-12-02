"""Decode My4DGS packets sequentially into PLY frames for the UE prototype.

This is an offline development bridge, not the final compressed runtime player.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pipeline.model.frame_stream_decode import decode_frame
from pipeline.model.frame_stream_format import DecodedState, FRAME_FIELDS, reference_digest


def write_ply(path: Path, raw: dict) -> None:
    """Write standard 3DGS PLY without applying sigmoid, exp, or axis changes."""
    arrays = {name: value.detach().cpu().numpy() for name, value in raw.items()}
    count = len(arrays['xyz'])
    rest = arrays['sh_rest']
    expected = {'xyz': (count, 3), 'rotation': (count, 4),
                'logscale': (count, 3), 'opacity': (count, 1),
                'sh_dc': (count, 1, 3)}
    if count < 1 or any(arrays[k].shape != shape for k, shape in expected.items()):
        raise ValueError('Invalid decoded Gaussian attribute shapes')
    if rest.ndim != 3 or rest.shape[0] != count or rest.shape[2] != 3 or rest.shape[1] not in (0, 3, 8, 15):
        raise ValueError(f'Unsupported SH coefficient layout: {rest.shape}')
    if any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('Decoded Gaussian attributes contain NaN or infinity')
    names = ['x', 'y', 'z'] + [f'f_dc_{i}' for i in range(3)]
    names += [f'f_rest_{i}' for i in range(rest.shape[1] * 3)]
    names += ['opacity'] + [f'scale_{i}' for i in range(3)] + [f'rot_{i}' for i in range(4)]
    # Standard PLY uses R0..Rn, G0..Gn, B0..Bn; in memory it is (N, coefficient, RGB).
    rows = np.concatenate((arrays['xyz'], arrays['sh_dc'][:, 0, :],
        rest.transpose(0, 2, 1).reshape(count, -1), arrays['opacity'],
        arrays['logscale'], arrays['rotation']), axis=1).astype('<f4', copy=False)
    header = ('ply\nformat binary_little_endian 1.0\n'
              f'element vertex {count}\n' + ''.join(f'property float {n}\n' for n in names) +
              'end_header\n').encode('ascii')
    temporary = path.with_suffix('.ply.tmp')
    with temporary.open('xb') as output:
        output.write(header)
        rows.tofile(output)
    temporary.replace(path)


def export(stream: Path, reference: Path, output: Path, through: int, fps: float) -> None:
    if not stream.is_dir() or not reference.is_file():
        raise ValueError('Stream folder or reference file does not exist')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output folder must be empty; existing files are never overwritten')
    output.mkdir(parents=True, exist_ok=True)
    with np.load(reference, allow_pickle=False) as packet:
        raw = {key: torch.from_numpy(packet[key].copy()) for key in FRAME_FIELDS}
        state = DecodedState.from_reference(packet)
    first = state.frame_index
    if through < first or fps <= 0:
        raise ValueError('Invalid last frame or frame rate')
    write_ply(output / f'frame_{first:06d}.ply', raw)
    print(f'frame {first}: {len(state.xyz)} Gaussians', flush=True)
    for frame in range(first + 1, through + 1):
        manifest_path = stream / f'frame_{frame:03d}.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else None
        state, raw = decode_frame(stream, frame, state, raw, manifest=manifest)
        if manifest is not None and (manifest['frame'] != frame or
                manifest['decoded_state_sha256'] != state.digest().hex() or
                manifest['raw_state_sha256'] != reference_digest(raw)):
            raise ValueError(f'Frame {frame} manifest digest mismatch')
        write_ply(output / f'frame_{frame:06d}.ply', raw)
        print(f'frame {frame}: {len(state.xyz)} Gaussians', flush=True)
    (output / 'sequence.json').write_text(json.dumps({
        'format': 'my4dgs-ply-sequence-v1', 'first_frame': first,
        'last_frame': through, 'fps': fps,
        'source': 'My4DGS sequential decoder; PLY values are unactivated'}, indent=2), encoding='utf-8')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stream', type=Path, required=True, help='Folder with motion_*.bin and frame_*.json')
    parser.add_argument('--reference', type=Path, required=True, help='reference_frame0.npz')
    parser.add_argument('--output', type=Path, required=True, help='New or empty output directory')
    parser.add_argument('--through', type=int, required=True, help='Last frame index, inclusive')
    parser.add_argument('--fps', type=float, default=30.0)
    args = parser.parse_args()
    try:
        export(args.stream, args.reference, args.output, args.through, args.fps)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f'Export failed: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
