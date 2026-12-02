"""Validate every original My4DGS digest without exporting expanded frames."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pipeline.model.frame_stream_decode import decode_frame
from pipeline.model.frame_stream_format import DecodedState, FRAME_FIELDS, reference_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stream', type=Path, required=True)
    parser.add_argument('--through', type=int, required=True)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.through < 0 or args.threads < 1:
        parser.error('--through must be nonnegative and --threads must be positive')
    torch.set_num_threads(args.threads)
    with np.load(args.stream / 'reference_frame0.npz', allow_pickle=False) as packet:
        raw = {key: torch.from_numpy(packet[key].copy()) for key in FRAME_FIELDS}
        state = DecodedState.from_reference(packet)
    with torch.no_grad():
        for frame in range(state.frame_index + 1, args.through + 1):
            manifest = json.loads((args.stream / f'frame_{frame:03d}.json').read_text(encoding='utf-8'))
            state, raw = decode_frame(args.stream, frame, state, raw, manifest=manifest)
            if (manifest['frame'] != frame or manifest['decoded_state_sha256'] != state.digest().hex()
                    or manifest['raw_state_sha256'] != reference_digest(raw)):
                raise ValueError(f'Frame {frame}: original manifest digest mismatch')
            if frame == 1 or frame % 10 == 0 or frame == args.through:
                print(f'Verified frame {frame}', flush=True)
    print(f'All frames through {args.through} passed both original SHA-256 checks.', flush=True)


if __name__ == '__main__':
    main()
