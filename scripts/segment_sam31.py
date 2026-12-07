"""Produce per-frame SAM 3.1 Multiplex actor and basketball masks without a GUI."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile


def read_frames(video, limit, carry):
    import numpy as np
    from PIL import Image

    frames = list(carry)
    next_frames = 0
    for frame in video:
        image = frame.to_image().convert('RGB')
        width, height = image.size
        if width > 960:
            image = image.resize((960, round(height*960/width)), Image.Resampling.BILINEAR)
        frames.append(np.asarray(image))
        next_frames += 1
        if next_frames >= limit:
            break
    return frames, (width, height) if next_frames else None


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('video', type=Path)
    cli.add_argument('--comfy-root', type=Path, required=True)
    cli.add_argument('--checkpoint', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.comfy_root.resolve(strict=True)))

    from collections import Counter
    from io import BytesIO
    import av
    import numpy as np
    from PIL import Image
    import torch
    import comfy.sd
    from comfy.ldm.sam3.tracker import unpack_masks
    from comfy_extras.nodes_sam3 import SAM3_VideoTrack

    if not torch.cuda.is_available():
        raise RuntimeError('Use the configured CUDA environment for SAM 3.1')
    print(f'SAM 3.1 loading {checkpoint.name} on {torch.cuda.get_device_name(0)}', flush=True)
    model, clip, *_ = comfy.sd.load_checkpoint_guess_config(
        str(checkpoint), output_clip=True, output_vae=False, output_clipvision=False)
    model_impl = model.model.diffusion_model
    if not getattr(model_impl.detector.backbone['vision_backbone'], 'multiplex', False):
        raise RuntimeError('Expected a SAM 3.1 Multiplex checkpoint')

    prompts = {
        'person': ('basketball player', 'basketball referee'),
        'sports ball': ('orange basketball',),
    }
    with torch.inference_mode():
        conditioning = {
            name: [row for prompt in words for row in clip.encode_from_tokens_scheduled(clip.tokenize(prompt))]
            for name, words in prompts.items()
        }
    masks_out = args.output/'object_masks.zip'
    counts = Counter()
    segment_manifest = {}
    people = []
    balls = []
    with av.open(str(args.video)) as media, ZipFile(masks_out, 'w', allowZip64=True) as archive, torch.inference_mode():
        decoder = iter(media.decode(video=0))
        carry = []
        while True:
            batch, size = read_frames(decoder, 48, carry)
            if size is None:
                break
            width, height = size
            source_index = len(people)
            source_frames = len(batch) - len(carry)
            batch_tensor = torch.from_numpy(np.stack(batch)).float().mul_(1./255.)
            entries = [[] for _ in range(source_frames)]
            pass_people = [[] for _ in range(source_frames)]
            pass_balls = [[] for _ in range(source_frames)]
            for category, interval, cutoff, limit, limits in (
                ('person', 5, .43, 30, (.013, .9)),
                ('sports ball', 2, .29, 7, (.002, .078)),
            ):
                tracked = SAM3_VideoTrack.execute(
                    batch_tensor, model, conditioning=conditioning[category],
                    detection_threshold=cutoff, max_objects=limit, detect_interval=interval
                ).result[0]
                packed = tracked['packed_masks']
                if packed is None:
                    continue
                for i in range(source_frames):
                    frame = source_index + i
                    sample = unpack_masks(packed[len(carry)+i]).cpu().numpy()
                    for object_idx, mask in enumerate(sample):
                        ys, xs = np.nonzero(mask)
                        if not len(xs):
                            continue
                        mh, mw = mask.shape
                        a,b,c,d = int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1
                        x1,y1,x2,y2 = round(a*width/mw),round(b*height/mh),round(c*width/mw),round(d*height/mh)
                        if not limits[0]*height <= y2-y1 <= limits[1]*height or x2-x1 < 2:
                            continue
                        if category == 'sports ball' and not .52 <= (x2-x1)/(y2-y1) <= 1.85:
                            continue
                        chip = Image.fromarray(mask[b:d,a:c].astype(np.uint8)*255).resize(
                            (x2-x1,y2-y1), Image.Resampling.NEAREST)
                        encoded = BytesIO()
                        chip.save(encoded, 'PNG')
                        path = f'masks/{frame:06d}_{len(entries[i]):03d}.png'
                        archive.writestr(path, encoded.getvalue())
                        counts[category] += 1
                        score = round(float(tracked['scores'][object_idx]), 4)
                        box = [x1,y1,x2,y2]
                        entries[i].append({'label':category, 'box':box, 'score':score,
                                           'track_in_chunk':object_idx, 'mask':path, 'origin':[x1,y1],
                                           'size':[x2-x1,y2-y1]})
                        if category == 'person':
                            foot = [float(np.median(xs[ys>=d-2])*width/mw), y2-1] if y2 < height-1 else None
                            pass_people[i].append({'box':box, 'score':score, 'foot':foot})
                        else:
                            pass_balls[i].append({'box':box, 'score':score})
                del packed, tracked
            people.extend(pass_people)
            balls.extend(pass_balls)
            segment_manifest.update({str(source_index+i): items for i,items in enumerate(entries)})
            carry = batch[-6:]
            print(f'SAM 3.1 frames {len(people)}, masks {dict(counts)}', flush=True)
        with args.video.open('rb') as stream:
            source_hash = hashlib.file_digest(stream,'sha256').hexdigest()
        with checkpoint.open('rb') as stream:
            model_hash = hashlib.file_digest(stream,'sha256').hexdigest()
        report = {'version':'SAM 3.1 Multiplex','model':checkpoint.name, 'model_sha256':model_hash,
                  'source_sha256':source_hash,'device':torch.cuda.get_device_name(0),
                  'frames':len(people),'processed_frames':len(people),'mask_counts':dict(counts),
                  'ball_candidate_frames':sum(bool(frame) for frame in balls),'text_prompts':prompts}
        archive.writestr('manifest.json',json.dumps({'report':report,'frames':segment_manifest},separators=(',',':')))
    if not people or not counts['person']:
        raise RuntimeError('No actor masks returned from SAM 3.1')
    for name, data in (('people.json', {'frames':people,'weights':checkpoint.name,'task':'segment'}),
                       ('ball_boxes.json', balls),('segmentation_report.json',report)):
        (args.output/name).write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
