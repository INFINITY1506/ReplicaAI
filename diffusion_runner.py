"""ReplicaAI Phase 19. Frozen text-to-image evaluation on CUDA."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import urllib.request

JOB = None
SD = 'stable-diffusion-v1-5/stable-diffusion-v1-5'
SD_REV = '451f4fe16113bff5a5d2269ed5ad43b0592e9a14'
CLIP = 'openai/clip-vit-base-patch32'
CLIP_REV = '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
DATA = 'jxie/flickr8k'
REV = '56f58c967835f7c508d684f36bd7897cca9d7634'
SHARD = 'data/test-00000-of-00001-42a2661d12c73e48.parquet'
IDS = [0, 1, 5, 7, 8, 12, 16, 18, 34, 37, 48, 55, 58, 67, 69, 71,
       86, 88, 91, 92, 100, 105, 116, 119, 121, 127, 135, 143, 144, 150, 166, 169]
WEIGHTS = 'https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt'
DIGEST = 'f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4'


def validate(job):
    if not isinstance(job, dict) or set(job) != {'steps', 'seed', 'guidance', 'count', 'prompt'}:
        raise ValueError('Invalid job fields')
    for key, low, high in [('steps', 5, 60), ('seed', 0, 2147483647), ('count', 1, 32)]:
        if type(job[key]) is not int or not low <= job[key] <= high:
            raise ValueError('Invalid ' + key)
    if type(job['guidance']) not in (int, float) or not 1 <= job['guidance'] <= 15:
        raise ValueError('Invalid guidance')
    s = job['prompt']
    if not isinstance(s, str) or len(s) > 240 or s != s.strip() or not s.isprintable():
        # Empty string selects the reference cohort.
        if s != '':
            raise ValueError('Use a single prompt up to 240 characters')
    if job['count'] not in ((1,) if s else (8, 32)):
        raise ValueError('Select one prompt or a paired 8/32 image benchmark')
    return job


def fid(real, fake):
    """Sample covariance FID using singular values of the cross Gram matrix."""
    import numpy as np
    a, b = (np.asarray(x, dtype=np.float64) for x in (real, fake))
    if a.ndim != 2 or b.shape != a.shape or len(a) < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('Expected paired finite feature matrices')
    shift = np.sum((a.mean(0) - b.mean(0))**2)
    a, b = [(x - x.mean(0)) / math.sqrt(len(x)-1) for x in (a, b)]
    cross = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    return max(0., float(shift + (a*a).sum() + (b*b).sum() - 2*cross))


def samples(c):
    if c['prompt']:
        return [(None, c['prompt'], None)]
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from PIL import Image
    file = hf_hub_download(DATA, SHARD, revision=REV, repo_type='dataset')
    indices = IDS[:c['count']]
    batch = next(pq.ParquetFile(file).iter_batches(batch_size=max(indices)+1, columns=['caption_0', 'image']))
    return [(i, batch.column(0)[i].as_py(), Image.open(io.BytesIO(batch.column(1)[i].as_py()['bytes'])).convert('RGB'))
            for i in indices]


def inception(torch):
    root = Path(os.getenv('HF_HOME', Path.home()/'.cache'/'huggingface'))
    root.mkdir(parents=True, exist_ok=True)
    path = root / WEIGHTS.split('/')[-1]
    if not path.exists():
        with urllib.request.urlopen(WEIGHTS, timeout=120) as stream:
            raw = stream.read(150_000_000)
        if hashlib.sha256(raw).hexdigest() != DIGEST:
            raise ValueError('Unexpected Inception download')
        path.write_bytes(raw)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('Inception checksum mismatch')
    return torch.jit.load(io.BytesIO(raw), map_location='cuda').eval()


def run(c, folder):
    validate(c)
    os.environ['USE_TF'] = '0'
    import numpy as np
    import torch
    import diffusers
    import transformers
    from huggingface_hub import snapshot_download
    from PIL import Image
    if not torch.cuda.is_available():
        raise RuntimeError('This evaluator requires CUDA')
    if folder.exists() and any(folder.iterdir()):
        raise ValueError('Choose a new or empty output folder')
    folder.mkdir(parents=True, exist_ok=True)
    pairs = samples(c)
    base = snapshot_download(SD, revision=SD_REV, allow_patterns=['*.json', 'tokenizer/*txt', '*/*.fp16.safetensors'])
    pipe = diffusers.StableDiffusionPipeline.from_pretrained(
        base, variant='fp16', torch_dtype=torch.float16, use_safetensors=True, local_files_only=True).to('cuda')
    if pipe.safety_checker is None:
        raise RuntimeError('Missing checkpoint safety checker')
    pipe.scheduler = diffusers.DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    rows, images = [], []
    with torch.inference_mode():
        for j, (idx, prompt, _) in enumerate(pairs):
            if len(pipe.tokenizer(prompt).input_ids) > 77:
                raise ValueError('Shorten the prompt to 77 tokens including special tokens')
            seed = c['seed'] + j
            result = pipe(prompt, generator=torch.Generator(device='cpu').manual_seed(seed),
                          num_inference_steps=c['steps'], guidance_scale=c['guidance'],
                          height=512, width=512, eta=0.)
            if result.nsfw_content_detected is None or result.nsfw_content_detected[0]:
                raise ValueError('Image flagged or unchecked. No aggregate score.')
            image = result.images[0]
            name = f'image-{j:03d}.png'
            image.save(folder/name)
            images.append(image)
            rows.append(dict(id=idx, prompt=prompt, seed=seed, file=name,
                             sha256=hashlib.sha256((folder/name).read_bytes()).hexdigest()))
            print(name, flush=True)
        del pipe
        torch.cuda.empty_cache()
        clip = transformers.CLIPModel.from_pretrained(CLIP, revision=CLIP_REV, weights_only=True).to('cuda').eval()
        processor = transformers.AutoProcessor.from_pretrained(CLIP, revision=CLIP_REV)
        for image, row in zip(images, rows):
            batch = processor(text=[row['prompt']], images=image, return_tensors='pt').to('cuda')
            out = clip(**batch)
            row['cosine'] = max(-1., min(1., float((out.image_embeds * out.text_embeds).sum())))
        del clip
        distance = None
        if not c['prompt']:
            model = inception(torch)
            def features(img):
                x = torch.from_numpy(np.array(img)).permute(2, 0, 1)[None].to('cuda')
                return model(x, return_features=True).reshape(2048).cpu().numpy()
            real = np.stack([features(p[2]) for p in pairs])
            fake = np.stack([features(im) for im in images])
            distance = fid(real, fake)
            np.savez(folder/'features.npz', real=real, fake=fake)
    score = max(0., 100*sum(r['cosine'] for r in rows)/len(rows))
    report = dict(schema=19, config=c, model=SD, revision=SD_REV, scheduler='DDIM', resolution=512,
                  clip=CLIP, clipRevision=CLIP_REV, inceptionSHA256=DIGEST if distance is not None else None,
                  dataset=[DATA, REV, SHARD, 'caption_0'] if distance is not None else None,
                  runtime=dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                               transformers=transformers.__version__, diffusers=diffusers.__version__),
                  rows=rows, metrics=dict(fid=distance, clipScore=score))
    (folder/'diffusion-result.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    print(folder, report['metrics'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job', nargs='?')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    config = validate(json.loads(Path(args.job).read_text(encoding='utf8')) if args.job else JOB)
    run(config, args.output or Path(tempfile.mkdtemp(prefix='replica19-', dir='.')))
