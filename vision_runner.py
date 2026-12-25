"""Phase 18. Frozen checkpoint evaluation. No optimizer, training or remote code."""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import re

JOB = None
CLIP = 'openai/clip-vit-base-patch32'
LLAVA = 'llava-hf/llava-1.5-7b-hf'
MODELS = {CLIP: '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268',
          LLAVA: 'b234b804b114d9e37bb655e11cbbb5f5e971b7a9'}
FLICKR = ('jxie/flickr8k', '56f58c967835f7c508d684f36bd7897cca9d7634',
          'data/test-00000-of-00001-42a2661d12c73e48.parquet')
VQA = ('merve/vqav2-small', '4b070c6254225a7355070c94e14c3275606f521d',
       'data/validation-00000-of-00007.parquet')
TASKS = {'Retrieval': (CLIP, FLICKR), 'Captioning': (LLAVA, FLICKR), 'VQA': (LLAVA, VQA)}


def validate(c):
    if (not isinstance(c, dict) or set(c) != {'task', 'count'} or
            not isinstance(c['task'], str) or c['task'] not in TASKS or
            type(c['count']) is not int or c['count'] not in (8, 32, 128)):
        raise ValueError('Choose Retrieval, Captioning or VQA with 8, 32 or 128 examples.')
    return c


def tokens(s):
    return re.findall('[a-z0-9]+', s.lower())


def score(task, answer, refs):
    a = tokens(answer)
    if not a:
        return 0
    if task == 'VQA':
        return int(a == tokens(refs[0]))
    return max(2 * sum((Counter(a) & Counter(tokens(r))).values()) /
               (len(a) + len(tokens(r))) for r in refs)


def rankings(matrix):
    n = len(matrix)
    if not n or any(len(row) != 5*n for row in matrix):
        raise ValueError('Expected five captions per image')
    def rank(row, target, group):
        order = sorted(range(len(row)), key=row.__getitem__, reverse=True)
        return next(i for i, j in enumerate(order, 1) if j // group == target)
    return [{'id': i, 'imageRank': rank(row, i, 5),
             'textRanks': [rank([x[j] for x in matrix], i, 1) for j in range(i*5, i*5+5)]}
            for i, row in enumerate(matrix)]


def metrics(task, rows):
    if task != 'Retrieval':
        key = 'exact' if task == 'VQA' else 'tokenF1'
        return {key: sum(score(task, r['answer'], r['refs']) for r in rows)/len(rows)}
    result = {}
    for prefix, ranks in [('i2t', [r['imageRank'] for r in rows]),
                          ('t2i', [v for r in rows for v in r['textRanks']])]:
        for k in (1, 5):
            result[f'{prefix}@{k}'] = sum(v <= k for v in ranks)/len(ranks)
    return result


def records(dataset, count):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from PIL import Image
    name, rev, shard = dataset
    path = hf_hub_download(name, shard, revision=rev, repo_type='dataset')
    batch = next(pq.ParquetFile(path).iter_batches(batch_size=count))
    if batch.num_rows != count:
        raise ValueError('Incomplete dataset')
    for r in batch.to_pylist():
        with Image.open(BytesIO(r['image']['bytes'])) as im:
            image = im.convert('RGB')
        if dataset == VQA:
            yield image, r['question'], [r['multiple_choice_answer']]
        else:
            yield image, '', [r[f'caption_{i}'] for i in range(5)]


def retrieve(model, processor, samples, device):
    import torch
    images, texts = [], []
    for image, _, refs in samples:
        batch = processor(images=image, text=refs, return_tensors='pt', padding=True,
                          truncation=True, max_length=77).to(device)
        out = model(**batch)
        images.append(out.image_embeds)
        texts.append(out.text_embeds)
    return rankings((torch.cat(images) @ torch.cat(texts).T).tolist())


def generate(model, processor, samples, device, task):
    rows = []
    for i, (image, question, refs) in enumerate(samples):
        instruction = (question + '\nAnswer with a single word or short phrase.'
                       if task == 'VQA' else 'Describe this image in one short sentence.')
        prompt = 'USER: <image>\n' + instruction + ' ASSISTANT:'
        batch = processor(images=image, text=prompt, return_tensors='pt').to(device)
        batch['pixel_values'] = batch['pixel_values'].to(model.dtype)
        start = batch['input_ids'].shape[1]
        ids = model.generate(**batch, do_sample=False, max_new_tokens=16 if task == 'VQA' else 48)
        answer = processor.decode(ids[0, start:], skip_special_tokens=True).strip()
        rows.append(dict(id=i, prompt=prompt, answer=answer, refs=refs))
    return rows


def evaluate(config, cpu=False):
    c = validate(config)
    import torch
    import transformers as hf
    if cpu and c['task'] != 'Retrieval':
        raise ValueError('CPU option supports CLIP only')
    device = 'cpu' if cpu else 'cuda'
    if not cpu and not torch.cuda.is_available():
        raise RuntimeError('Run on an external CUDA machine. No weights downloaded.')
    task = c['task']
    name, data = TASKS[task]
    opts = dict(revision=MODELS[name], trust_remote_code=False)
    processor = hf.AutoProcessor.from_pretrained(name, **opts)
    with torch.inference_mode():
        if name == CLIP:
            model = hf.CLIPModel.from_pretrained(name, weights_only=True, **opts).to(device).eval()
            rows = retrieve(model, processor, records(data, c['count']), device)
        else:
            model = hf.LlavaForConditionalGeneration.from_pretrained(
                name, dtype=torch.float16, use_safetensors=True, **opts).to(device).eval()
            processor.patch_size = model.config.vision_config.patch_size
            processor.vision_feature_select_strategy = model.config.vision_feature_select_strategy
            processor.num_additional_image_tokens = 1
            rows = generate(model, processor, records(data, c['count']), device, task)
    return dict(schema=18, config=c, model=name, revision=MODELS[name], dataset=data,
                runtime=dict(torch=torch.__version__, transformers=hf.__version__,
                             device='CPU' if cpu else torch.cuda.get_device_name()), rows=rows, metrics=metrics(task, rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job', nargs='?')
    parser.add_argument('--output', default='vision-result.json')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    report = evaluate(json.loads(Path(args.job).read_text(encoding='utf8')) if args.job else JOB, args.cpu)
    with open(args.output, 'x', encoding='utf8') as f:
        json.dump(report, f, indent=2)
    print(report['metrics'])
