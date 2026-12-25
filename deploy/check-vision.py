"""CPU integration check using real processors and random, tiny LLaVA weights."""
import torch
import transformers as hf
import vision_runner as v

processor = hf.AutoProcessor.from_pretrained(v.LLAVA, revision=v.MODELS[v.LLAVA])
processor.patch_size = 14
processor.vision_feature_select_strategy = 'default'
processor.num_additional_image_tokens = 1
config = hf.LlavaConfig(
    vision_config=dict(model_type='clip_vision_model', image_size=336, patch_size=14,
                       num_hidden_layers=2, hidden_size=16, intermediate_size=32, num_attention_heads=2),
    text_config=dict(model_type='llama', vocab_size=32064, num_hidden_layers=1,
                     hidden_size=16, intermediate_size=32, num_attention_heads=2),
    image_token_index=processor.tokenizer.convert_tokens_to_ids('<image>'))
model = hf.LlavaForConditionalGeneration(config).eval()
with torch.inference_mode():
    for task in ('Captioning', 'VQA'):
        rows = v.generate(model, processor, v.records(v.TASKS[task][1], 1), 'cpu', task)
        assert len(rows) == 1 and len(rows[0]['refs']) == (5 if task == 'Captioning' else 1)
        assert len(v.metrics(task, rows)) == 1
        print(task, 'passed with random weights')
