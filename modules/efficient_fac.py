"""Same mean label log-probability as local_models_fac1; bounded postprocessing.

Only label positions need FP32 log_softmax. Never materialize FP32 probabilities
for the full image/prompt sequence, and release each forward result before the
next candidate. No model, prompt, tokenization or scoring-formula changes.
"""


def label_score(logits, label_ids, prompt_length):
    import torch
    start = prompt_length - 1
    end = start + label_ids.shape[1]
    if start < 0 or end > logits.shape[1] or label_ids.numel() == 0:
        raise ValueError('Invalid label positions in model logits')
    selected = logits[:, start:end, :].float()
    token_log_probs = torch.log_softmax(selected, dim=-1)
    return token_log_probs.gather(-1, label_ids.unsqueeze(-1)).squeeze(-1).mean()


def score_verdict(wrapper, image_path, prompt, labels=('supported', 'contradicted', 'uncertain')):
    import torch
    from PIL import Image

    with Image.open(image_path) as image_file:
        image = image_file.convert('RGB')
    conversation = [{'role': 'user', 'content': [
        {'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]
    inputs = wrapper.processor.apply_chat_template(
        conversation, padding=True, add_generation_prompt=True,
        tokenize=True, return_dict=True, return_tensors='pt')
    moved = {}
    for key, value in inputs.items():
        if not torch.is_tensor(value):
            moved[key] = value
        elif torch.is_floating_point(value):
            moved[key] = value.to(device=wrapper.model.device, dtype=wrapper.model.dtype)
        else:
            moved[key] = value.to(wrapper.model.device)
    prompt_ids = moved['input_ids']
    prompt_mask = moved.get('attention_mask', torch.ones_like(prompt_ids))
    prompt_length = prompt_ids.shape[1]
    scores = []
    with torch.inference_mode():
        for label in labels:
            label_ids = wrapper.processor.tokenizer(
                ' ' + label, add_special_tokens=False, return_tensors='pt'
            )['input_ids'].to(wrapper.model.device)
            if not label_ids.numel():
                raise ValueError(f'Empty label tokens: {label!r}')
            model_inputs = dict(moved)
            model_inputs['input_ids'] = torch.cat([prompt_ids, label_ids], dim=1)
            model_inputs['attention_mask'] = torch.cat([prompt_mask, torch.ones_like(label_ids)], dim=1)
            outputs = wrapper.model(**model_inputs, use_cache=False)
            score = label_score(outputs.logits, label_ids, prompt_length)
            # Scalar has its own storage; it does not retain the forward logits.
            scores.append(score)
            del outputs, model_inputs, label_ids
        probabilities = torch.softmax(torch.stack(scores), dim=0)
        return {label: float(probabilities[i].item()) for i, label in enumerate(labels)}
