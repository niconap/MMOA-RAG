import torch
from transformers import LogitsProcessorList
from reference_functions import AllowedTokensLogitsProcessor


def build_selector_processor(tokenizer):

    allowed_tokens = list("0123456789") + [",", "Document"]
    allowed_ids = tokenizer.convert_tokens_to_ids(allowed_tokens)
    allowed_ids.append(tokenizer.eos_token_id)

    return LogitsProcessorList([
        AllowedTokensLogitsProcessor(allowed_ids)
    ])


@torch.inference_mode()
def generate_batch(
    model,
    tokenizer,
    messages_list,
    max_new_tokens=100,
    constrained=False,
    return_details=False,
):

    if not messages_list:
        return []

    if tokenizer.chat_template is None:
        raise RuntimeError("Missing chat template")

    device = model.get_input_embeddings().weight.device

    input_ids_list = [
        tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True,
        ).squeeze(0).to(device)
        for messages in messages_list
    ]

    max_length = max(x.size(0) for x in input_ids_list)

    input_ids = torch.stack([
        torch.cat([
            x.new_full(
                (max_length - x.size(0),),
                tokenizer.eos_token_id
            ),
            x
        ])
        for x in input_ids_list
    ])

    attention_mask = torch.stack([
        torch.cat([
            torch.zeros(
                max_length - x.size(0),
                dtype=torch.long
            ),
            torch.ones(x.size(0), dtype=torch.long)
        ])
        for x in input_ids_list
    ]).to(device)

    kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": tokenizer.eos_token_id,
    }

    if constrained:
        kwargs["max_new_tokens"] = 29
        kwargs["eos_token_id"] = tokenizer.eos_token_id
        kwargs["logits_processor"] = build_selector_processor(
            tokenizer
        )

    outputs = model.generate(**kwargs)

    results = []

    eos_ids = kwargs.get(
        "eos_token_id",
        model.generation_config.eos_token_id
    )

    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    eos_ids = set(eos_ids or [])

    for i in range(outputs.shape[0]):
        generated = outputs[i, max_length:]
        token_ids = generated.tolist()

        stopped = False
        count = len(token_ids)

        for j, token_id in enumerate(token_ids):
            if token_id in eos_ids:
                count = j + 1
                stopped = True
                break

        text = tokenizer.decode(
            generated[:count],
            skip_special_tokens=True
        )

        if return_details:
            results.append({
                "text": text,
                "generated_tokens": count,
                "token_limit_hit": (
                    count >= kwargs["max_new_tokens"]
                    and not stopped
                ),
            })
        else:
            results.append(text)

    return results
