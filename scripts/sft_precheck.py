# SPDX-License-Identifier: Apache-2.0
"""CPU check of the SFT config and data before paying for a GPU, run in Halo's training image from /workspace.

Parses the config with Halo's own parser (unknown keys raise), renders every row with the config's chat template
and tools, and reports token lengths, rows over max_length, and how many assistant call turns the completion
marker finds (each must train through `<|call|>`).
"""
import json
import sys

import yaml
from transformers import AutoTokenizer

from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments


def main(cfg_path):
    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    values = yaml.safe_load(open(cfg_path))
    values.update(bf16=False, use_cpu=True)  # this check runs on CPU; the GPU run keeps the config's precision
    args, sft, model, par = parser.parse_dict(values)  # unknown keys raise
    print("config parsed:", model.model_name_or_path, "lora_r", model.lora_r, "max_length", sft.max_length)
    cfg = yaml.safe_load(open(cfg_path))
    tok = AutoTokenizer.from_pretrained(cfg["model_name_or_path"])
    tok.chat_template = open(cfg["chat_template"]).read()
    marker = cfg["assistant_message_template"]
    lens, over, calls, marked = [], 0, 0, 0
    rows = [json.loads(line) for line in open(cfg["dataset"][0])]
    for i, r in enumerate(rows):
        text = tok.apply_chat_template(r["messages"], tools=r["tools"], tokenize=False)
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        lens.append(n)
        over += n > sft.max_length
        calls += sum(1 for m in r["messages"] if m["role"] == "assistant" and m.get("tool_calls"))
        marked += text.count(marker + " to=functions.")
        if i == 0:
            print("--- first row, last 700 chars ---\n" + text[-700:])
    lens.sort()
    print(json.dumps({"rows": len(rows), "tokens_p50": lens[len(lens) // 2], "tokens_p99": lens[int(len(lens) * .99)],
                      "tokens_max": lens[-1], "over_max_length": over, "total_tokens": sum(lens),
                      "assistant_call_turns": calls, "call_turns_marked": marked}, indent=1))
    if marked != calls:
        sys.exit("marker does not open every call turn")


if __name__ == "__main__":
    main(sys.argv[1])
