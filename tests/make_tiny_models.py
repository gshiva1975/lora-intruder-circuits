"""Build tiny random GPT-2 and GPT-NeoX (Pythia-style) checkpoints + a byte-level BPE tokenizer,
so the whole pipeline can be smoke-tested offline in a minute. Not needed for real experiments.

  python -m tests.make_tiny_models /tmp/tiny
"""
import random
import sys

from tokenizers import ByteLevelBPETokenizer
from transformers import Qwen2Config, Qwen2ForCausalLM, GPT2Config, GPT2LMHeadModel, GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast

from lcs.tasks import (CTX_CITIES, CTX_COLORS, CTX_COMPANIES, CTX_PLACES, CTX_TEMPLATES, FACTS, GT_NOUNS,
                       GT_TEMPLATE, IOI_TEMPLATES, NAMES, OBJECTS, PLACES)


def corpus(n=20000):
    rng = random.Random(0)
    for _ in range(n):
        n1, n2 = rng.sample(NAMES, 2)
        yield rng.choice(IOI_TEMPLATES).format(N1=n1, N2=n2, S=n2, PLACE=rng.choice(PLACES), OBJ=rng.choice(OBJECTS)) + " " + n1
        xx = rng.randint(11, 17)
        yield GT_TEMPLATE.format(NOUN=rng.choice(GT_NOUNS), XX=xx, YY=f"{rng.randint(0, 99):02d}") + f"{rng.randint(0, 99):02d}"
    for _ in range(30):  # facts and context-copy prompts
        for tmpl, items in FACTS.values():
            for subj, ans in items:
                yield tmpl.format(S=subj) + " " + ans
        for tmpl, _, _ in CTX_TEMPLATES:
            yield tmpl.format(X=rng.choice(CTX_PLACES + CTX_COMPANIES), A=rng.choice(CTX_CITIES + CTX_COLORS + NAMES))
    for y in range(100):  # make every two-digit number a token (as in GPT-2)
        for _ in range(200):
            yield f"{y:02d}"


def main(out):
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(corpus(), vocab_size=3000, special_tokens=["<|endoftext|>"])
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, bos_token="<|endoftext|>",
                                  eos_token="<|endoftext|>", unk_token="<|endoftext|>")
    V = len(tok)
    gpt2 = GPT2LMHeadModel(GPT2Config(vocab_size=V, n_positions=64, n_ctx=64, n_embd=64, n_layer=3, n_head=4,
                                      bos_token_id=0, eos_token_id=0))
    neox = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=V, max_position_embeddings=64, hidden_size=64,
                                            num_hidden_layers=3, num_attention_heads=4, intermediate_size=256,
                                            rotary_pct=0.25, use_parallel_residual=True, bos_token_id=0, eos_token_id=0))
    qwen = Qwen2ForCausalLM(Qwen2Config(vocab_size=V, max_position_embeddings=64, hidden_size=64,
                                        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                                        intermediate_size=128, tie_word_embeddings=True,
                                        bos_token_id=0, eos_token_id=0))
    for name, m in [("gpt2", gpt2), ("neox", neox), ("qwen", qwen)]:
        m.save_pretrained(f"{out}/{name}")
        tok.save_pretrained(f"{out}/{name}")
    print("saved tiny models to", out, "vocab", V)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny")
