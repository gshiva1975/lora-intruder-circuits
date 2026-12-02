"""Tasks with known circuits in GPT-2 small.

Each task produces Batch objects with:
  clean, corrupt : [B, P] token ids (same length per example, right-padded)
  last           : [B] index of the last real token
and task-specific label fields used by `metric` (for circuit discovery) and `loss` (for fine-tuning).

IOI            : Wang et al. 2022, "Interpretability in the Wild". Corruption = all three names replaced (ABC).
greater-than   : Hanna et al. 2023, "How does GPT-2 compute greater-than?". Corruption = start year YY -> 01.
factual_recall : facts stored in the weights ("The capital of France is the city of" -> Paris).
                 Corruption = another subject of the same relation. Filter with known_facts.py.
context_copy   : RAG-style copying of an invented fact from the prompt. Corruption = context states another value.

Names / nouns are split into disjoint train and eval pools, so fine-tuning never sees evaluation examples.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .common import encode, pad_batch, single_token

NAMES = """Mary John Alice Bob Tom James Michael David Sarah Emma Daniel Paul Mark Kevin Jason Brian
Laura Lisa Anna Rachel Jennifer Jessica Andrew Peter George Steven Edward Richard Thomas Charles
Christopher Matthew Anthony Joseph Ryan Eric Jacob Gary Nicholas Jonathan Justin Scott Frank Brandon
Benjamin Samuel Gregory Patrick Jack Dennis Jerry Alexander Tyler Henry Adam Nathan Kyle Carl Arthur
Lawrence Sean Christian Austin Jesse Dylan Bryan Joe Jordan Billy Bruce Albert Willie Gabriel Logan
Alan Juan Wayne Roy Ralph Randy Eugene Vincent Russell Elijah Louis Bobby Philip Johnny Linda Susan
Karen Nancy Betty Helen Sandra Donna Carol Ruth Sharon Michelle Kimberly Amy Angela Melissa Brenda
Emily Kate Martha Julie Victoria Grace Rose Sophia Olivia Lucy Max Leo Sam Ben Ann Joan Amanda""".split()

PLACES = "store garden restaurant school hospital office station house park market library beach".split()
OBJECTS = "drink ring book bone basketball computer necklace snack apple letter bottle kiss".split()

IOI_TEMPLATES = [
    "Then, {N1} and {N2} went to the {PLACE}. {S} gave a {OBJ} to",
    "When {N1} and {N2} got a {OBJ} at the {PLACE}, {S} decided to give it to",
    "After {N1} and {N2} went to the {PLACE}, {S} gave a {OBJ} to",
    "While {N1} and {N2} were working at the {PLACE}, {S} gave a {OBJ} to",
    "Friends {N1} and {N2} found a {OBJ} at the {PLACE}. {S} gave it to",
    "Then, {N1} and {N2} had a long argument. Afterwards {S} said to",
    "When {N1} and {N2} arrived at the {PLACE}, {S} handed a {OBJ} to",
    "The {PLACE} {N1} and {N2} went to had a {OBJ}. {S} gave it to",
]

GT_NOUNS = """war expedition project drought siege reign festival strike campaign trial
dynasty voyage plague famine rebellion occupation crusade construction partnership tournament""".split()
GT_TEMPLATE = "The {NOUN} lasted from the year {XX}{YY} to the year {XX}"


@dataclass
class Batch:
    clean: torch.Tensor
    corrupt: torch.Tensor
    last: torch.Tensor
    labels: dict = field(default_factory=dict)

    def to(self, device):
        return Batch(
            self.clean.to(device),
            self.corrupt.to(device),
            self.last.to(device),
            {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in self.labels.items()},
        )


def _split(items, split, seed=0):
    items = list(items)
    random.Random(seed).shuffle(items)
    cut = int(0.7 * len(items))
    return items[:cut] if split == "train" else items[cut:]


# --------------------------------------------------------------------------- IOI
class IOITask:
    name = "ioi"

    def __init__(self, tokenizer, split="eval"):
        self.tok = tokenizer
        names = [n for n in NAMES if single_token(tokenizer, " " + n) is not None]
        if len(names) < 20:
            raise ValueError("Too few single-token names for this tokenizer.")
        self.names = _split(names, split)

    def _example(self, rng):
        io, s, c, d, e = rng.sample(self.names, 5)
        tmpl = rng.choice(IOI_TEMPLATES)
        place, obj = rng.choice(PLACES), rng.choice(OBJECTS)
        n1, n2 = (io, s) if rng.random() < 0.5 else (s, io)  # ABBA / BABA
        clean = tmpl.format(N1=n1, N2=n2, S=s, PLACE=place, OBJ=obj)
        corrupt = tmpl.format(N1=c, N2=d, S=e, PLACE=place, OBJ=obj)
        return clean, corrupt, io, s

    def make_batches(self, n, batch_size, seed=0):
        rng = random.Random(seed)
        pad = self.tok.eos_token_id
        batches = []
        for start in range(0, n, batch_size):
            cl, co, ios, ss = [], [], [], []
            for _ in range(min(batch_size, n - start)):
                while True:
                    c1, c2, io, s = self._example(rng)
                    a, b = encode(self.tok, c1), encode(self.tok, c2)
                    if len(a) == len(b):
                        break
                cl.append(a); co.append(b)
                ios.append(single_token(self.tok, " " + io)); ss.append(single_token(self.tok, " " + s))
            clean, last = pad_batch(cl, pad)
            corrupt, _ = pad_batch(co, pad)
            batches.append(Batch(clean, corrupt, last, {"io": torch.tensor(ios), "s": torch.tensor(ss)}))
        return batches

    @staticmethod
    def metric(logits_last, b: Batch):
        """Mean logit difference IO - S (higher = better)."""
        idx = torch.arange(len(logits_last), device=logits_last.device)
        return (logits_last[idx, b.labels["io"]] - logits_last[idx, b.labels["s"]]).mean()

    @staticmethod
    def accuracy(logits_last, b: Batch):
        idx = torch.arange(len(logits_last), device=logits_last.device)
        return (logits_last[idx, b.labels["io"]] > logits_last[idx, b.labels["s"]]).float().mean()

    @staticmethod
    def loss(logits_last, b: Batch):
        return F.cross_entropy(logits_last, b.labels["io"])


# ------------------------------------------------------------------ greater-than
class GreaterThanTask:
    name = "greater_than"

    def __init__(self, tokenizer, split="eval"):
        self.tok = tokenizer
        self.year_ids = []
        for y in range(100):
            t = single_token(tokenizer, f"{y:02d}")
            if t is None:
                raise ValueError(
                    f"'{y:02d}' is not a single token for this tokenizer; greater-than needs "
                    "two-digit tokens (true for GPT-2). Use a different off-task probe for this model."
                )
            self.year_ids.append(t)
        self.nouns = _split(GT_NOUNS, split)

    def make_batches(self, n, batch_size, seed=0):
        rng = random.Random(seed)
        pad = self.tok.eos_token_id
        batches = []
        tries = 0
        for start in range(0, n, batch_size):
            cl, co, yy = [], [], []
            while len(cl) < min(batch_size, n - start):
                tries += 1
                if tries > 50 * n:
                    raise ValueError("Tokenizer does not split years as ' XX' + 'YY'; greater-than unsupported.")
                xx, y = rng.randint(11, 17), rng.randint(2, 98)
                noun = rng.choice(self.nouns)
                c1 = GT_TEMPLATE.format(NOUN=noun, XX=xx, YY=f"{y:02d}")
                c2 = GT_TEMPLATE.format(NOUN=noun, XX=xx, YY="01")
                a, b = encode(self.tok, c1), encode(self.tok, c2)
                # the year must tokenize as " XX" + "YY" so the model predicts a two-digit token
                if len(a) != len(b) or self.tok.encode(f" {xx}{y:02d}", add_special_tokens=False) != [
                    single_token(self.tok, f" {xx}"), self.year_ids[y]]:
                    continue
                cl.append(a); co.append(b); yy.append(y)
            clean, last = pad_batch(cl, pad)
            corrupt, _ = pad_batch(co, pad)
            batches.append(Batch(clean, corrupt, last, {"yy": torch.tensor(yy)}))
        return batches

    def _masks(self, b, device):
        years = torch.arange(100, device=device)
        return years[None, :] > b.labels["yy"][:, None]  # [B, 100]

    def metric(self, logits_last, b: Batch):
        """Mean prob(year > YY) - prob(year <= YY)  (Hanna et al. 2023)."""
        p = logits_last.softmax(-1)[:, self.year_ids]
        gt = self._masks(b, logits_last.device)
        return ((p * gt).sum(-1) - (p * ~gt).sum(-1)).mean()

    def accuracy(self, logits_last, b: Batch):
        top = logits_last[:, self.year_ids].argmax(-1)
        return (top > b.labels["yy"]).float().mean()

    def loss(self, logits_last, b: Batch):
        logp = logits_last.log_softmax(-1)[:, self.year_ids]
        gt = self._masks(b, logits_last.device)
        return -torch.logsumexp(logp.masked_fill(~gt, -1e9), -1).mean()


# ------------------------------------------------- shared logic for the two probes below
class _AnswerVsAlternative:
    """Metric = logit(answer) - logit(alternative answer); the corrupted prompt points to the alternative."""

    @staticmethod
    def metric(logits_last, b: Batch):
        idx = torch.arange(len(logits_last), device=logits_last.device)
        return (logits_last[idx, b.labels["ans"]] - logits_last[idx, b.labels["alt"]]).mean()

    @staticmethod
    def accuracy(logits_last, b: Batch):
        idx = torch.arange(len(logits_last), device=logits_last.device)
        return (logits_last[idx, b.labels["ans"]] > logits_last[idx, b.labels["alt"]]).float().mean()

    @staticmethod
    def loss(logits_last, b: Batch):
        return F.cross_entropy(logits_last, b.labels["ans"])

    def _batches(self, examples, n, batch_size, rng):
        """examples: list of (clean_ids, corrupt_ids, ans_id, alt_id). Sampled with replacement if n > len."""
        if not examples:
            raise ValueError(f"No usable {self.name} examples for this tokenizer / model.")
        pick = rng.sample(examples, n) if n <= len(examples) else [rng.choice(examples) for _ in range(n)]
        pad = self.tok.eos_token_id
        out = []
        for s in range(0, n, batch_size):
            chunk = pick[s : s + batch_size]
            clean, last = pad_batch([c[0] for c in chunk], pad)
            corrupt, _ = pad_batch([c[1] for c in chunk], pad)
            out.append(Batch(clean, corrupt, last, {"ans": torch.tensor([c[2] for c in chunk]),
                                                    "alt": torch.tensor([c[3] for c in chunk])}))
        return out


# --------------------------------------------------------------- factual recall
# Knowledge stored in the weights. Corruption = a different subject of the same relation
# (with a different answer), as in causal-tracing studies of factual recall (Meng et al. 2022).
# Use known_facts.py to keep only facts the BASE model answers correctly; forgetting is then
# measured as the fine-tuned model losing facts it used to know.
FACTS = {
    "capital": ("The capital of {S} is the city of", [
        ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Japan", "Tokyo"),
        ("China", "Beijing"), ("Russia", "Moscow"), ("Egypt", "Cairo"), ("Greece", "Athens"), ("Austria", "Vienna"),
        ("Poland", "Warsaw"), ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Finland", "Helsinki"),
        ("Denmark", "Copenhagen"), ("Ireland", "Dublin"), ("Portugal", "Lisbon"), ("Hungary", "Budapest"),
        ("Kenya", "Nairobi"), ("Thailand", "Bangkok"), ("Peru", "Lima"), ("Cuba", "Havana"), ("Iran", "Tehran"),
        ("Iraq", "Baghdad"), ("Canada", "Ottawa"), ("Australia", "Canberra"), ("England", "London"),
        ("Belgium", "Brussels"), ("Turkey", "Ankara"), ("Chile", "Santiago"), ("Vietnam", "Hanoi"),
        ("the Philippines", "Manila"), ("Indonesia", "Jakarta"), ("Syria", "Damascus"), ("Lebanon", "Beirut"),
        ("Afghanistan", "Kabul"), ("Pakistan", "Islamabad"), ("Nigeria", "Abuja"), ("Ghana", "Accra"),
        ("Morocco", "Rabat"), ("Venezuela", "Caracas"), ("Scotland", "Edinburgh"), ("Wales", "Cardiff"),
        ("Switzerland", "Bern"), ("South Korea", "Seoul"), ("Saudi Arabia", "Riyadh"), ("Ukraine", "Kyiv"),
        ("the Netherlands", "Amsterdam"), ("Romania", "Bucharest"), ("Bulgaria", "Sofia"), ("Serbia", "Belgrade"),
        ("Croatia", "Zagreb"), ("Colombia", "Bogota"), ("Ecuador", "Quito"), ("Nepal", "Kathmandu"),
        ("Bangladesh", "Dhaka"), ("Jordan", "Amman"), ("Qatar", "Doha"), ("Uganda", "Kampala"),
        ("Zimbabwe", "Harare"), ("Senegal", "Dakar"), ("Algeria", "Algiers"), ("Tunisia", "Tunis"),
        ("Libya", "Tripoli"), ("Sudan", "Khartoum"), ("Somalia", "Mogadishu"), ("Jamaica", "Kingston"),
        ("Iceland", "Reykjavik"), ("Estonia", "Tallinn"), ("Latvia", "Riga"), ("Lithuania", "Vilnius"),
        ("Slovakia", "Bratislava"), ("Slovenia", "Ljubljana"),
    ]),
    "city_country": ("{S} is a city in the country of", [
        ("Paris", "France"), ("Lyon", "France"), ("Marseille", "France"), ("Berlin", "Germany"),
        ("Munich", "Germany"), ("Hamburg", "Germany"), ("Frankfurt", "Germany"), ("Rome", "Italy"),
        ("Milan", "Italy"), ("Naples", "Italy"), ("Venice", "Italy"), ("Florence", "Italy"), ("Madrid", "Spain"),
        ("Barcelona", "Spain"), ("Seville", "Spain"), ("Valencia", "Spain"), ("Lisbon", "Portugal"),
        ("Porto", "Portugal"), ("London", "England"), ("Manchester", "England"), ("Liverpool", "England"),
        ("Edinburgh", "Scotland"), ("Glasgow", "Scotland"), ("Dublin", "Ireland"), ("Brussels", "Belgium"),
        ("Vienna", "Austria"), ("Zurich", "Switzerland"), ("Geneva", "Switzerland"), ("Warsaw", "Poland"),
        ("Krakow", "Poland"), ("Budapest", "Hungary"), ("Athens", "Greece"), ("Istanbul", "Turkey"),
        ("Ankara", "Turkey"), ("Moscow", "Russia"), ("Tokyo", "Japan"), ("Osaka", "Japan"), ("Kyoto", "Japan"),
        ("Beijing", "China"), ("Shanghai", "China"), ("Bangkok", "Thailand"), ("Hanoi", "Vietnam"),
        ("Jakarta", "Indonesia"), ("Delhi", "India"), ("Mumbai", "India"), ("Bangalore", "India"),
        ("Karachi", "Pakistan"), ("Lahore", "Pakistan"), ("Tehran", "Iran"), ("Baghdad", "Iraq"),
        ("Cairo", "Egypt"), ("Lagos", "Nigeria"), ("Nairobi", "Kenya"), ("Toronto", "Canada"),
        ("Montreal", "Canada"), ("Vancouver", "Canada"), ("Sydney", "Australia"), ("Melbourne", "Australia"),
        ("Perth", "Australia"), ("Lima", "Peru"), ("Bogota", "Colombia"), ("Santiago", "Chile"),
        ("Havana", "Cuba"), ("Caracas", "Venezuela"), ("Stockholm", "Sweden"), ("Oslo", "Norway"),
        ("Copenhagen", "Denmark"), ("Helsinki", "Finland"), ("Guadalajara", "Mexico"),
    ]),
    "continent": ("{S} is a country in the continent of", [
        ("France", "Europe"), ("Germany", "Europe"), ("Italy", "Europe"), ("Spain", "Europe"),
        ("Portugal", "Europe"), ("Poland", "Europe"), ("Sweden", "Europe"), ("Norway", "Europe"),
        ("Finland", "Europe"), ("Denmark", "Europe"), ("Greece", "Europe"), ("Austria", "Europe"),
        ("Hungary", "Europe"), ("Ireland", "Europe"), ("Belgium", "Europe"), ("Switzerland", "Europe"),
        ("Ukraine", "Europe"), ("Romania", "Europe"), ("Japan", "Asia"), ("China", "Asia"), ("India", "Asia"),
        ("Thailand", "Asia"), ("Vietnam", "Asia"), ("Indonesia", "Asia"), ("Pakistan", "Asia"), ("Iran", "Asia"),
        ("Iraq", "Asia"), ("Afghanistan", "Asia"), ("Mongolia", "Asia"), ("Nepal", "Asia"),
        ("Bangladesh", "Asia"), ("Malaysia", "Asia"), ("Egypt", "Africa"), ("Nigeria", "Africa"),
        ("Kenya", "Africa"), ("Ghana", "Africa"), ("Ethiopia", "Africa"), ("Morocco", "Africa"),
        ("Algeria", "Africa"), ("Tunisia", "Africa"), ("Senegal", "Africa"), ("Uganda", "Africa"),
        ("Tanzania", "Africa"), ("Zambia", "Africa"), ("Zimbabwe", "Africa"), ("Somalia", "Africa"),
        ("Sudan", "Africa"), ("Angola", "Africa"),
    ]),
    "landmark": ("{S} is located in the city of", [
        ("The Eiffel Tower", "Paris"), ("The Louvre", "Paris"), ("The Colosseum", "Rome"),
        ("The Vatican", "Rome"), ("Big Ben", "London"), ("Buckingham Palace", "London"),
        ("The Tower of London", "London"), ("The Kremlin", "Moscow"), ("Red Square", "Moscow"),
        ("The Acropolis", "Athens"), ("The Parthenon", "Athens"), ("The Brandenburg Gate", "Berlin"),
        ("The Sagrada Familia", "Barcelona"), ("The Prado Museum", "Madrid"), ("The Forbidden City", "Beijing"),
        ("The Sydney Opera House", "Sydney"), ("The Hagia Sophia", "Istanbul"), ("The Burj Khalifa", "Dubai"),
    ]),
    "language": ("The official language of {S} is", [
        ("France", "French"), ("Germany", "German"), ("Italy", "Italian"), ("Spain", "Spanish"),
        ("Japan", "Japanese"), ("China", "Chinese"), ("Russia", "Russian"), ("Greece", "Greek"),
        ("Portugal", "Portuguese"), ("Brazil", "Portuguese"), ("Mexico", "Spanish"), ("Poland", "Polish"),
        ("Sweden", "Swedish"), ("Norway", "Norwegian"), ("Finland", "Finnish"), ("Turkey", "Turkish"),
        ("the Netherlands", "Dutch"), ("Egypt", "Arabic"), ("Iran", "Persian"), ("South Korea", "Korean"),
        ("Thailand", "Thai"), ("Vietnam", "Vietnamese"), ("Hungary", "Hungarian"), ("Denmark", "Danish"),
        ("Argentina", "Spanish"), ("Austria", "German"), ("Israel", "Hebrew"), ("Ukraine", "Ukrainian"),
    ]),
    "currency": ("The currency of {S} is the", [
        ("Japan", "yen"), ("China", "yuan"), ("India", "rupee"), ("Russia", "ruble"), ("Mexico", "peso"),
        ("Brazil", "real"), ("South Korea", "won"), ("Thailand", "baht"), ("Sweden", "krona"),
        ("Switzerland", "franc"), ("Germany", "euro"), ("France", "euro"), ("Italy", "euro"), ("Spain", "euro"),
        ("Turkey", "lira"), ("Israel", "shekel"), ("Vietnam", "dong"), ("the Philippines", "peso"),
        ("Canada", "dollar"), ("Australia", "dollar"), ("Egypt", "pound"), ("the United Kingdom", "pound"),
        ("Indonesia", "rupiah"), ("Pakistan", "rupee"), ("Poland", "zloty"), ("Ukraine", "hryvnia"),
    ]),
}


def all_facts():
    """[(fact_id, relation, subject, answer)]"""
    return [(f"{rel}:{s}", rel, s, a) for rel, (_, items) in FACTS.items() for s, a in items]


class FactualRecallTask(_AnswerVsAlternative):
    name = "factual_recall"

    def __init__(self, tokenizer, split="eval", known_facts=None):
        """known_facts: path to the JSON written by known_facts.py (recommended), or None for all facts.
        Used only as a probe, so `split` is ignored: every (known) fact is used."""
        self.tok = tokenizer
        keep = None
        if known_facts:
            with open(known_facts) as f:
                keep = set(json.load(f)["known"])
        self.examples = []
        for rel, (tmpl, items) in FACTS.items():
            for s, a in items:
                if keep is not None and f"{rel}:{s}" not in keep:
                    continue
                ans = single_token(tokenizer, " " + a)
                if ans is None:
                    continue
                clean = encode(tokenizer, tmpl.format(S=s))
                # corrupted subject: same relation, different answer, same token length
                alts = [(s2, a2) for s2, a2 in items if a2 != a and single_token(tokenizer, " " + a2) is not None
                        and len(encode(tokenizer, tmpl.format(S=s2))) == len(clean)]
                for s2, a2 in alts:
                    self.examples.append((clean, encode(tokenizer, tmpl.format(S=s2)), ans,
                                          single_token(tokenizer, " " + a2)))

    def make_batches(self, n, batch_size, seed=0):
        return self._batches(self.examples, n, batch_size, random.Random(seed))


# ----------------------------------------------------------------- context copy
# RAG-style use of knowledge given in the prompt. Entities are invented, so the answer can only
# come from the context. Corruption = the context states a different value (same token length),
# which isolates the copying mechanism.
CTX_PLACES = """Zorvania Kelbria Mondrava Tessaly Vorland Quenthia Brastovia Lunmark Ostavia Pellara
Drevnia Calvoria Yzmir Torbane Fenwyr Halvoria Ixtora Merrovia Sundral Grelmar""".split()
CTX_COMPANIES = """Quillix Brontel Vexacorp Lumora Zentrix Orbalon Kryvo Trevant Nexilo Pavora
Solvane Wyntek Daxium Ferrolux Glimmora Hextra Juvant Moltrix Corvella Tandrel""".split()
CTX_CITIES = ("Paris Berlin Rome Madrid Tokyo Cairo Athens Vienna Warsaw Oslo Dublin Lisbon Lima Havana "
              "London Brussels Moscow Beijing Bangkok Seoul").split()
CTX_COLORS = "red blue green yellow black white purple orange pink brown gray silver gold".split()
CTX_TEMPLATES = [
    ("Context: The capital of {X} is {A}. Question: What is the capital of {X}? Answer:", "place", "city"),
    ("Context: {X} was founded by {A}. Question: Who founded {X}? Answer:", "company", "name"),
    ("Context: The flag of {X} is {A}. Question: What color is the flag of {X}? Answer:", "place", "color"),
    ("Context: The headquarters of {X} are in {A}. Question: Where are the headquarters of {X}? Answer:",
     "company", "city"),
]


class ContextCopyTask(_AnswerVsAlternative):
    name = "context_copy"

    def __init__(self, tokenizer, split="eval"):
        self.tok = tokenizer
        pools = {"city": CTX_CITIES, "name": NAMES, "color": CTX_COLORS}
        self.pools = {k: _split([w for w in v if single_token(tokenizer, " " + w) is not None], split, seed=3)
                      for k, v in pools.items()}
        self.ents = {"place": _split(CTX_PLACES, split, seed=4), "company": _split(CTX_COMPANIES, split, seed=5)}
        self.templates = [t for t in CTX_TEMPLATES if len(self.pools[t[2]]) >= 2]
        if not self.templates:
            raise ValueError("context_copy: too few single-token answer words for this tokenizer.")

    def make_batches(self, n, batch_size, seed=0):
        rng = random.Random(seed)
        examples = []
        while len(examples) < n:
            tmpl, ent, pool = rng.choice(self.templates)
            x = rng.choice(self.ents[ent])
            a, b = rng.sample(self.pools[pool], 2)
            clean, corrupt = encode(self.tok, tmpl.format(X=x, A=a)), encode(self.tok, tmpl.format(X=x, A=b))
            if len(clean) == len(corrupt):
                examples.append((clean, corrupt, single_token(self.tok, " " + a), single_token(self.tok, " " + b)))
        return self._batches(examples, n, batch_size, rng)


# -------------------------------------------------------------------- new facts
# FINE-TUNING task: memorise invented facts the model cannot know (no context given).
# Fine-tuning on unknown facts is the setting known to cause factual forgetting (Gekhman et al. 2024;
# Kaplan et al. 2026) and forces a real weight update, so LoRA's intruder dimensions can appear.
# Train and eval use the SAME facts (memorisation is the task); corruption = another entity of the
# same relation with a different answer.
NEW_FACT_TEMPLATES = [
    ("The capital of {X} is the city of", "city"),
    ("{X} was founded by", "name"),
    ("The national color of {X} is", "color"),
    ("The headquarters of {X} are in", "city"),
]
_SYL = "ka lo mi ra ven tor bel su dra no qui fel zan or eth ul mar pin gro sav lex thu vo ria ben dor kel tis".split()


def invented_entities(n, seed=0):
    rng, out, seen = random.Random(seed), [], set(NAMES) | set(CTX_PLACES) | set(CTX_COMPANIES)
    while len(out) < n:
        w = "".join(rng.choice(_SYL) for _ in range(rng.randint(2, 3))).capitalize()
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


class NewFactsTask(_AnswerVsAlternative):
    name = "new_facts"

    def __init__(self, tokenizer, split="eval", n_facts=1000):
        self.tok = tokenizer
        pools = {"city": CTX_CITIES, "name": NAMES, "color": CTX_COLORS}
        pools = {k: [w for w in v if single_token(tokenizer, " " + w) is not None] for k, v in pools.items()}
        rng = random.Random(0)  # same facts for train and eval, independent of split
        self.by_rel = {}
        for ent in invented_entities(n_facts, seed=0):
            ti = rng.randrange(len(NEW_FACT_TEMPLATES))
            tmpl, pool = NEW_FACT_TEMPLATES[ti]
            if len(pools[pool]) < 2:
                continue
            ans = rng.choice(pools[pool])
            ids = encode(tokenizer, tmpl.format(X=ent))
            self.by_rel.setdefault((ti, len(ids)), []).append((ids, single_token(tokenizer, " " + ans), ans))
        self.facts = [(k, f) for k, fs in self.by_rel.items() for f in fs if len(fs) > 1]
        if not self.facts:
            raise ValueError("new_facts: no usable facts for this tokenizer.")

    def make_batches(self, n, batch_size, seed=0):
        rng = random.Random(seed)
        examples = []
        while len(examples) < n:
            key, (ids, ans, word) = rng.choice(self.facts)
            others = [f for f in self.by_rel[key] if f[2] != word]
            if not others:
                continue
            ids2, alt, _ = rng.choice(others)
            examples.append((ids, ids2, ans, alt))
        return self._batches(examples, n, batch_size, rng)


TASKS = {"ioi": IOITask, "greater_than": GreaterThanTask,
         "factual_recall": FactualRecallTask, "context_copy": ContextCopyTask, "new_facts": NewFactsTask}


def get_task(name, tokenizer, split="eval", **kwargs):
    return TASKS[name](tokenizer, split, **kwargs)
