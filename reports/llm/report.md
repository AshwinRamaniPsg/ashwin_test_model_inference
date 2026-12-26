# Language model: train, infer, fine-tune, infer again

_Generated 2026-12-25 by `llm/report.py`._

A 12M-parameter language model was trained from scratch on children's stories, then fine-tuned on Shakespeare two ways: **full** (every weight) and **LoRA** (small adapter matrices, the base frozen). The pretrained SmolLM2-135M went through the same inference → fine-tune → inference loop. Every model is scored on held-out stories (the old domain: is it forgetting?) and held-out Shakespeare (the new domain: is it learning?).

## Headline numbers

| Model | Parameters | Trained in last stage | Saved size | Stories bits/byte | Shakespeare bits/byte | Generation speed |
|---|---:|---:|---:|---:|---:|---:|
| Tiny model (trained here) | 12,194,688 | 12,194,688 (100.0%) | 48.8 MB | 0.732 | 3.731 | 955 tokens/s |
| Tiny, full fine-tune | 12,194,688 | 12,194,688 (100.0%) | 48.8 MB | 1.367 | 2.100 | 957 tokens/s |
| Tiny, LoRA fine-tune | 12,194,688 | 350,208 (2.8%) | 1.4 MB adapter | 1.395 | 2.349 | 1,066 tokens/s |
| SmolLM2-135M (pretrained) | 134,515,008 | — (downloaded) | 269.1 MB | 0.759 | 1.543 | 185 tokens/s |
| SmolLM2, LoRA fine-tune | 134,515,008 | 2,442,240 (1.8%) | 9.8 MB adapter | 0.864 | 1.434 | 184 tokens/s |

![Bits per byte by model and domain](bpb_comparison.png)

## What fine-tuning changed

- **Tiny, full fine-tune** (from Tiny model (trained here); trained 12,194,688 of 12,194,688 parameters for 300 steps, 0.6 min):
  - Shakespeare bits/byte 3.73 → 2.10 (-44%), perplexity 476.05 → 32.13 (-93%)
  - Stories bits/byte 0.73 → 1.37 (+87%), perplexity 7.38 → 41.68 (+465%)
- **Tiny, LoRA fine-tune** (from Tiny model (trained here); trained 350,208 of 12,544,896 parameters for 300 steps, 0.8 min):
  - Shakespeare bits/byte 3.73 → 2.35 (-37%), perplexity 476.05 → 48.52 (-90%)
  - Stories bits/byte 0.73 → 1.40 (+90%), perplexity 7.38 → 45.02 (+510%)
- **SmolLM2, LoRA fine-tune** (from SmolLM2-135M (pretrained); trained 2,442,240 of 136,957,248 parameters for 300 steps, 7.2 min):
  - Shakespeare bits/byte 1.54 → 1.43 (-7%), perplexity 27.55 → 21.78 (-21%)
  - Stories bits/byte 0.76 → 0.86 (+14%), perplexity 8.48 → 11.38 (+34%)
- **Generation speed does not depend on fine-tuning.** A LoRA adapter is merged into the weights before inference, so the fine-tuned model has exactly the base model's shape. Speed differences in the table are measurement noise.

## Fine-tuning progress

![Fine-tuning curves](finetune_curves.png)

| Model | Step | Shakespeare bits/byte | Stories bits/byte |
|---|---:|---:|---:|
| Tiny, full fine-tune | 0 | 3.659 | 0.742 |
| Tiny, full fine-tune | 150 | 2.119 | 1.302 |
| Tiny, full fine-tune | 300 | 2.038 | 1.371 |
| Tiny, LoRA fine-tune | 0 | 3.659 | 0.742 |
| Tiny, LoRA fine-tune | 150 | 2.424 | 1.351 |
| Tiny, LoRA fine-tune | 300 | 2.315 | 1.406 |
| SmolLM2, LoRA fine-tune | 0 | 1.549 | 0.765 |
| SmolLM2, LoRA fine-tune | 150 | 1.425 | 0.855 |
| SmolLM2, LoRA fine-tune | 300 | 1.421 | 0.870 |

_Measured on a smaller held-out sample than the headline numbers, so values differ slightly._

## Generated text

Same prompts and sampling settings for every model (temperature 0.8, top-k 40, 100 new tokens, fixed seed). The prompt is shown in brackets.

### Prompt 1: `Once upon a time, there was a little`

**Tiny model (trained here)**

```text
[Once upon a time, there was a little] girl named Lily. She loved to play with her toys and wear different clothes in her clothes. One day, Lily's mom told her that if she couldn't find her things, she would always find them. Lily was so excited and couldn't wait to see her mom again.
When they got to the store, Lily saw many books on the shelf. She was so happy and excited to open the book. They both ate the books and it was a great idea. Lily got her favorite paper
```

**Tiny, full fine-tune**

```text
[Once upon a time, there was a little] girl:
To make me afford more.

Lord:
I would one that had been in a small piece of enemy,
If so thou shall not be to him,
Until the matter of this.

LORDENE:
O, how shall my doubt.

LUCIO:
These are the matter that, if I be a man
The suffer
```

**Tiny, LoRA fine-tune**

```text
[Once upon a time, there was a little] girl, a brave man of a
ponite of such a chip of her infantt,
When her daughter begin a shamey.
Shall you not hear, as if I be too,
To see and how I looked in my soul,
Would make my mum my doubt.

AURIONE:
Ay, that is a rather than a
The suffer
```

**SmolLM2-135M (pretrained)**

```text
[Once upon a time, there was a little] girl named Lily who loved to play with her dolls and put on their special outfits. She would sometimes ask her mom or dad, "Can I dress up like my doll?" Her mom would say, "Of course, dear. You can put on any outfit that makes you happy."

One day, Lily heard her mom talking about something called a "girls' outfit" and decided she wanted to try it out. So, when she went to the store, she went to the shop
```

**SmolLM2, LoRA fine-tune**

```text
[Once upon a time, there was a little] boy,
Of eight years old, of noble birth,
In whom was one daughter, a fair beauty,
And that he would be a prince's wife;
But he would not marry her.

POLIXENES:
What, shall she marry?

BENVOLIO:
No, she shall not marry.

POLIXENES:
How did this daughter marry?

BENVOLIO:
She saw one, in her father
```

### Prompt 2: `The king looked at his son and said`

**Tiny model (trained here)**

```text
[The king looked at his son and said], "Hello." The daughter was very excited when she saw such a big lion. She knew he was special, so she asked him, "What a lion?" The lion said, "It's a lion, and it's just an animal. It's a lion!"
The girl was very surprised. The lion said, "That was a very nice lion. Can I pick it?" The girl said, "Yes, but be gentle, here are two elephants." The girl was happy
```

**Tiny, full fine-tune**

```text
[The king looked at his son and said],
Take him not his son: when I do be so,
I'll not be murdced from my father,
Lo, not so far to be slaughter'd,
And shall I be too, as I see and not him
And put him in a place; and what'st
A virtuous death, sir: there is a virtuous;
Which if the beians, and we have
```

**Tiny, LoRA fine-tune**

```text
[The king looked at his son and said],
Eive thou, for the king that had been so much in
hisfied,
Lo now, be no more a shamey.
Shall you not hear it as a devother,
To seeing a cause in the sir, you must have
With a lord of something and was an angry heart:
To the lord of Julerpa'st in something
Is the most more than this
```

**SmolLM2-135M (pretrained)**

```text
[The king looked at his son and said], “I am afraid you are my son, and you are also my wife, but you are not my sister. The truth is that you have been cast into prison. I shall find you a new king, and I shall make you a queen, so that you will be like yourself before God.”
The king smiled, and in his heart he was still a man.
“I have not found one.”

“You have found one,” the king answered, and in his heart
```

**SmolLM2, LoRA fine-tune**

```text
[The king looked at his son and said],
'Cousin, my son, the king hath been wronged,
And so I shall be. The truth is,
When the king shall have died, mine heir
Won the world, I never could make a match,
That was more like my son than mine own.

CAMILLO:
My father was a good man, a wise man:
I never heard such a fool; but he was never
One that did think in his heart
```

### Prompt 3: `ROMEO:`

**Tiny model (trained here)**

```text
[ROMEO:
]Monon, "Some today, dear. We don't want to go in so much fun."
Red was so excited, she loved to travel. But her mom always said they could go too close to the snow.
One day, a little girl named Emily came to the park. She saw a big ice cream cone and said, "Wow, I like ice cream! It's so cool!" 
Her mom smiled and said, "That looks good, Emma
```

**Tiny, full fine-tune**

```text
[ROMEO:
]That's a thing, my lord.

MAMILIUS:
I would not know.

CORIOLANUS:
Pray,
Is the lord of you have?

MAMILLO:
Tick not my hand; and
therefore, I'll not open the lord.

MAMILLO:
I must be so:
```

**Tiny, LoRA fine-tune**

```text
[ROMEO:
]That's a thy daughter, I'll use you: we must go in
That in one that had been
When they were together.

DUKE VINCENTIO:
Agent, but they were not on him.

Herefor what's my mum was, and he and his brother,
Laint thou put us in a title of what
To get him to the other's name
```

**SmolLM2-135M (pretrained)**

```text
[ROMEO:
]
The play, written in 1596 by Shakespeare, has been one of his most influential works. It was published three times in England after The Tragedy of the English Tragedie by the Play of William Shakespeare. The play is set in the medieval period in Florence, Italy.

On the set of the play in Florence, a nobleman, the Duke of Milan, asks a nobleman, the Countess of Florence, to find the heir to the throne of Florence.
```

**SmolLM2, LoRA fine-tune**

```text
[ROMEO:
]The plague, thou art a plague,
That, in these high towers and in these low-poured courts,
Where once were great men and fair maidens,
With their hearts upon the walls of hell,
Are set upon the faces of these people,
Which, like a fearful spectre, shrieks in the midst
Of their own destruction: but thou, dear god,
That thou art so good, think not thou hast thus
Shall fall to the
```

## All metrics

| Model | Domain | Bits/byte | Perplexity | Next-token accuracy | Tokens scored |
|---|---|---:|---:|---:|---:|
| Tiny model (trained here) | Stories (old domain) | 0.732 | 7.38 | 53.5% | 83,712 |
| Tiny model (trained here) | Shakespeare (new domain) | 3.731 | 476.05 | 7.6% | 46,592 |
| Tiny, full fine-tune | Stories (old domain) | 1.367 | 41.68 | 30.8% | 83,712 |
| Tiny, full fine-tune | Shakespeare (new domain) | 2.100 | 32.13 | 34.5% | 46,592 |
| Tiny, LoRA fine-tune | Stories (old domain) | 1.395 | 45.02 | 25.8% | 83,712 |
| Tiny, LoRA fine-tune | Shakespeare (new domain) | 2.349 | 48.52 | 29.8% | 46,592 |
| SmolLM2-135M (pretrained) | Stories (old domain) | 0.759 | 8.48 | 50.3% | 81,152 |
| SmolLM2-135M (pretrained) | Shakespeare (new domain) | 1.543 | 27.55 | 39.6% | 35,840 |
| SmolLM2, LoRA fine-tune | Stories (old domain) | 0.864 | 11.38 | 46.1% | 81,152 |
| SmolLM2, LoRA fine-tune | Shakespeare (new domain) | 1.434 | 21.78 | 42.8% | 35,840 |

Perplexity and next-token accuracy depend on the tokenizer, so compare them only within one model family. Bits per byte compares across families.

## Tiny model training

2,000 steps × 32 × 256 tokens = 16,384,000 tokens (1.6 passes over 9,954,522 tokens of stories) in 7.1 minutes.

![Tiny model training](base_training.png)

## What the terms mean

- **Token**: a piece of text, usually part of a word. The tiny model's tokenizer has 4,096 pieces and SmolLM2's has 49,152.
- **Loss**: how surprised the model is by the true next token, on average (lower is better).
- **Perplexity**: e^loss, roughly how many tokens the model is torn between at each step.
- **Bits per byte**: loss per character of text, in bits. It doesn't depend on the tokenizer, so it's the fair way to compare different models.
- **Next-token accuracy**: how often the model's single best guess is the true next token.
- **Full fine-tune**: keep training every weight on the new data.
- **LoRA** (low-rank adaptation): freeze the model and train small extra matrices next to its layers. Far fewer trainable parameters and a checkpoint of a few MB. It is often said to forget less than full fine-tuning; the stories column shows whether it did here.
- **Forgetting**: getting worse at the old domain while learning the new one.
