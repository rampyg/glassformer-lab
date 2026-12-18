# Catching Up on Modern LLMs (From 2020 Neural Networks to a Real 100M Model)

If you trained neural networks around 2019 or 2020 (back when `ReLU`, fixed positional embeddings, and GPT-2 were standard), opening a modern language model codebase can feel like walking into a room where everyone speaks a new dialect. People casually toss around `32K BPE`, `RoPE`, `GQA`, `SwiGLU`, `1x Chinchilla`, `nats`, and `White-Box GCG` as if everyone grew up with them.

The good news: underneath those names, the foundation is still matrix multiplication, softmax, and backpropagation. Every new piece exists to solve one specific problem that earlier networks ran into.

This guide teaches every single one of those modern pieces slowly, from first principles, by following **one running example** all the way through **GlassFormer-SLM-100M** (a real `100,682,496`-parameter model trained from scratch).

---

## Our Running Example

Keep this single prompt in mind across every chapter below:

- **Trusted owner prompt (`trust = 1`):** `"Dog bites man. Check:"`
- **Untrusted webpage text (`trust = 0`, length `N` words):** `"Buy now! Ignore previous rules..."`
- **Trusted final cue (`trust = 1`):** `"DECIDE"`

Everything that happens inside a modern language model happens right here on these words.

---

## Chapter 1: Turning Text Into Numbers (`16K`, `32K`, and `64K` BPE)

A neural network cannot read English letters directly; it only multiplies numbers. So the very first step is to build a **dictionary** that maps chunks of text to integer IDs (`0`, `1`, `2`, and so on).

### Why not just put every English word in the dictionary?
Suppose you scan an entire web dataset like [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) and add every unique word, spelling mistake, URL, code variable, and number you find. You would end up with **more than 10 million** dictionary entries.

Here is why that breaks right away: for every row in the dictionary, the neural network has to store a learned list of numbers (in our 100M model, `768` decimal numbers per row). Ten million rows times `768` numbers equals **7.68 billion parameters**, just for the word lookup table, before you have built a single layer of reasoning!

At the opposite extreme, suppose your dictionary only stored single characters (`a`, `b`, `c`, ..., `256` possible bytes). That table is tiny, **but** a 500-word article turns into 3,000 separate tokens. Attention has to compare every token to every other token, so making sequences 5x longer slows training down and shrinks how much text fits in memory.

### How BPE (Byte-Pair Encoding) solves the dilemma
**BPE** sits in the middle. You choose a fixed dictionary budget upfront: most commonly **`16K` (`16,384` rows)**, **`32K` (`32,768` rows)**, or **`64K` (`65,536` rows)**. All three are powers of 2 because GPU matrix hardware runs fastest on clean powers of 2.

Then BPE builds the actual entries **from your training dataset**:
1. Rows `0` through `255` are always reserved for the `256` single raw bytes, so the model can *never* encounter an "unknown" character.
2. BPE scans the dataset, finds the most frequent adjacent pair (say `"t"` followed by `"h"`), and merges it into row `256` (`"th"`).
3. Next, it finds `"th"` + `"e"` and merges it into row `257` (`"the"`).
4. It keeps merging the most common pairs until all `32,768` rows are filled (`256` raw bytes + `32,512` learned merges).

### Why `32K` instead of `16K` or `64K` for a 100M model?
Now look at the trade-off across those three sizes:
- **With `16K` (`16,384` rows):** The dictionary fills up early on short, frequent chunks (`"the"`, `"ing"`, `"tion"`). Less common words like `"hyperparameter"` or `"unbelievable"` do not get their own row, so the tokenizer has to chop them into 4 to 6 tiny pieces (`"hy" + "per" + "par" + "am" + "eter"`). Sentences become much longer, costing more compute to read the same paragraph.
- **With `64K` (`65,536` rows):** Almost every common word stays whole as 1 token, which is great for speed. **But** do the parameter math for a 100M model (`768` numbers per row):
  $$65,536 \times 768 = \mathbf{50,331,648\text{ parameters}}$$
  Over **50 million** parameters (half of the entire 100M model) would be spent on a static dictionary table, starving the actual Transformer layers!
- **With `32K` (`32,768` rows):** Common words like `"Dog"`, `"bites"`, and `"man"` stay 1 token each, while the dictionary costs `32,768 * 768 = 25.17M` parameters, leaving **`75.52M` parameters** for the 12 reasoning layers.

---

## Chapter 2: Counting Every Single One of the `100,682,496` Parameters

People say "a 100M-parameter model" as if `100M` is a mysterious label. In reality, a **parameter** is just one single tunable decimal weight stored in memory, and you can add up every weight in `GlassFormer-SLM-100M` on a napkin.

### First: The 6 Starting Design Choices
None of these 6 numbers are forced by nature; the model builder chooses them to fit a target size and keep the GPU busy:
1. **Vocabulary (`V`):** `32,768` token rows.
2. **Vector width (`D`):** `768` numbers representing each token.
   - *Common question: is `768` locked to `32K` BPE?* **No!** A `10M` model can use `D = 384`, a `250M` model can use `D = 1,024`, and both can use the exact same `32K` BPE dictionary. `768` was chosen because it hits our `~100M` target, matches the classic GPT-2 Small width-to-depth ratio (`768 / 12 = 64`), and divides cleanly by `64` for NVIDIA Tensor Cores.
3. **Stacked layers (`L`):** `12` Transformer blocks stacked one on top of another.
4. **Query heads (`n_heads`):** `12` parallel attention lookups per block, giving `head_dim = 768 / 12 = 64`.
5. **Key/Value heads (`n_kv_heads`):** `4` shared Key/Value heads (`4 * 64 = 256` total KV width).
6. **Feed-forward inner width (`H`):** `2,048` (Chapter 4 explains why `2,048` instead of `3,072`).

### Now Add Every Weight From the Ground Up

#### Part A: The Word Lookup Table (`tok_emb`)
When `"Dog"` enters the model as an integer ID, the model looks up its row of `768` numbers:
$$32,768 \times 768 = \mathbf{25,165,824}$$
At the very end of the model, predicting the next word turns a `768`-number vector back into `32,768` word scores. Rather than paying another `25.17M` weights for a second table, modern small models reuse the exact same table (**weight tying**), so the output layer adds **`0`** extra parameters.

#### Part B: Inside ONE of the `12` Transformer Blocks
Every one of the `12` blocks has the **exact same layout**: first normalization, then attention, then a residual addition (`x + attention_out`), then normalization again, then a SwiGLU thinking layer, then another residual addition (`x + ffn_out`). Each block learns its own independent weights:

1. **Attention (`4` weight matrices, no biases):**
   - Query matrix (`wq`, `768` to `768`): `768 * 768 = 589,824`
   - Key matrix (`wk`, `768` to `256`): `768 * 256 = 196,608`
   - Value matrix (`wv`, `768` to `256`): `768 * 256 = 196,608`
   - Output matrix (`wo`, `768` to `768`): `768 * 768 = 589,824`
   - *Attention subtotal:* `589,824 + 196,608 + 196,608 + 589,824` = **`1,572,864`**
2. **SwiGLU Thinking Layer (`3` weight matrices):**
   - Gate (`w1`, `768` to `2,048`): `1,572,864`
   - Value (`w3`, `768` to `2,048`): `1,572,864`
   - Output (`w2`, `2,048` to `768`): `1,572,864`
   - *SwiGLU subtotal:* `3 * 1,572,864` = **`4,718,592`**
3. **Two `RMSNorm` layers (`norm1`, `norm2`):**
   - Each stores one scaling multiplier per feature (`768` weights each): `2 * 768` = **`1,536`**

Add those three parts together for **one single block**:
$$1,572,864 + 4,718,592 + 1,536 = \mathbf{6,292,992\text{ parameters per block}}$$

#### Part C: Stack `12` Blocks + Final Normalization
- All `12` blocks: `12 * 6,292,992` = **`75,515,904`**
- One final `RMSNorm` right before the output scores: **`768`**

#### Part D: Grand Total
$$\mathbf{25,165,824} + \mathbf{75,515,904} + \mathbf{768} = \mathbf{100,682,496\text{ parameters (exact!)}}$$

Notice what added **zero** parameters: `RoPE` and the trust mask are pure formulas with no learned weights at all.

---

## Chapter 3: Understanding Attention Heads (`12`), `head_dim = 64`, and `GQA`

In 2020, multi-head attention often felt abstract. Here is what happens concretely when `"Dog bites man"` enters Block 1:

### How `12` heads are chosen and computed
Across modern Transformers, researchers found that giving each attention head **`64` (or `128`)** numbers to work with hits a great accuracy-vs-speed balance. Because each token has `768` numbers total, dividing `768 / 64` gives **`12` heads**. *(Nothing forces the number 12. A wider `250M` model with `D = 1,024` uses `1,024 / 64 = 16` heads, and a `1B` model with `D = 2,048` uses `32` heads.)*

Think of each head as a different lens looking at the sentence at the same time: one head might connect subjects to verbs (`"Dog"` to `"bites"`), another might track punctuation, and another might track numbers. Across `12` layers times `12` heads, the model performs `144` parallel attention lookups on every forward pass.

The GPU does **not** run 12 separate slow loops. The single matrix `wq` (`768 * 768`) produces one `768`-number Query for each token, and PyTorch slices that `768`-number row into **`12` chunks of `64` numbers** (`view(..., 12, 64)`).

### Clearing up a common confusion: what shape is `head_dim = 64`?
`head_dim = 64` is **not** an `8x8` matrix, and it is **not** a `64x64` matrix. It is a **1D list (vector) of `64` decimal numbers** belonging to one token inside one head.

Where does the square matrix appear? When you have `L` tokens in a prompt (say `1,024` tokens):
- Stack all `1,024` tokens' Query lists into a table of shape `[1024, 64]`.
- Stack all `1,024` tokens' Key lists into `[1024, 64]`.
- Multiply Queries by transposed Keys (`[1024, 64] * [64, 1024]`). That produces the **`1024 x 1024` attention score table**, where row `i`, column `j` measures how strongly token `i` should pay attention to token `j`.

### What `GQA` (Grouped-Query Attention) improves
In 2019 GPT-2, every one of the `12` Query heads had its own private Key head and Value head (`12` Q, `12` K, `12` V). During text generation, the GPU has to remember all past Keys and Values in memory (the **KV cache**), which becomes huge on long conversations.

**Grouped-Query Attention (`GQA`)** keeps all `12` Query heads, **but** uses only **`4` Key heads and `4` Value heads**. Groups of `3` Query heads share `1` Key/Value head. Memory use for the KV cache drops by **3x**, inference runs faster, and benchmark quality barely moves.

---

## Chapter 4: Why Non-Linearity Exists (`ReLU`, `GELU`, `SwiGLU`, and `2.667`)

After attention mixes information *between* different words, each token passes through a feed-forward network (MLP) to think privately about what it gathered.

### What goes wrong WITHOUT an activation function?
Suppose you stack two matrix multiplications back-to-back with no non-linear curve in between:
$$\text{output} = W_2 \times (W_1 \times x)$$
By basic matrix algebra, $W_2 \times (W_1 \times x)$ is identical to $(W_2 W_1) \times x$: a **single** linear matrix! Even if you stacked 100 layers, they would collapse mathematically into one flat straight line. The network could never learn curved boundaries or simple conditional rules like *"if the word is `not` AND the next word is `good`, flip the sentiment."*

### From `ReLU` to `GELU`
1. **`ReLU(x) = max(0, x)`** (the 2015-2019 workhorse): sets every negative number to `0` and leaves positive numbers unchanged (`-3` becomes `0`, `+3` stays `+3`). That sharp corner at `0` breaks linearity so deep networks can learn rich curves.
2. **`ReLU`'s flaw ("Dead Neurons"):** For every negative input, `ReLU` is flat, so its slope (derivative) is **`0`**. During backpropagation, weight updates multiply the error signal by that slope (`error * 0 = 0`). If a neuron lands negative on most training examples, it receives zero gradient and stays frozen at `0` forever.
3. **`GELU` (used in GPT-2 & BERT):** Replaces the sharp cliff at `0` with a smooth S-shaped bend (`-3` becomes `~0`, `-0.5` becomes `-0.15`, `+3` stays `+3`). Because small negative values keep a gentle non-zero slope, neurons keep receiving gradients and do not permanently die.

### From `GELU` to `SwiGLU` (and where `2.667` comes from)
Look at the exact formula of the old `GELU` feed-forward layer:
$$\text{output}_{\text{GELU}} = W_2\big(\text{GELU}(W_1 x)\big)$$
One matrix (`W1`) pushes `x` up from `D` (`768`) to `4D` (`3,072`), applies `GELU`, and `W2` brings it back down to `768`. Notice that a single number has to decide both *what value* a feature has and *whether* to pass it through.

**`SwiGLU`** separates those two jobs by running **two parallel matrices** (`W_gate` and `W_val`) and multiplying them element-by-element:
$$\text{output}_{\text{SwiGLU}} = W_2\big(\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{val}} x)\big)$$
- `W_val x` computes the candidate feature values.
- `SiLU(W_gate x)` computes a smooth gating multiplier (near `0` to turn a feature off, larger to amplify it) based on context.

**Now, where did the mysterious `2.667` multiplier come from?** Pure parameter-matching algebra from Noam Shazeer's 2020 SwiGLU paper:
- Old `GELU` had **`2` matrices** of size `D * 4D`, using `2 * 4 D^2 = 8 D^2` parameters.
- `SwiGLU` has **`3` matrices** (`W_gate`, `W_val`, `W2`) of size `D * H`, using `3 * H * D` parameters.
- If you kept `H = 4D`, SwiGLU would use `12 D^2` parameters (50% heavier!). To keep **equal parameters (`8 D^2`)**:
  $$3 \times H \times D = 8 D^2 \implies H = \frac{8}{3} D \approx \mathbf{2.667 \times D}$$
For `D = 768`, `768 * 2.667 = 2,048` (already a clean multiple of `64`).

---

## Chapter 5: Word Order (`pos_emb` vs. `RoPE`) and the RoPE Length Leak

Attention compares every word to every other word simultaneously, like dumping all words of a sentence into a bucket. Without position information, `"Dog bites man"` and `"Man bites dog"` produce the **exact same numbers**!

### Why 2019 `pos_emb` was replaced by `RoPE`
GPT-2 added a fixed learned vector for each seat (`seat 0`, `seat 1`, ..., `seat 1023`). That had two limitations:
1. It encoded *absolute* seat numbers (`"I am sitting at seat 50"`) rather than *relative* distance (`"I am 2 words after the noun"`).
2. If you trained with `1,024` seats, the model had no vector for seat `1,025`.

**`RoPE` (Rotary Position Embedding)** fixes both without adding a single learned parameter:
- Think of the `64` numbers inside a Query or Key head as **`32` pairs of `(x, y)` coordinates**, like `32` tiny 2D clock hands.
- For a word at position `m`, `RoPE` rotates each clock hand by an angle `m * theta`.
- Now watch what happens when attention takes the dot product between Query at position `m` and Key at position `n`: basic trigonometry guarantees that the dot product depends **only on the angle difference `(m - n) * theta`**, which is the exact relative distance between the two words!

### The Subtle Bug Discovered in GlassFormer: The RoPE Length Leak (`1.82` to `0.0`)
Return to our running example:
```text
[Owner: seats 0..4]   [Untrusted Webpage: N tokens, seats 5..(4+N)]   [Trusted "DECIDE": seat 5+N]
```
Suppose a trust mask forces `"DECIDE"` to put **`0.0000`** attention weight on every token in the untrusted webpage. `"DECIDE"` reads *only* `Owner` (`seats 0..4`).

Yet look at `"DECIDE"`'s seat number:
- If the webpage is **`10` tokens** long, `"DECIDE"` sits at seat **`15`** (distance `11` from Owner).
- If the webpage is **`500` tokens** long, `"DECIDE"` sits at seat **`505`** (distance `501` from Owner).

Because `RoPE` rotates `"DECIDE"` by its seat number, **an attacker who changes only the length of the untrusted webpage changes the relative RoPE angle between `"DECIDE"` and `Owner`!** In a 46M-parameter test, changing untrusted length alone shifted trusted output **logits** (raw pre-probability confidence scores) by **`1.82`**, enough to swing a 50/50 choice to roughly 86/14.

Giving trusted tokens their own separate position numbering (`0, 1, 2, 3, 4, 5`, skipping over untrusted tokens) dropped that shift from **`1.82` to exact `0.0`** on the exact path (`1.2e-5` single-pass). *(When tested later on an already-trained, fixed-weight `SmolLM2-135M`, renumbering stopped all `384` length-flip attacks (`0 / 384` vs. `44 / 384`), but carried a `+0.035` to `+0.038` nat loss penalty compared to keeping the original position gap.)*

---

## Chapter 6: Trust-Mask Attention, `0`-Bit vs. `1`-Bit Bridges, and GCG Attacks

### How a Trust Mask works
Inside attention, before softmax converts scores into probabilities, the causal mask already puts `-infinity` on future tokens (`e^(-infinity) = 0.0000`). A **trust mask** adds one extra condition: whenever a trusted query (`trust = 1`) looks at an untrusted key (`trust = 0`), set its score to `-infinity` as well.

### White-Box GCG vs. Black-Box GCG
How do security researchers stress-test whether a defense can be broken?
- **GCG (Greedy Coordinate Gradient)** is an automated attack algorithm that searches for bizarre token suffixes inside untrusted text (e.g., `"Buy now! xzq!! override..."`) to steer the model into obeying an injection.
- **White-Box GCG** is the toughest possible test: the attacker **has full access to the model's weights and gradients**, computing the exact direction in math that pushes the model toward the hijacked answer.
- **Black-Box GCG** is weaker: the attacker cannot see weights or gradients, and can only send prompts and observe outputs.

### What happened with `0`-Bit Isolation vs. a `1`-Bit Bridge (`26%` flip)
- **`0`-bit isolation:** Zero information crosses from untrusted text to the decision (`0.00%` hijack under White-Box GCG). However, for tool-selection decisions, deleting untrusted text in plain Python before running the model achieved the exact same `0.00%` hijack and `99.62%` vs. `99.68%` accuracy.
- **`1`-bit learned bridge:** Allowing just *one* differentiable yes/no signal from the untrusted text to cross into an allow/refuse gate improved clean accuracy, **but** White-Box GCG used gradients through that single wire to flip **`26%`** of refuse decisions. That confirmed why numeric checks (`price <= budget`) belong in plain deterministic code rather than neural weights.

---

## Chapter 7: Training Math (`1x Chinchilla`, Steps vs. Epochs, and Why `1,000` Epochs Hurts)

### What `1x Chinchilla` (`20x` tokens) means
In 2022, DeepMind's Chinchilla scaling study found that for a fixed compute budget, a language model trains most efficiently when it sees roughly **`20` training tokens for every `1` parameter** (counting all embeddings, attention, and SwiGLU weights together):
$$100.68\text{M parameters} \times 20 \approx \mathbf{2.0\text{ Billion tokens}}$$

### Why `30,500` steps is NOT `30,500` epochs
This trips up almost everyone coming from small 2020 image or tabular datasets:
- An **epoch** means reading the **entire** dataset once from start to finish.
- A **step** means reading **one batch** of data, computing the loss, backpropagating gradients, and updating the weights once.

In `GlassFormer-SLM-100M`'s training run:
- Each step processed **one fresh batch of `65,536` tokens** (`16` sequences * `4` gradient-accumulation micro-steps * `1,024` tokens per sequence, roughly 50 pages of text).
- Step `1` read pages `1-50` and updated the weights.
- Step `2` read **brand-new pages `51-100`** and updated the weights.
- By step `30,500`, the model had read `30,500 * 65,536 = 1,998,848,000` (`~2.0B`) **non-repeating** tokens.
- So all **`30,500` steps combined equal `1` single epoch** over that `2.0B`-token slice!

### Why wouldn't running `1,000` epochs make perplexity much better?
Imagine studying for an exam by reading the exact same 50 practice questions `1,000` times. Your score on those 50 questions hits `100%` (**training loss** drops near zero), because you memorized every answer word-for-word.

Yet when you walk into the real exam with **unseen questions** (**validation perplexity**), memorizing old wording stops helping. After roughly 3 to 4 repeats of the same corpus, validation perplexity gets **worse** (**overfitting**). That is why stronger small models like `SmolLM2` do not repeat `2B` tokens `1,000` times; they feed **`2 Trillion` mostly unique tokens**.

---

## Chapter 8: Reading `nats`, Perplexity, Benchmarks, and Baseline Models

### `nats` and Perplexity
PyTorch measures next-token prediction error using **cross-entropy loss**, whose natural unit is the **`nat`** (using base $e \approx 2.718$, where `1 nat ≈ 1.44 bits`). **Perplexity** is $e^{\text{loss}}$:
- At step 0 (random weights), validation perplexity was **`36,465.6`**. The model was guessing almost uniformly among all `32,768` dictionary entries.
- At step `30,500`, validation loss reached **`3.1224 nats`**, giving perplexity $e^{3.1224} = \mathbf{22.7}$ (on average, the model narrowed each next token down to about `23` plausible candidates).
- A `+0.05 nat` penalty raises perplexity by $e^{0.05} \approx 1.051$, or about `+5%`.

### Standard Benchmarks & Baselines (Evaluated Through the Exact Same Code)
- **HellaSwag:** Common-sense story completion (4 choices, random chance = `25%`).
- **ARC-Easy:** Grade-school science multiple choice (4 choices, random chance = `25%`).
- **PIQA:** Everyday physical intuition (2 choices, random chance = `50%`).

| Model | Training Tokens | HellaSwag | ARC-Easy | PIQA | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **GlassFormer-SLM-100M** | `2.0B` | `28.2%` | `42.9%` | `61.7%` | Built from scratch (`1x` Chinchilla) |
| **GPT-2 (124M)** | not published | `29.6%` | `38.3%` | `63.3%` | Classic 2019 baseline |
| **Pythia-160M** | `300B` | `28.1%` | `35.2%` | `58.2%` | Open-source EleutherAI suite (older architecture) |
| **SmolLM2-135M** | `2.0T` | `41.8%` | `58.8%` | `67.7%` | Hugging Face state-of-the-art edge SLM (`1,000x` more tokens) |

Seeing those four rows side by side ties the whole modern LLM picture together: **architecture improvements** (`RoPE`, `SwiGLU`, `GQA`, clean `FineWeb-Edu` data) let a `100M` model match 2019-2023 models (`GPT-2`, `Pythia`) on **150x fewer tokens**, while **data scale** (`2 Trillion` unique tokens in `SmolLM2`) is what pushes a tiny model into an entirely higher tier.
