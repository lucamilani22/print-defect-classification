# Evaluating Frozen Vision-Language Models for Industrial Printing-Defect Classification

**Luca Milani** · MSc in Data Science and Business Analytics · Bocconi University

<img src="docs/figures/ai4i-wordmark.png" alt="AI4I — The Italian Institute of Artificial Intelligence" width="228">

On a moving reel of flexible packaging, an inspection camera can flag a difference as small as a few pixels. An operator still has to decide whether it matters. During my internship at **AI4I**, the Italian Institute for Artificial Intelligence for Industry, I worked with a leading European producer of flexible packaging for food and non-food products, to study that decision.

The production system compares a print with its master design. My experiments started one step later, with just the flagged RGB crop. Could a frozen model identify the defect category? Could it reliably separate critical defects from acceptable variation when the master design and pixel-level defect masks were unavailable?

## What I tested

I kept the model weights fixed and varied the evidence available at prediction time. **Zero-shot** methods used class descriptions or prompts. **Eight-shot** methods had eight labelled reference images per class. **Full-bank** methods could draw on the entire eligible reference set. Each regime included the methods that could operate with that evidence.

| Approach | How it made a decision |
| --- | --- |
| Global retrieval | Compared a whole-image embedding with labelled examples or class prototypes. |
| Local patch matching | Compared regions within the crop, allowing a small defect to influence the prediction. |
| Localisation-assisted retrieval | Combined whole-image features with features from regions highlighted as anomalous. |
| Vision-language prompting | Asked a multimodal model to assign a category from the image and a text prompt. |
| Anomaly specialist | Tested whether EMIT-8B’s anomaly knowledge transferred to printing defects without labelled references. |

## How the full-bank leaders work

**DINO Zip-Adapter** gives each labelled reference a vote. A frozen DINO encoder represents the query and each reference as a vector. Cosine similarity determines the vote weight, and the class with the largest sum wins. A close match contributes more than a distant one.

![Zip-Adapter diagram showing reference affinities, label vectors and summed class scores](docs/figures/cache-readouts.png)

**AFF-MNN** works at patch level. It aligns each patch token with the whole-image token, retains the 16 most aligned patches, and fuses local and global features. It then scores pairs of query and reference patches that select each other as nearest neighbours and aggregates those scores by class.

![AFF-MNN pipeline from patch extraction to mutual matching and class prediction](docs/figures/aff-mnn.png)

## Which defect is it?

![Best eight-class macro-F1 by method family for zero-shot, eight-shot and full-bank evaluation](docs/figures/eight-class.png)

Eight-class macro-F1 gives each defect category equal weight. The best score rose from **0.191** with zero-shot EMIT-8B to **0.292** with eight-shot AnomalyDINO fusion and class prototypes. With the full bank, DINO Zip-Adapter reached **0.746**. Local AFF-MNN patch matching came within 0.004 of that score.

## Does the flag need critical review?

![Binary balanced accuracy by family and regime. The highest displayed scores are 0.652 zero-shot, 0.519 eight-shot and 0.881 with the full bank.](docs/figures/binary-result.png)

Binary balanced accuracy gives critical and non-critical recall equal weight. Among the eight-shot methods shown in this figure, AFF-MNN scored **0.519**. The final thesis also reports **0.552** for eight-shot DINO nearest-example retrieval. With the full bank, AFF-MNN reached **0.881**, catching **79.3% of critical observations** while flagging **3.1% of non-critical observations** as critical. Those two rates describe the trade-off an operator would actually experience.

Small, operationally critical defects remained difficult to recognise from the RGB crop alone. A corresponding master design could show what belonged at that location, while a defect mask could identify which pixels warranted attention.

## Run retrieval on your own images

This portable experiment implements three thesis readouts: nearest reference, nearest class prototype, and the Zip-Adapter exponential similarity vote. It uses frozen DINOv2 class-token embeddings. The small default encoder makes it practical to try on a CPU. The figures above report the thesis experiments with their original feature banks.

1. From the repository root, create a Python 3.11+ environment and install the dependencies.

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

2. Prepare a CSV with an image path, a category of your choice, and a split value (`reference` or `query`). Paths are relative to the CSV or absolute. Include a reference for each query class. Keep related observations from the same source together when defining the split.

3. Copy the example configuration and edit the manifest location, column names, encoder, device, batch size, method, and output directory. Config paths resolve relative to the TOML file. The encoder must return a class token at position zero. The first run downloads the default model, or you can point to a compatible local checkpoint.

   ```sh
   cp configs/example.toml configs/local.toml
   python -m experiments.run configs/local.toml
   ```

Choose `nearest`, `prototype`, or `zip`. For Zip-Adapter, each reference votes for its class with weight exp(−β × (1 − cosine similarity)). The runner writes aggregate macro-F1 and sample counts to `metrics.json` in your configured output directory. For Slurm, activate the environment and run `sbatch jobs/retrieval.slurm configs/local.toml` from the repository root. Set device and scheduler resources for your hardware.
