# Drug-Interaction-Extraction

**Finding drug–drug interactions in biomedical text with fine-tuned PubMedBERT, BERT and BioM-ELECTRA.**

This project (Pharma-InteractX) reads sentences from drug labels and research abstracts, finds the drugs mentioned, and identifies which pairs interact and how. It fine-tunes three pre-trained language models (PubMedBERT, BERT-base and BioM-ELECTRA) on the DDI-2013 corpus, combines them in an ensemble, and uses the PharmKG knowledge graph to recover interactions the models miss.

*Team project by Haneen Alfauri, Lisa Liao and Alice Wang, Washington University in St. Louis (2024).*

## In plain words

Patients often take several drugs at once, and some combinations are dangerous. Information about these interactions is buried in thousands of drug labels and papers, and keeping databases up to date by hand is slow.

This project teaches language models to read a sentence such as *"Ascorbic acid may influence the intensity of action of bishydroxycoumarin"* and output: **ascorbic acid** and **bishydroxycoumarin** interact, and the interaction is an **effect**.

**Result:** the best model (PubMedBERT) finds interactions with **84% precision**, higher than the published BiLSTM-CRF reference model (72%) that uses the same framework, but it misses more interactions (63% vs. 69% recall). Overall F1 is 0.72 against 0.70 for the reference.

## Contents

- [Task](#task)
- [Method](#method)
- [Results](#results)
- [Error analysis](#error-analysis)
- [Running the notebook](#running-the-notebook)
- [Repository structure](#repository-structure)
- [Limitations and next steps](#limitations-and-next-steps)

## Task

**Data:** the [DDI-2013 corpus](https://doi.org/10.1016/j.jbi.2013.07.011) (Herrero-Zazo et al., 2013), with texts from DrugBank and MEDLINE abstracts annotated with:

- **4 entity types:** `drug`, `drug_n` (substances not approved for human use), `brand`, `group`
- **4 interaction types:** `mechanism` (pharmacokinetic), `effect` (pharmacodynamic), `advise` (a recommendation), `int` (interaction with no further detail)

<p align="center">
  <img src="docs/figures/entity_types.png" alt="Distribution of entity types per data split" width="420">
</p>

## Method

<p align="center">
  <img src="docs/figures/pipeline.png" alt="Pipeline overview" width="820">
</p>

Following the joint sequence-labelling framework of [Luo et al. (2020)](https://doi.org/10.1016/j.jbi.2020.103384), entity recognition and relation extraction are solved together as one token-classification problem:

1. **Tagging.** Every token gets a BIES tag that encodes the entity type and, if the entity takes part in an interaction, the interaction type and argument position. For example, `S-drug-EF-1` marks a single-token drug that is the first argument of an *effect* interaction.

   <p align="center">
     <img src="docs/figures/tagging_example.png" alt="Tagging example" width="820">
   </p>

2. **Fine-tuning.** Three pre-trained models are fine-tuned for token classification (30 epochs on a T4 GPU; the checkpoint with the lowest validation loss is kept):
   - [PubMedBERT](https://huggingface.co/microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext) (pre-trained on PubMed)
   - [BERT-base](https://huggingface.co/bert-base-uncased) (general English)
   - [BioM-ELECTRA-Large](https://huggingface.co/sultan/BioM-ELECTRA-Large-Discriminator) (biomedical)
3. **Ensemble.** Majority vote of the three models' tags, token by token.
4. **Relation extraction.** Interactions are read off the predicted tags with rules that pair head (`-1`) and tail (`-2`) entities.
5. **Knowledge-graph recovery.** Entity pairs the models tagged but did not link are looked up in the PharmKG-8k knowledge graph (Zheng et al., 2021). Known interactions found there are added back.

<p align="center">
  <img src="docs/figures/pubmedbert_training.png" alt="PubMedBERT training loss and validation F1" width="420">
</p>

## Results

Test-set results from the [project report](docs/Pharma-InteractX_report.pdf).

**Relation extraction** (the main task)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| **PubMedBERT + KG** | **0.838** | **0.629** | **0.718** |
| PubMedBERT | 0.838 | 0.628 | 0.718 |
| Ensemble + KG | 0.831 | 0.608 | 0.702 |
| BioM-ELECTRA + KG | 0.828 | 0.600 | 0.696 |
| BERT-base + KG | 0.731 | 0.581 | 0.647 |
| *Luo et al. (2020), BiLSTM-CRF* | *0.722* | *0.685* | *0.702* |

<p align="center">
  <img src="docs/figures/precision_recall.png" alt="Precision vs recall of each model" width="460">
</p>

The transformer models (blue) sit higher than the BiLSTM-CRF reference (grey): their predictions are more often correct, but they find fewer of the true interactions. Dotted lines show equal F1.

**Entity recognition** (supporting task, micro-averaged)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| **BioM-ELECTRA** | **0.78** | **0.77** | **0.77** |
| Ensemble | 0.76 | 0.77 | 0.76 |
| PubMedBERT | 0.74 | 0.75 | 0.75 |
| BERT-base | 0.67 | 0.69 | 0.68 |

**Takeaways**

- **Biomedical pre-training matters.** PubMedBERT and BioM-ELECTRA beat general-domain BERT by 5–9 F1 points on both tasks.
- **High precision, lower recall.** All three transformer models are more precise than the BiLSTM-CRF reference, but miss more interactions.
- **The ensemble did not help.** It was slightly worse than the best single model on both tasks.
- **The knowledge graph helped only marginally.** Only 21.4% of the test-set relations could be found in PharmKG-8k, which caps how many missed interactions it can recover.

## Error analysis

Using PubMedBERT + KG:

- The most common entity error is labelling a `drug_n` as a `drug`. `drug_n` is the rarest entity type and the most similar to `drug`.
- When the model links the right pair of drugs but gets the relation wrong, 59.7% of the time the interaction type is wrong, most often an *effect* classified as *mechanism*.
- The `int` type is rarely recovered in the evaluation runs. It is the least frequent interaction type and has the least specific wording.

## Running the notebook

[`notebooks/pharma_interactx.ipynb`](notebooks/pharma_interactx.ipynb) contains the full pipeline: data preparation, fine-tuning and evaluation of each model, the ensemble, and the knowledge-graph step. It is written for Google Colab with a GPU runtime.

1. Download the [DDI-2013 corpus](https://github.com/isegura/DDICorpus) (XML and brat annotations) and PharmKG-8k (Zheng et al., 2021), and put them in a Google Drive folder.
2. Open the notebook in Colab (**Runtime → Change runtime type → T4 GPU**) and set the paths in the configuration cell.
3. Run the data cells, then either train each model (several hours per model) or load saved checkpoints in the evaluation cells.

```bash
pip install -r requirements.txt
```

## Repository structure

```
Drug-Interaction-Extraction/
├── notebooks/
│   └── pharma_interactx.ipynb        # full pipeline (Colab)
├── docs/
│   ├── Pharma-InteractX_report.pdf   # project report with methods, results and analysis
│   └── figures/
└── requirements.txt
```

## Limitations and next steps

- **Large label space.** Encoding entity type, interaction type and argument position in one tag creates many rare classes. A model that predicts entities and relations in separate heads could learn them more easily.
- **Rule-based pairing.** Linking head and tail entities by proximity causes many missed interactions. A learned relation classifier on top of the predicted entities would likely raise recall.
- **Knowledge-graph coverage.** Using the full PharmKG, or graph embeddings instead of exact lookups, could recover more interactions.

## References

- Herrero-Zazo M. et al. (2013). The DDI corpus: an annotated corpus with pharmacological substances and drug–drug interactions. *J. Biomed. Inform.* 46(5):914–920. https://doi.org/10.1016/j.jbi.2013.07.011
- Devlin J., Chang M.-W., Lee K., Toutanova K. (2019). BERT: pre-training of deep bidirectional transformers for language understanding. *NAACL-HLT*, 4171–4186.
- Luo L. et al. (2020). A neural network-based joint learning approach for biomedical entity and relation extraction from biomedical literature. *J. Biomed. Inform.* 103:103384. https://doi.org/10.1016/j.jbi.2020.103384
- Gu Y. et al. (2021). Domain-specific language model pretraining for biomedical natural language processing. *ACM Transactions on Computing for Healthcare* 3(1):2. https://doi.org/10.1145/3458754
- Alrowili S. & Shanker V. (2021). BioM-Transformers: building large biomedical language models with BERT, ALBERT and ELECTRA. *Proceedings of the 20th Workshop on Biomedical Language Processing (BioNLP)*, 221–227. https://doi.org/10.18653/v1/2021.bionlp-1.24
- Zheng S. et al. (2021). PharmKG: a dedicated knowledge graph benchmark for biomedical data mining. *Briefings in Bioinformatics* 22(4):bbaa344. https://doi.org/10.1093/bib/bbaa344
- Weber L. et al. (2022). Chemical–protein relation extraction with ensembles of carefully tuned pretrained language models. *Database* 2022:baac098. https://doi.org/10.1093/database/baac098

The full reference list is in the [report](docs/Pharma-InteractX_report.pdf).

**Data licenses.** The [DDI-2013 corpus](https://github.com/isegura/DDICorpus) is released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (attribution, non-commercial use only); please cite Herrero-Zazo et al. (2013) when using it. PharmKG is described in Zheng et al. (2021). Neither dataset is included in this repository.
