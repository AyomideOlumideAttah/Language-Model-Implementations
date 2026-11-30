# Language Model Implementations

**From Statistical N-Grams to Modern Transformers: Exploring the Foundations of Language Generation.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AyomideOlumideAttah/Language-Model-Implementations/blob/main/language_model_implementations.ipynb)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E)
![Gradio](https://img.shields.io/badge/Gradio-FF7C00)

## Overview

How do language models decide what word comes next? How do sampling strategies influence generated text? What distinguishes traditional statistical language models from modern transformer-based architectures?

This project explores these questions through hands-on implementations, experimentation, and interactive visualization.

It combines n-gram language models implemented from scratch with pretrained transformer-based language models, providing an educational platform for understanding the principles behind natural language processing and text generation.

Rather than treating language models as black boxes, this project exposes their probability distributions, decoding strategies, and step-by-step generation processes.

## Key Features

- N-gram language models implemented from scratch.
- Configurable model orders, from unigrams to 5-grams.
- Linear interpolation as a smoothing strategy.
- Adjustable interpolation weights.
- Integration with pretrained GPT-2.
- Multiple text generation and sampling strategies.
- Temperature-controlled sampling.
- Real-time text generation.
- Interactive probability distribution visualization.
- Memory-efficient switching between n-gram orders.
- Experiments using synthetic corpora and English Wikipedia.
- An interactive Gradio language model playground.

## Language Models

| Model | Architecture | Implementation |
|---|---|---|
| `NGramModel` | Statistical | From scratch |
| `LIPNGramModel` | Statistical with linear interpolation | From scratch |
| `GPT2Model` | Transformer | Pretrained GPT-2 |

### N-Gram Language Models

The `NGramModel` class implements traditional statistical language modeling using word frequencies and conditional probability distributions extracted from a training corpus.

Supported model orders include:

- Unigram
- Bigram
- Trigram
- 4-gram
- 5-gram

Higher-order models incorporate more contextual information but are increasingly susceptible to data sparsity and unseen contexts.

Probability tables for lower orders are retained, allowing the interactive interface to switch between model orders without repeatedly training models.

### Linear Interpolation

The `LIPNGramModel` class extends the traditional n-gram model by combining probability estimates from different n-gram orders.

This approach allows lower-order distributions to contribute to predictions when higher-order contextual information is limited.

The interpolation weights can be adjusted interactively, allowing users to investigate how different model orders influence text generation.

The current implementation combines the three highest n-gram orders when sufficient context is available and the selected order is at least three.

### GPT-2

GPT-2 introduces transformer-based language modeling into the project using pretrained weights from Hugging Face.

Unlike traditional n-gram models, GPT-2 operates on subword tokens and uses contextual representations learned during pretraining.

Its integration provides an opportunity to explore the differences between statistical and neural approaches to language generation.

## Text Generation Strategies

The project supports several commonly used decoding strategies.

| Strategy | Description |
|---|---|
| Greedy decoding | Selects the most probable candidate. |
| Random sampling | Samples candidates according to their probabilities. |
| Top-k sampling | Restricts sampling to the k most probable candidates. |
| Top-p sampling | Restricts sampling to candidates covering a specified cumulative probability. |
| Temperature scaling | Adjusts the sharpness of the probability distribution. |

These strategies demonstrate how different decoding decisions can influence the coherence, diversity, and predictability of generated text.

## Interactive Language Model Playground

The project includes a Gradio-powered interface designed to illustrate the language generation process in real time.

Users can:

- Switch between statistical and transformer-based models.
- Select the desired n-gram order.
- Adjust linear interpolation weights.
- Enter custom starting prompts.
- Choose a sampling strategy.
- Configure temperature, top-k, and top-p.
- Control generation length and prediction speed.
- Observe text generation one word or token at a time.
- Visualize probability distributions.
- Inspect generation history and prediction statistics.
- Stop or reset generation.

### Understanding the Probability Visualizations

The interface distinguishes between two probability distributions:

**Model probability:** The normalized probability assigned to each candidate by the selected language model before decoding adjustments.

**Sampling probability:** The probability of actually selecting a candidate after applying temperature and the chosen sampling strategy.

Visualizing both distributions helps demonstrate the distinction between language modeling and decoding.

### Generation Process

Starting prompt → Language model → Probability distribution → Sampling strategy → Candidate selection → Updated text → Repeat

This process continues until the generation limit is reached, an end marker is selected, or no valid continuation is available.

## Getting Started

### Option 1: Google Colab (Recommended)

Google Colab provides the simplest way to run the project without configuring a local Python environment.

1. Open the notebook using the link below.

   [Launch the project in Google Colab](https://colab.research.google.com/github/AyomideOlumideAttah/Language-Model-Implementations/blob/main/language_model_implementations.ipynb)

2. For faster GPT-2 inference, optionally enable a GPU:

   **Runtime → Change runtime type → GPU**

3. Install the required dependencies if they are not already installed by the notebook:

   ```python
   %pip install -q numpy pandas nltk datasets torch transformers gradio plotly
   ```

4. Execute the notebook cells in sequential order to initialize the models, prepare the training corpora, and launch the interface.

5. Open the Gradio URL displayed after executing the interface cell.

Keep the Colab runtime active while using the application.

An internet connection is required to download the Wikipedia dataset and pretrained GPT-2 weights.

**Note:** Gradio links created using `share=True` are temporary and publicly accessible.

### Option 2: Local Installation

Python 3.10 or newer is recommended.

**Step 1: Clone the repository**

```bash
git clone https://github.com/AyomideOlumideAttah/Language-Model-Implementations.git

cd Language-Model-Implementations
```

**Step 2: Create a virtual environment**

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

**Step 3: Install the dependencies**

```bash
python -m pip install --upgrade pip

python -m pip install numpy pandas nltk datasets torch transformers gradio plotly notebook
```

**Step 4: Launch Jupyter Notebook**

```bash
jupyter notebook language_model_implementations.ipynb
```

Execute the notebook cells sequentially.

Colab-specific cells may require minor adjustments when running locally.

**Step 5: Launch the Gradio application**

Execute the interface section of the notebook.

For local-only access, change the Gradio launch configuration to:

```python
demo.launch(share=False)
```

Open the local URL displayed in the output.

## Datasets

### Synthetic Corpora

Small, manually constructed collections of sentences are used to demonstrate and validate foundational n-gram modeling concepts within controlled environments.

These corpora make it easier to understand vocabulary construction, conditional probabilities, and sampling behavior.

### English Wikipedia

A sample of English Wikipedia is used to experiment with more realistic natural language.

The dataset is accessed through Hugging Face Datasets using streaming, avoiding the need to download the entire Wikipedia corpus into memory.

NLTK is used for sentence tokenization.

Dataset: [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia)

### Pretrained GPT-2

The transformer-based model uses pretrained GPT-2 weights.

Model: [OpenAI GPT-2](https://huggingface.co/openai-community/gpt2)

## Suggested Experiments

The interactive interface can be used to investigate several important language modeling concepts.

### Experiment 1: Effect of N-Gram Order

Generate text using different n-gram orders and observe how increasing the amount of contextual information affects predictions, coherence, and unseen-context failures.

### Experiment 2: Effect of Linear Interpolation

Adjust interpolation weights to explore the relative contributions of higher- and lower-order language models.

### Experiment 3: Comparison of Sampling Strategies

Generate text from the same starting prompt using greedy decoding, random sampling, top-k sampling, and nucleus sampling.

Observe how the sampling distribution changes under each strategy.

### Experiment 4: Effect of Temperature

Compare generation at different temperature settings:

- Low temperature: more concentrated predictions.
- Temperature of 1: unchanged probability scaling.
- High temperature: more diverse predictions.

### Experiment 5: Statistical Models vs. Transformers

Compare text generated by n-gram models, interpolated n-gram models, and GPT-2.

Investigate differences in contextual understanding, diversity, vocabulary, and generation behavior.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical operations and probability distributions |
| NLTK | Sentence tokenization |
| Hugging Face Datasets | Dataset loading and streaming |
| Hugging Face Transformers | Pretrained transformer models |
| PyTorch | Neural language model inference |
| Gradio | Interactive web interface |
| Plotly | Probability distribution visualization |
| pandas | Generation history and tabular data |
| Google Colab | Notebook execution and GPU acceleration |

## Repository Structure

    Language-Model-Implementations/
    │
    ├── language_model_implementations.ipynb
    └── README.md

The notebook contains the language model implementations, corpus preparation, generation experiments, and interactive application.

## Limitations

- Unsmoothed n-gram models may fail to generate continuations for previously unseen contexts.
- Increasing the n-gram order can increase memory consumption and data sparsity.
- Linear interpolation may still produce incomplete probability mass when component distributions are unavailable. Normalization for sampling does not itself resolve every smoothing issue.
- Statistical models generate words, whereas GPT-2 generates subword tokens.
- Word-level and subword-level perplexity scores are not directly comparable.
- Neural language model inference may be slower on CPU-only environments.

These limitations provide opportunities to explore the practical challenges of language modeling.

## Future Improvements

- [ ] Comprehensive perplexity benchmarking.
- [ ] Prediction accuracy and vocabulary coverage evaluation.
- [ ] Memory and inference performance comparisons.
- [ ] Additional smoothing algorithms.
- [ ] More memory-efficient probability storage.
- [ ] GPT-2 fine-tuning experiments on Wikipedia.
- [ ] Integration of additional pretrained language models.
- [ ] Side-by-side model comparison.
- [ ] Visualization of individual interpolation contributions.
- [ ] Manual token selection and step-by-step generation.

## Educational Objectives

This project is designed to develop a deeper understanding of:

- Natural language processing.
- Statistical language modeling.
- Conditional probability distributions.
- N-gram models and smoothing techniques.
- Autoregressive text generation.
- Sampling and decoding algorithms.
- Transformer-based language models.
- Interactive machine learning visualization.

By combining foundational implementations with modern pretrained models, the project bridges the gap between classical NLP techniques and contemporary generative artificial intelligence.

## References

- [Speech and Language Processing — Daniel Jurafsky and James H. Martin](https://web.stanford.edu/~jurafsky/slp3/)
- [Language Models are Unsupervised Multitask Learners — GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Gradio Documentation](https://www.gradio.app/docs)

## Author

**Ayomide Olumide-Attah**

[GitHub Profile](https://github.com/AyomideOlumideAttah)

---

*Understanding language generation, one prediction at a time.*

If you find this project interesting or useful, consider giving the repository a star!
