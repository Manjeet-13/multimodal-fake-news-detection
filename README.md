# Multimodal fake news detection with Qwen2.5-VL

**Does a large vision-language model outperform a small classifier trained on image and text features?** On our Fakeddit subset, zero-shot Qwen trailed the baseline by 16.10 percentage points. After one epoch of QLoRA fine-tuning, it led by **3.92 points**, correctly classifying 39 more posts out of 994.

[Training notebook](qwen_qlora.ipynb) · [Baseline pipeline](src/train_baseline.py) · [Gradio app](app.py) · [Evaluation code](src/analytics.py)

## Results

All three models saw the same 994 test pairs. The test split contains 453 posts labelled fake and 541 labelled real.

| Model | Correct | Accuracy | Macro F1 | Recall on fake posts |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-VL-3B-Instruct, zero-shot | 680 | 68.41% | 0.6757 | 57.40% |
| CLIP ViT-B/16 + RoBERTa + MLP | 840 | 84.51% | 0.8429 | 79.91% |
| **Qwen2.5-VL-3B-Instruct + QLoRA** | **879** | **88.43%** | **0.8828** | **84.77%** |

![Three confusion matrices with true labels in rows and predictions in columns](confusion_matrices.png)

**Where did the gain come from?** The tuned model caught 22 more fake posts and classified 17 more real posts correctly. The two models disagreed on 137 posts. Qwen corrected 88 baseline mistakes but missed 49 examples the baseline got right. Both models missed 66 posts.

### Check the reported numbers

Run this from the repository root with Python 3. No packages, model downloads or GPU are needed for this step.

```bash
python verify_results.py
```

The [checker](verify_results.py) calculates the metrics from [aggregate counts](results.json) and cross-checks the paired outcomes. To regenerate predictions, follow the training steps below.

## How the models work

- **Feature fusion.** A frozen CLIP image encoder produces 512 features and RoBERTa produces 768 title features. A three-layer classifier learns from the combined vector. Validation macro F1 selects the checkpoint over 20 epochs.
- **Vision-language model.** Qwen receives an image and a post title. The classifier compares the next-token scores for `fake` and `real`. The notebook trains rank-16 adapters with 4-bit NF4 quantization for one epoch, using a learning rate of 0.0002. Only the answer tokens contribute to the training loss.

## Reproduce the experiment

### 1. Prepare the data and train the baseline

Use Python 3.12 in a virtual environment. Download the two-way multimodal splits from [Fakeddit](https://github.com/entitize/Fakeddit). Place `multimodal_train.tsv`, `multimodal_validate.tsv` and `multimodal_test_public.tsv` in `data/raw/`. Run the following from the repository root.

```bash
python -m pip install -r requirements_demo.txt
python -m src.prepare_data
python -m src.extract_features
python -m src.train_baseline
```

The preparation script downloads images from the URLs in the source tables. It samples with seed 42 and keeps successful downloads. Our run retained **7,810 train**, **961 validation** and **994 test** pairs. Image availability changes over time, so future runs may yield different splits and scores. Keep the same processed splits for every model in a comparison.

### 2. Fine-tune Qwen on a GPU

Open [qwen_qlora.ipynb](qwen_qlora.ipynb) in Kaggle with a CUDA GPU. Attach a private copy of the prepared `data/images/` and `data/processed/` folders under one dataset root. Set `D` in the notebook to that root and run the cells in order.

The notebook evaluates the base model before training, then writes the adapter folder and both prediction files to `/kaggle/working/`. Copy `preds_zeroshot.csv` and `preds_finetuned_test.csv` to the local repository root for comparison. Use predictions from the same test IDs as the local baseline.

### 3. Evaluate and explore

```bash
python -m src.evaluate
python app.py
```

Open [the local demo](http://127.0.0.1:7860) to inspect individual examples, compare errors and run batch predictions. The baseline uses your generated features and `baseline_best.pt`. For live Qwen inference, install `requirements_vlm.txt` on a GPU host, set `VLM_ADAPTER_PATH` to the trained `qwen_vl_lora/` directory and run [space_app.py](space_app.py). Connect the app to that trusted endpoint. Remote inference sends the submitted image and title to that host.

## Scope and limitations

The app predicts dataset labels from a title and an image. It cannot verify a claim against external evidence. A high score can reflect wording, image style or other dataset patterns. These numbers describe one run on a subset and do not establish performance on current news.

Raw posts, per-example predictions, model weights and local environments are excluded. Follow the original dataset and model terms when obtaining or sharing those resources.

**Project team** · Manjeet Kaur and Mahak, Bennett University

**Resources** · [Fakeddit paper](https://aclanthology.org/2020.lrec-1.755/) · [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) · [CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16) · [RoBERTa](https://huggingface.co/FacebookAI/roberta-base)
