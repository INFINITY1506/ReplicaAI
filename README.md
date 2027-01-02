# ReplicaAI · Phase 38

[Try the public demo](https://replicaai-lab-1506.onrender.com/) · Upload a text PDF or paste methods. Review the detected settings, run a supported experiment, export Python, verify the run and investigate discrepancies. The free service can take a minute to wake up.

## Explainable AI and prediction explanations

Open **Explainable AI lab**. Leave MNIST, seed 42, the first image and SHAP selected. Click **Hide top two**. Removing the top-center and bottom-center regions lowers the model's probability for 0 from 98.1% to 6.0% and changes the prediction to 9. **Restore image** brings the original back. Click any square on the heatmap to test another combination.

Use **Next mistake** to inspect a wrong prediction. Switch **Explain class** to the true class to see the evidence for that alternative. **Mask baseline** replaces hidden regions with black pixels or the mean training image. Changing this setting recomputes the selected explanation and leaves the saved benchmark unchanged. Orange indicates positive contributions, blue indicates negative contributions, and Grad-CAM only shows positive activation. Each heatmap uses its own color scale.

**Try your own image** accepts a PNG, JPEG or WebP up to 6 MB. Choose a tightly cropped digit or clothing item, ideally on a dark background. Images are resized to 18×18 grayscale in your browser. The lab runs the trained CNN and computes new explanations in the tab. These ten-class classifiers will still assign a class to unrelated images. The percentages are model probabilities and may be poorly calibrated.

**Save explanation** includes the selected image, class, mask, weights and attribution data in a JSON file. **Save full report** downloads the original 50-case evaluation for use with **Inspect a local report**. An imported report's counts, image predictions and attribution totals are checked in the browser. Python replay verifies the full experiment by retraining.

### Train a new model from a paper

Paste “Integrated Gradients on Fashion-MNIST with a mean image baseline, 32 integration steps, 3 epochs and seed 73.” Review the detected settings before exporting a Python script, job or notebook. New training uses an external CPU. The repository command line also accepts a text PDF or a methods passage using Python 3.12 and Node.

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-xai.txt
node deep_paper.cjs methods.txt --xai
node deep_paper.cjs methods.txt --xai --run
```

Choose MNIST or Fashion-MNIST, a single method or all four, 3, 6 or 12 epochs, a black or mean baseline, and 16, 32, 64, 128 or 256 midpoint steps for Integrated Gradients. The runner downloads and checks dataset hashes on first use. Use a fresh output directory. The standalone script embeds its job and takes no positional argument. Exact replay can depend on your CPU and software environment.

```sh
# Repository runner with an exported job
python xai_runner.py xai-job.json --output trained
python xai_runner.py trained/xai-job.json --replay trained
# From the extracted offline pilot bundle
python xai_runner.py MNIST-42/xai-job.json --data data --replay MNIST-42
```

### Attribution methods

The score being explained is one class logit, the network output before softmax. The target stays fixed when masking changes the winning class. These implementations use a common grid of nine 6×6 regions and a fixed reference image.

- **[SHAP](https://arxiv.org/abs/1705.07874)** computes exact Shapley values using all 512 combinations of visible regions. The nine contributions sum to the score difference from the reference.
- **[LIME](https://arxiv.org/abs/1602.04938)** fits all 512 binary masks with weighted ridge regression. It uses cosine distance from the full image, Gaussian width 0.25, slope penalty 0.1 and a free intercept. Weighted R² is an in-sample diagnostic.
- **[Grad-CAM](https://arxiv.org/abs/1610.02391)** averages gradients spatially for each of the 16 channels after the second ReLU. It applies ReLU to the weighted sum and aggregates the 9×9 map into the nine regions. The map itself does not depend on a baseline.
- **[Integrated Gradients](https://proceedings.mlr.press/v70/sundararajan17a.html)** integrates the gradient along a straight path from the reference to the image. The lab displays the 18×18 map and the difference between its sum and the actual logit change.

### What happened when we hid two regions?

Each pilot trains a two-layer CNN with 8 and 16 convolutional channels, average pooling and a linear head on 4,096 randomly sampled training images. We use six epochs of Adam at 0.003 with batches of 128. Across seeds 42, 5042 and 10042, mean accuracy on the first 100 test examples of each class was **83.77% for MNIST** and **71.73% for Fashion-MNIST**.

For each model we explain the first five test examples of every class, including mistakes. The same 50 examples per dataset appear in all three seeds. That gives 300 model–image pairs and 1,200 explanations. The pilots use black references and 64 integration steps. The table reports the mean decrease in the original predicted logit after hiding the two highest-ranked regions by signed score.

| Ranking | MNIST | Fashion-MNIST |
| --- | ---: | ---: |
| Random pair, exact mean | 1.099 | 1.048 |
| SHAP | 4.641 | 5.129 |
| LIME | 4.640 | 5.129 |
| Grad-CAM | 1.596 | 0.724 |
| Integrated Gradients | 4.626 | 5.129 |

Scores tied to nine decimal places share their rank. We average every valid mask at each removal count. Grad-CAM returned an all-zero map in 43 of 150 MNIST cases and 50 of 150 Fashion-MNIST cases. These contribute the random expectation. Its mean drop on Fashion-MNIST fell below random masking. This test measures dependence on a particular grid and replacement image. It favors methods that use those same perturbations and cannot establish causality or a universal method ranking.

## Domain adaptation and transfer learning

Open **Domain adaptation lab** to explore all six directions between MNIST, USPS and Optdigits. Choose a source → target pair, seed and method. The third dataset stays unseen during training. **Find a correction** and **Find a regression** compare predictions with a baseline that uses the same number of target labels. The browser runs the saved classifier on each selected image. You can also inspect label coverage, feature gaps and imported reports.

For a new run, paste “Unsupervised domain adaptation with DANN from USPS to MNIST for 6 epochs and seed 79.” Review the proposed direction, label count and defaults. Export the job, standalone Python or a notebook. New training runs on your CPU, independently of the recorded demo. The command line accepts a text passage or a text PDF. Use Python 3.12 and Node from the repository.

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-domain.txt
node deep_paper.cjs methods.txt --domain
node deep_paper.cjs methods.txt --domain --run
```

Choose 6, 12 or 24 source epochs. **Compare all** with zero target labels runs source only, DANN and CORAL. A budget of 20, 50, 100 or 200 adds the supervised methods. Every job includes source only. Each supervised transfer job also includes target only. The runner downloads and verifies pinned data files in `.domain-data` on first use. For an exported job, use the repository runner and a new output directory.

```sh
python domain_runner.py domain-job.json --output trained
python domain_runner.py trained/domain-job.json --replay trained
# From the extracted offline pilot bundle
python domain_runner.py USPS-MNIST-42/domain-job.json --data data --replay USPS-MNIST-42
```

The standalone export embeds its job and takes no positional argument. Load `domain-result.json` under **Inspect a local report**. Browser checks cover prediction counts and checkpoint structure. Python replay retrains and compares the complete report including weights. Exact numbers can vary across platforms.

### What the models see

All methods share a 64-unit ReLU classifier. Source training uses 2,048 randomly drawn labeled images, Adam at 0.003 and batches of 128. The recorded runs use 12 epochs. Source initialization and batch order match across the three zero-label methods.

- **Source only** never trains on target images.
- **[DANN](https://jmlr.org/papers/v17/15-239.html)** learns digit labels and trains a two-domain discriminator with a 32-unit hidden layer. A gradient reversal layer scales the reversed encoder gradient by 0.3 × tanh(5 × training progress).
- **[Deep CORAL](https://arxiv.org/abs/1607.01719)** adds ten times the squared Frobenius distance between sample covariance matrices divided by 4 × 64². Both adaptation methods use the same 2,048 unlabeled target images.
- **Target only**, **Frozen** and **Fine-tune** use the same first 50 randomly ordered target examples in each pilot. They train from scratch, update just the source classifier head, or update the entire source network, respectively. All three use 60 full-batch Adam updates at 0.003. The subset is unbalanced. At seed 10042 the 50 MNIST labels omit digit 2.

### Results across six shifts

Mean accuracy (%) across six ordered pairs and seeds 42, 5042 and 10042. Each model is evaluated after training on the first 50 test images per digit from each dataset. The 18 jobs yield 108 method results and 162,000 predictions, with shared controls and test images. These are small paired experiments. They do not establish performance on arbitrary domains or replicate the original papers' benchmark scores.

| Method | Target labels | Source | Target | Unseen |
| --- | ---: | ---: | ---: | ---: |
| Source only | 0 | 90.42 | 37.34 | 37.34 |
| DANN | 0 | 89.87 | 43.76 | 38.62 |
| CORAL | 0 | 90.86 | 41.27 | 38.24 |
| Target only | 50 | 33.21 | 72.38 | 33.21 |
| Frozen | 50 | 61.68 | 56.41 | 35.19 |
| Fine-tune | 50 | 59.16 | 71.91 | 36.71 |

DANN gained 6.41 percentage points over source only on the target and 1.28 on the unseen dataset. Fine-tuning beat target only on USPS → MNIST (65.07% versus 60.27%) and fell behind on MNIST → Optdigits (78.00% versus 86.33%). The reported CORAL loss and distance between feature means use source and target test features after training. Both depend on feature scale. Smaller gaps alone cannot demonstrate better classification.

The runner uses the original train/test splits of [MNIST](https://www.tensorflow.org/datasets/catalog/mnist), [USPS via LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#usps) and E. Alpaydin and C. Kaynak's [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) (UCI, 1998, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). It rescales intensities and resizes images to 16×16 using bilinear interpolation. Differences in size, style and padding remain part of the shift.

## Active learning and annotation efficiency

Open **Active learning lab** to compare seven strategies at the same annotation budget. Change the dataset, seed, batch size and accuracy target. Inspect a batch to see what the model predicted before asking for each label. **Find a surprise** locates a mistake and **Reveal label** shows the benchmark answer and the final model's prediction on that training image. The accuracy curve uses separate test images.

For a fresh experiment, paste methods such as “Query by committee on Fashion-MNIST with 25 initial labels, 10 queries per round, 5 rounds, committee size 5 and seed 67.” Review the proposal before exporting Python or a notebook. The public demo displays recorded runs. Training runs on your CPU. You can also use Python 3.12 and Node from this checkout.

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-active.txt
node deep_paper.cjs methods.txt --active
node deep_paper.cjs methods.txt --active --run
```

Jobs accept 10, 25, 50 or 100 initial labels, batches of 10, 25 or 50, 2, 5, 10 or 15 rounds and 3 or 5 committee members. Each strategy competes against random selection. To rerun a saved job and verify the full report, including queries and weights, use a new output folder and the same CPU environment. Numerical differences across platforms can change the acquisition order.

```sh
python active_runner.py active-job.json --output trained
python active_runner.py trained/active-job.json --replay trained
# From the extracted offline pilot bundle
python active_runner.py MNIST-25-42/active-job.json --data data --replay MNIST-25-42
```

### What gets selected

- **Uncertainty sampling** ranks images by highest entropy, smallest gap between the two leading probabilities (Margin), or lowest maximum probability (Least confidence).
- **Query by committee** ranks disagreement using Jensen–Shannon divergence between independently initialized classifiers trained on the same examples. The lab displays their votes. Only the primary model contributes to test accuracy.
- **Diversity** greedily picks the most distant image from the nearest selected example in normalized hidden features. Each new pick becomes a center immediately. **Hybrid** first shortlists the highest-entropy images, four times the batch size, then applies the same diversity rule.
- **Random** follows one shuffled order for each seed, so both batch sizes have identical selections at matching costs.

See the [active learning survey](https://www.cs.cmu.edu/~bsettles/pub/settles.activelearning.pdf) and [core-set approach](https://arxiv.org/abs/1708.00489) for background. These are small ReplicaAI experiments with a shared classifier.

### Recorded results

Each seed (42, 5042, 10042) draws a pool of 2,048 training images without replacement. The first 50 labels count toward the budget. Strategies see no hidden labels while choosing the entire next batch. A simulated annotator then returns the dataset labels at unit cost, with no repeats. Ten batches of 25 or five of 50 bring the total to 300. This measures label counts and excludes human time, annotation errors and extra committee compute.

At each budget the runner refits a 96-unit ReLU network on 14×14 average-pooled images for 60 full-batch Adam steps (learning rate 0.01, weight decay 0.0001). The primary initialization matches across strategies at equal cost. After collecting each trajectory, it evaluates all checkpoints on the first 100 test images per class. The 84 trajectories contain 714 evaluations and 21,000 queries beyond the seed sets. Images can recur across trajectories.

**Mean test accuracy at 300 labels (%)** across three seeds

| Strategy | MNIST · 25 | MNIST · 50 | Fashion-MNIST · 25 | Fashion-MNIST · 50 |
| --- | ---: | ---: | ---: | ---: |
| Random | 82.10 | 82.10 | 77.13 | 77.13 |
| Entropy | 84.67 | 83.83 | 77.63 | 75.93 |
| Margin | 86.10 | 85.93 | 79.90 | 78.97 |
| Least confidence | 86.83 | 85.47 | 77.90 | 77.20 |
| Committee | 86.03 | 84.23 | 75.53 | 76.00 |
| Diversity | 82.80 | 83.10 | 74.53 | 74.70 |
| Hybrid | 84.47 | 83.90 | 75.77 | 77.10 |

Margin led on mean accuracy over the budget in all four conditions, measured by trapezoidal area divided by the label interval. On Fashion-MNIST with batches of 25, its median first measured crossing of 75% was **150 labels versus 225 for random**, a 33% reduction in the medians. Accuracy can fall again. The lab counts only observed crossings and leaves unreached targets explicit. Results depend on this model, pool, seed and measurement schedule.

## Semi-supervised learning with limited labels

Open **Semi-supervised learning lab** in the [public demo](https://replicaai-lab-1506.onrender.com/). Select MNIST, seed 42, one recorded label per class, FixMatch and epoch 8. Set the audit threshold to 0.99. The number of accepted pseudo-labels drops from 970 to 434 and mistakes drop from 320 to 106. The audit recounts the original training predictions. To measure how a different cutoff changes learning, export a job with a new **Training threshold** and retrain.

### Experimental design

Each seed selects 4,096 unlabeled images without consulting their class labels, then draws balanced labeled subsets from the remaining training images. The one-example subset is contained in the ten-example subset, which is contained in the 100-example subset. Each method starts with identical parameters and sees the same labeled minibatches and weak augmentations for that seed and budget. The trainer receives only the pixels of the unlabeled pool. Separate evaluation code uses the withheld labels to audit decisions after training. The first 100 images of each class in the official test split are reserved for accuracy measurements. No test score selects a checkpoint.

Each CPU experiment uses a dense classifier with 128 ReLU units on average-pooled 14 × 14 grayscale images. Training uses Adam at 0.003 for eight epochs of 64 updates. Each update samples 32 labeled images with replacement. Each semi-supervised method also sees 64 unlabeled images per update, once per image per epoch. Weak views use intensity jitter, Gaussian noise and up to one pixel of translation. Strong views add more noise, up to two pixels of translation and a small erased patch.

- **Supervised** uses cross-entropy on weak views of the labeled set.
- [FixMatch](https://arxiv.org/abs/2001.07685) uses a weak view to assign a hard class to a strong view at confidence 0.95 or higher.
- [Mean Teacher](https://arxiv.org/abs/1703.01780) updates the teacher after each student step with exponential decay 0.99. The student matches the teacher’s class probabilities on independent weak views. The reported checkpoint is the teacher.
- **Pseudo-label** uses the confident prediction on the original image to train a weakly augmented copy.
- **Consistency** encourages agreement between two weak views, with gradients flowing through both predictions.

The two hard-label methods detach the target, mask low-confidence examples and average the remaining losses over the full unlabeled batch. Mean Teacher and Consistency use the mean squared Euclidean distance between class-probability vectors across all examples. The default unlabeled loss weight is 1.

### Results

Mean final test accuracy across seeds 42, 5042 and 10042. There are 18 configurations, 90 training runs and 720 epoch records.

| Dataset | Labels per class | Supervised | FixMatch | Mean Teacher | Pseudo-label | Consistency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | 1 | 39.17% | 36.70% | 38.47% | 25.47% | 31.20% |
| MNIST | 10 | 71.67% | 75.70% | 72.80% | 68.63% | 74.47% |
| MNIST | 100 | 86.10% | 86.73% | 86.57% | 86.33% | 87.67% |
| Fashion-MNIST | 1 | 48.73% | 45.83% | 51.20% | 41.93% | 49.27% |
| Fashion-MNIST | 10 | 69.13% | 69.60% | 70.70% | 68.40% | 69.27% |
| Fashion-MNIST | 100 | 73.73% | 73.27% | 74.90% | 73.40% | 73.63% |

With ten labels per class on MNIST, FixMatch gained 4.03 percentage points over supervised training. With one, it lost 2.47 points. Across the three seeds, only 1,662 of 3,335 accepted final-epoch pseudo-labels were correct with one label per class (49.84%). With ten labels per class, that fraction rose to 3,264 of 3,416 (95.55%). Confidence is a model score and does not guarantee accuracy.

The small labeled subsets produce substantial variation. On one-label MNIST, FixMatch ranged from 22.1% to 44.2%. These compact pilots on MNIST and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) evaluate the learning methods under a common protocol. They do not reproduce the original papers’ benchmark scores.

### Train and verify

Paste the following example into **Upload paper** or save it as `methods.txt`.

> FixMatch on Fashion-MNIST with 5 labeled examples per class, 4 epochs, threshold 0.9, unlabeled weight 0.5 and seed 67.

Review inferred settings and defaults. A total label count is divided across ten classes. The runner supports 1, 5, 10, 20, 50 or 100 labeled images per class. Browser controls for recorded comparisons are separate from the exported job. Run a fresh experiment on a Python 3.12 CPU environment.

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-semi.txt
node deep_paper.cjs methods.txt --semi
node deep_paper.cjs methods.txt --semi --run
```

Alternatively export the job, notebook or standalone Python file. The repository runner takes a job file. The standalone export embeds its job, so omit the positional argument. Missing datasets download to `.semi-data/` with SHA-256 checks.

```sh
python semi_runner.py semi-job.json --output trained
python semi_runner.py trained/semi-job.json --replay trained
```

Import `semi-result.json` to check counts and run final checkpoints on 100 unlabeled pool images in the browser. Gallery views are generated separately from training. The Python replay command retrains and checks all saved scores, decisions, gallery predictions and model weights. Exact replay can depend on CPU and library versions. In the offline pilot bundle use `python semi_runner.py MNIST-10-42/semi-job.json --data data --replay MNIST-10-42` after installing dependencies.

## Self-supervised learning and linear evaluation

Open **Self-supervised learning lab** in the [public demo](https://replicaai-lab-1506.onrender.com/). Select **MoCo**, choose **10** labels per class and switch between **Light** and **Strong** views. Try shifting or masking an image. Your browser runs the saved encoder and classifier again and finds the five closest representations among 119 other gallery images. The matching uses cosine similarity without labels. These interactive predictions leave the recorded benchmark scores unchanged.

### Experiment design

Each seed selects 8,192 images uniformly without replacement from the official training split before inspecting labels. The linear classifiers use a disjoint subset of the remaining training images. The smaller budget uses the first 10 of the 100 examples per class in the larger budget. All runs use the first 100 test images per class from the official test split. The same 1,000 test images recur across seeds.

Each 28 × 28 grayscale image is average-pooled to 14 × 14, truncated to bytes and scaled to [0, 1]. Two independent views use intensity scaling from 0.75 to 1.25, zero-padded translations and Gaussian noise. Light views shift up to one pixel per axis with noise standard deviation 0.03. Strong views shift up to two pixels, erase a patch up to 3 × 3 pixels and add noise with standard deviation 0.08.

The dense encoder has 128 and 64 units with batch normalization and ReLU activations. The projection head maps 64 features through 64 hidden units to 32 dimensions. Within each seed, the methods share initial encoder parameters, example order and augmentation draws. Each trains with Adam at 0.001 for eight epochs in batches of 128.

- [SimCLR](https://proceedings.mlr.press/v119/chen20j.html) uses symmetric NT-Xent with the other view as the positive and all other images’ views as negatives. The temperature is 0.2.
- [MoCo](https://arxiv.org/abs/1911.05722) uses an online query, a moving-average key encoder with momentum 0.99 and a first-in, first-out queue of 1,024 normalized keys. The initial queue contains random unit vectors. The temperature is 0.2.
- [BYOL](https://arxiv.org/abs/2006.07733) trains an online predictor against stop-gradient targets for the opposite view in both directions. The target momentum is 0.99. It uses no negatives.

The runner drops the pretraining heads, freezes each online encoder and folds batch normalization into the affine layers. It fits a ten-class linear classifier for each label budget with 120 full-batch Adam steps at 0.05, cross-entropy and a weight penalty of 0.001 times the squared norm. Feature standardization uses only the corresponding labeled subset. The random baseline uses the same initialization and linear protocol without pretraining.

### Linear probe results

Mean test accuracy across seeds 42, 5042 and 10042. Twelve configurations produced 36 pretrained encoders and 96 probe fits including repeated random controls. The random control is identical across augmentation strengths within a seed and dataset.

| Dataset | Views | Labels per class | Random | SimCLR | MoCo | BYOL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MNIST | Light | 10 | 54.63% | 71.17% | 74.53% | 69.03% |
| MNIST | Light | 100 | 72.37% | 83.50% | 84.77% | 81.27% |
| MNIST | Strong | 10 | 54.63% | 68.23% | 66.83% | 57.90% |
| MNIST | Strong | 100 | 72.37% | 82.23% | 81.23% | 73.73% |
| Fashion-MNIST | Light | 10 | 62.00% | 68.23% | 68.00% | 66.60% |
| Fashion-MNIST | Light | 100 | 74.60% | 77.77% | 77.67% | 75.77% |
| Fashion-MNIST | Strong | 10 | 62.00% | 67.13% | 65.87% | 64.23% |
| Fashion-MNIST | Strong | 100 | 74.60% | 76.07% | 76.40% | 74.83% |

Light augmentation had higher mean accuracy than strong augmentation in all 12 paired comparisons. With 10 labels per class on MNIST, light-view MoCo gained 19.90 percentage points over random features. These are small CPU experiments on MNIST and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist). They do not reproduce the original papers’ large-scale scores or establish a general ranking.

The lab also reports mean cosine similarity to a fixed strongly augmented test view and effective rank, the exponential entropy of the centered feature covariance spectrum. Inspect these together with linear accuracy. Features can be stable under augmentation while losing information about class differences.

### Run from a paper

Try this passage in **Upload paper** or save it as `methods.txt`.

> MoCo on Fashion-MNIST, light augmentation, 4 epochs, batch size 64, queue size 256, momentum 0.9, temperature 0.1, seed 67.

Review extracted settings and defaults against the paper. The parser handles a bounded set of methods and values. The demo runs inference locally on saved weights. Start new training in a Python 3.12 CPU environment.

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ssl.txt
node deep_paper.cjs methods.txt --ssl
node deep_paper.cjs methods.txt --ssl --run
```

The lab also exports a JSON job, a standalone script with an embedded job and a notebook. The repository runner takes a positional job argument. Omit it for the standalone version. The runner downloads missing data to `.ssl-data/` and verifies hashes before loading.

```sh
python ssl_runner.py ssl-job.json --output trained
python ssl_runner.py trained/ssl-job.json --replay trained
```

Import `ssl-result.json` under **Inspect a local report** to check the score arithmetic and gallery predictions. Python replay refits both classifiers from saved encoder weights and checks the test results. Exact numerical comparisons may depend on the CPU and installed libraries. Replay alone does not verify the pretraining history. To verify the training trajectory, rerun the original job in the same environment. In the pilot bundle, use `python ssl_runner.py MNIST-Light-42/ssl-job.json --data data --replay MNIST-Light-42` for offline replay after installing dependencies.

## Meta-learning and few-shot classification

Open **Meta-learning lab** in the [public demo](https://replicaai-lab-1506.onrender.com/). Choose a training domain and a recorded seed. Switch the test domain to see how the same weights adapt to new digit or clothing classes. Select step 0, then step 3. Under **Try the first episode**, switch from five support images per class to one and select **Find a mistake**. The browser adapts the saved weights on that task and classifies the queries locally. The comparison table uses the full recorded evaluation.

### Experimental design

These small CPU experiments test whether a learned initialization or representation helps rapid adaptation. Images are 14 × 14 grayscale inputs obtained by averaging 2 × 2 blocks, truncating to bytes and scaling by 255. All models use a dense 48-unit tanh encoder. The two gradient methods use a linear output layer. All methods start from matched random encoders.

- [MAML](https://proceedings.mlr.press/v70/finn17a.html) differentiates the query loss through all three support updates, including second derivatives. Adam updates the initial network at 0.002.
- [Reptile](https://arxiv.org/abs/1803.02999) moves the initialization 25% toward the mean of four adapted networks. It uses only support labels for training. Both gradient methods use full-support SGD at 0.3.
- [Prototypical Networks](https://arxiv.org/abs/1703.05175) average the support embeddings within each class. The logits are negative squared Euclidean distances divided by four. Adam trains the encoder on query loss at 0.002. Adaptation recomputes class means without gradient steps.

Each pilot trains on labels 0–4 from the training split of MNIST or [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist). The test tasks use only labels 5–9 from each official test split. Class order is randomized for each task. Support and queries are disjoint within each episode. Episodes can reuse images. For a given seed and domain, all methods share evaluation tasks, and one-shot uses the first support image per class from the paired five-shot task. No query labels enter test-time adaptation.

The 36 trained models cover both training domains, one and five shots, three methods and seeds 42, 5042 and 10042. Each model receives 400 outer updates of four tasks, then faces 100 five-way episodes per test domain with ten queries per class. Random SGD adapts the initial network directly. Random ProtoNet uses the initial encoder. These controls receive the same labeled support data.

### Results

Mean query accuracy across three seeds. Gradient methods are shown after three steps, matching the training horizon. ProtoNet uses one set of class means. Chance accuracy is 20%.

| Train → test | Shots | MAML | Reptile | ProtoNet | Random SGD | Random ProtoNet |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST → MNIST | 1 | 47.60% | 44.51% | 45.27% | 47.31% | 46.77% |
| MNIST → Fashion | 1 | 42.04% | 43.39% | 47.47% | 50.85% | 58.31% |
| Fashion → Fashion | 1 | 44.55% | 46.46% | 44.39% | 50.85% | 58.31% |
| Fashion → MNIST | 1 | 44.45% | 44.05% | 42.92% | 47.31% | 46.77% |
| MNIST → MNIST | 5 | 47.01% | 46.71% | 58.75% | 61.37% | 66.35% |
| MNIST → Fashion | 5 | 39.28% | 40.50% | 58.27% | 55.41% | 73.93% |
| Fashion → Fashion | 5 | 54.49% | 51.85% | 56.81% | 55.41% | 73.93% |
| Fashion → MNIST | 5 | 61.05% | 62.59% | 56.36% | 61.37% | 66.35% |

On five-shot Fashion → MNIST, Reptile improved from 20.52% before adaptation to 62.59% after three steps. Random SGD reached 61.37%. Random ProtoNet reached 66.35%. The pilots show rapid adaptation but no consistent advantage from meta-training. Only five classes are available for training, so five-way training episodes vary examples and label assignments while sharing the same class set. Differences in difficulty also affect the transfer gap. The pilots use a compact protocol and do not replicate the original papers’ benchmark scores.

### Train, export and replay

Try this passage in **Upload paper** or save it as `methods.txt`.

> MAML trained on Fashion-MNIST and evaluated on MNIST, 3-way 1-shot, 100 outer updates, 5 inner steps, 20 test episodes, seed 67.

The parser recognizes a bounded set of settings. Check inferred values and defaults against the paper. Jobs support 2, 3 or 5 ways and 1 or 5 shots. Both test domains are always evaluated. Full training runs outside the public service with Python 3.12 on CPU.

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-meta.txt
node deep_paper.cjs methods.txt --meta
node deep_paper.cjs methods.txt --meta --run
```

Alternatively, export a job, standalone Python script or notebook. The repository runner takes a JSON job. The exported script embeds it, so omit the positional job argument. Missing datasets download to `.meta-data/` and are checked against pinned SHA-256 hashes.

```sh
python meta_runner.py meta-job.json --output trained
python meta_runner.py trained/meta-job.json --replay trained
```

The result JSON contains model weights, per-episode hit counts, adaptation curves and the first task’s images and predictions. Import it under **Inspect a local report** for structural and arithmetic checks. Python replay reconstructs all test episodes and checks predictions and scores against the saved weights. Replay does not authenticate training history. In the offline pilot bundle, use `python meta_runner.py MNIST-5-42/meta-job.json --data data --replay MNIST-5-42` after installing dependencies.

## Federated learning, privacy and communication

Open **Federated learning lab** in the [public demo](https://replicaai-lab-1506.onrender.com/). Select **Ring · INT8** and **Lowest scoring peer** to inspect the training labels of a peer and its two neighbors. Switch between IID and Non-IID distributions, move through communication rounds or inspect the Gaussian run to see its cumulative privacy estimate.

### Experiment design

The lab simulates independent clients in one CPU process. Each pilot uses 100 clients, 12 synchronous rounds and three local epochs per round. All clients participate. Each receives 100 training images drawn without replacement from a class-balanced subset of 10,000. For each seed, both partitions use the same images. The IID control gives every client ten images of each class. Non-IID assigns two labels per client with 50 images each. This tests label skew with equal sizes. There are no dropouts or network delays.

The model is a zero-initialized ten-way linear classifier on 14 × 14 average-pooled grayscale images, with 1,970 parameters including biases. Local SGD uses a batch size of 25 and learning rate 0.18. All methods evaluate on the same 1,000 public test images per dataset, 100 per label. The runner verifies file hashes for MNIST and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) before use.

- [FedAvg](https://proceedings.mlr.press/v54/mcmahan17a.html) broadcasts the current global model and averages updates. Equal-sized partitions give every client the same weight.
- [FedProx](https://arxiv.org/abs/1812.06127) adds a quadratic penalty on changes from the received weights with μ = 0.5.
- **Ring** implements [decentralized SGD](https://arxiv.org/abs/1705.09056) with local epochs followed by simultaneous neighbor exchange. Each peer averages its local model with its left and right neighbors. The reported accuracy is the mean across the 100 peer models. Server methods report one global model.

### Results and communication

Each entry is the mean final accuracy over seeds 42, 5042 and 10042. The 96 runs comprise eight configurations for each dataset, layout and seed. The same test cases recur across seeds.

| Configuration | MNIST IID | MNIST Non-IID | Fashion IID | Fashion Non-IID |
| --- | ---: | ---: | ---: | ---: |
| FedAvg FP32 | 83.97% | 81.97% | 74.23% | 72.77% |
| FedAvg INT8 | 83.97% | 81.97% | 74.20% | 72.73% |
| FedProx FP32 | 82.03% | 81.20% | 72.70% | 71.73% |
| FedProx INT8 | 82.00% | 81.13% | 72.77% | 71.67% |
| Ring FP32 | 81.81% | 40.12% | 73.35% | 35.38% |
| Ring INT8 | 81.80% | 40.12% | 73.35% | 35.38% |
| FedAvg FP32, clip only | 83.93% | 79.43% | 74.20% | 71.10% |
| FedAvg FP32, Gaussian DP | 76.23% | 55.30% | 69.63% | 56.53% |

The runner serializes and decodes actual model messages. A float32 vector takes 7,880 bytes. Symmetric INT8 rounding takes 1,970 bytes plus one four-byte scale per vector. Central methods encode both downloads and uploads. Ring peers send their model twice and keep a full-precision local copy. Across 2,400 messages per run, traffic fell from 18,912,000 to 4,737,600 bytes, a 74.95% saving. Counts exclude transport overhead, setup and retries. The pilots measure payload size and accuracy. They do not measure wall-clock speedups or establish performance on physical client networks.

### Differential privacy scope

The **Gaussian DP** option models a trusted server releasing [client-level noisy aggregates](https://arxiv.org/abs/1710.06963). The server can see individual updates. The analysis covers replacement of one client’s data in a fixed, public arrangement of equal-sized clients, with public test data. It excludes private preprocessing, changes to the partition, local privacy and protection against an untrusted server. Client label counts here are part of the public benchmark design.

The server clips each decoded update to L2 norm C. The mean has replacement sensitivity at most 2C/N. Each round adds independent Gaussian noise with standard deviation 2Cσ/N per coordinate. For T rounds, [zCDP composition and conversion](https://arxiv.org/abs/1605.02065) give ρ = T/(2σ²) and ε = ρ + 2√(ρ log(1/δ)). The pilot uses C = 1, σ = 3 and δ = 0.00001, giving an upper bound of 6.21 after 12 rounds for one Gaussian run under the idealized mechanism. Noise uses fresh OS randomness independent of the training seed. No noise draws or raw client updates are saved.

**Compare all includes unprotected models.** The single-run bound does not cover the comparison bundle. Repeated private releases require composition. Clipping alone has no DP guarantee. This floating-point research simulator is intended for the two public datasets. Sensitive deployments would require an audited privacy implementation and a separate trust and data-flow review.

### Train and verify

Paste “FedProx on non-IID Fashion-MNIST with 50 clients, 5 communication rounds, 3 local epochs, μ = 0.5, INT8, seed 67” into **Upload paper**. Review inferred settings. Export a JSON job, Python script, notebook or dependency list. The public lab shows recorded runs. Fresh training uses a separate Python 3.12 CPU environment.

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-federated.txt
python federated_runner.py federated-job.json --output trained
python federated_runner.py trained/federated-job.json --replay trained
```

The standalone script embeds its job, so omit the positional JSON argument. From the repository, `node deep_paper.cjs methods.txt --federated` previews a job. Add `--run` to execute it. Supported configurations include 20, 50 or 100 clients. The runner downloads missing files to `.federated-data/`. With dependencies installed, use the pilot bundle’s verified files to replay one comparison offline.

```sh
python federated_runner.py MNIST-Non-IID-42/federated-job.json --data data --replay MNIST-Non-IID-42
```

**Verify a local federated report** checks label counts, model and class totals, byte counts and the privacy calculation in `federated-result.json`. These consistency checks cannot authenticate a model or its noise. Python replay scores each saved central release and reruns the peer trajectory against saved final weights. All 84 deterministic runs matched local retraining. Saved releases from the 12 Gaussian runs reproduced their recorded test scores. Fresh Gaussian runs vary.

## Continual learning and lifelong adaptation

Open **Continual learning lab** in the [public demo](https://replicaai-lab-1506.onrender.com/). Select **Sequential** and **Largest drop** to see when a task was forgotten. Switch to **Replay** to compare retention. **First pass** shows the result after all five tasks were introduced. **Final stage** compares two revisit orders. Select any colored cell to inspect individual prediction changes.

### Two MNIST streams

- **Split MNIST** introduces digit pairs 0/1, 2/3, 4/5, 6/7 and 8/9. All ten logits are available at test time.
- **Permuted MNIST** starts with unmodified images, then uses four fixed pixel permutations. Every task has all ten digits.
- Each stage trains on 1,000 fresh, class-balanced images for three epochs. Each task has 100 separate validation images and 200 test images. The runner partitions the original training split before transforming images. Validation images are excluded from training, replay and Fisher estimation. Test images come from the official test split. The same held-out images are evaluated repeatedly.
- **Weakest first** selects the lowest validation accuracy among tasks still due in each revisit cycle. It recalculates the order after each stage and breaks ties by original task order. **Cyclic** follows the initial order. Both schedules start with the same five training stages. Each method chooses its own adaptive schedule.

### Methods and measurements

The shared network has two hidden layers of 96 units and a ten-class output. Each stage uses a fresh Adam optimizer with learning rate 0.002 and batches of 50 new images. The training runner implements five methods.

| Method | How it handles new tasks | Task identity at test time |
| --- | --- | --- |
| Sequential | Fine-tune all weights on the current stage | No |
| [Experience replay](https://arxiv.org/abs/1902.10486) | Sample an equal number of previous examples from a 256-image reservoir, updated once per stage | No |
| [Elastic weight consolidation](https://arxiv.org/abs/1612.00796) (EWC) | Use 128 per-example gradients per stage for diagonal empirical Fisher estimates. Accumulate quadratic penalties with a precision-weighted center and λ = 1,000 | No |
| Multi-head | Share feature layers and train one ten-class head per task | Yes |
| [Progressive networks](https://arxiv.org/abs/1606.04671) | Add one column per task with lateral projections from earlier frozen features. On revisits, train only the selected readout | Yes |

Accuracy is the mean across tasks seen so far. For each previously learned task, forgetting is the positive part of the best earlier accuracy minus current accuracy. Backward transfer is current accuracy minus accuracy just after the first visit. The lab averages those changes in percentage points (pp). At stage five they cover the first four tasks. After a revisit they cover all five. The report stores fractions and one prediction per test example.

### Recorded results

These are three-seed means (42, 5042, 10042) from 60 CPU runs across two streams, five methods and two schedules. The first pass measures retention before revisits. The final columns show mean accuracy after a second pass with new examples.

| Stream | Method | First accuracy | First forgetting | Weakest first | Cyclic |
| --- | --- | ---: | ---: | ---: | ---: |
| Split | Sequential | 14.90% | 96.46 pp | 18.33% | 18.33% |
| Split | Replay | 78.10% | 18.83 pp | 86.80% | 84.03% |
| Split | EWC | 18.57% | 97.08 pp | 25.13% | 26.07% |
| Split | Multi-head | 93.07% | 6.38 pp | 96.93% | 97.70% |
| Split | Progressive | 97.47% | 0.00 pp | 97.97% | 98.00% |
| Permuted | Sequential | 70.20% | 15.46 pp | 78.43% | 75.53% |
| Permuted | Replay | 77.00% | 6.83 pp | 80.90% | 80.30% |
| Permuted | EWC | 73.40% | 2.42 pp | 74.37% | 74.83% |
| Permuted | Multi-head | 70.03% | 20.20 pp | 81.10% | 81.30% |
| Permuted | Progressive | 82.97% | 0.00 pp | 85.40% | 85.20% |

Replay retained more of the earlier digit pairs than EWC in this configuration. EWC lost fewer points on the pixel permutations. Progressive networks preserve earlier predictions by construction during the first pass. They grow from 85,642 to 520,370 parameters and need a task ID. Replay processes extra examples. These [different evaluation conditions](https://arxiv.org/abs/1904.07734), small subsets and limited seeds constrain comparisons. The experiments use adapted protocols and do not establish results on unlimited streams or reproduce the papers' original benchmark scores.

### Run, pause and resume

Try “Experience replay on Split MNIST with a 128-example buffer, 1,000 images per task, 3 epochs, 2 cycles, seed 17” in **Upload paper**. Review the detected method and any defaults. Export a job, Python script or notebook. The public service checks and displays recorded results. Fresh CPU training uses a separate Python 3.12 environment.

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-continual.txt
python continual_runner.py continual-job.json --stop-after 4 --output partial
python continual_runner.py continual-job.json --resume partial --output finished
python continual_runner.py continual-job.json --replay finished
```

Omit the positional job file when using the standalone export. From the repository, `node deep_paper.cjs methods.txt --continual` previews a job and `--run` saves and executes it. Each cycle contains five stages. Set `--cycles 3` when resuming a two-cycle run to extend it. Other settings must match the checkpoint. Choose a new output directory for every training run.

The runner downloads missing MNIST files from the OSSCI mirror and verifies SHA-256 hashes. The pilot bundle includes the dataset in `mnist/`. With dependencies installed, run these commands from the extracted bundle to verify the five Split-42 checkpoints offline and continue for one more cycle.

```sh
python continual_runner.py Split-42/continual-job.json --data mnist --replay Split-42
python continual_runner.py Split-42/continual-job.json --data mnist --resume Split-42 --cycles 3 --output extended
```

The NPZ checkpoints include model weights and any replay examples or EWC statistics. **Verify a local continual learning report** recomputes test scores from predictions and checks the schedule against the reported validation counts. This establishes internal consistency only. Python replay checks final predictions against the weights. All saved pilots matched on local CPU replay and after resuming from stage four.

## Multi-agent reinforcement learning

Open **Multi-agent lab** in the [public demo](https://replicaai-lab-1506.onrender.com/). Select an experiment and a training seed. Play a recorded episode, scrub to any step or jump to a missed finish or loss. The two experiments use the [PettingZoo Parallel API](https://pettingzoo.farama.org/api/parallel/) for simultaneous actions. Nine CPU pilots cover three configurations and seeds 42, 5042 and 10042. Each pilot trained for 4,096 episodes of 12 steps.

### Cooperative learning and role allocation

**Twin Beacons** is a custom 15-cell environment. Two agents move left, stay or move right. Each observes its position, distances to beacons at cells 2 and 12, relative teammate position and time. They share a network without player IDs or assigned goals. Each covered beacon earns 0.5, joint coverage earns another 1 and overlap costs 0.5. The shared reward also subtracts one tenth of the minimum total distance to separate beacons.

Each seed uses the same 24 held-out starts. Training excludes those pairs in either order. Twelve starts place both agents on the same side of the center. Evaluation uses greedy actions with the trained network. **Hidden** replaces relative position with zero at every step. This also signals overlap, so a drop shows sensitivity to the input and cannot establish that the agents communicate.

| Policy | Reached both at least once | Both at step 12 | Both at step 12 from same side | Mean team return |
| --- | --- | --- | --- | --- |
| Uniform random | 8/72 | 1/72 | 0/36 | −6.68 |
| MAPPO | 71/72 | 36/72 | 19/36 | 8.38 |
| QMIX | 70/72 | 70/72 | 34/36 | 14.08 |
| MAPPO with teammate hidden | 9/72 | 0/72 | 0/36 | −8.00 |
| QMIX with teammate hidden | 10/72 | 0/72 | 0/36 | −7.78 |

In every successful learned finish the agent starting farther left took the left beacon. Reward shaping favors short paths. The observed allocation is specific to this geometry. MAPPO often reached both targets and moved off them, which explains the gap between first coverage and the final score. The uniform baseline uses the same samples for both methods and is counted once.

### Competitive play and transfer

MAPPO trains in [PettingZoo Rock Paper Scissors](https://pettingzoo.farama.org/environments/classic/rps/) with equal numbers of matches against Repeat, Cycle, Mirror and itself. The actor sees its previous move and the two most recent opponent moves. The centralized critic also sees both histories and the opponent type. Only actions taken by the learned policy enter the gradient update. Evaluation samples the policy for 24 matches per opponent per seed. Each win adds one point and each loss subtracts one.

| Opponent | Training exposure | Wins | Draws | Losses | Net points |
| --- | --- | --- | --- | --- | --- |
| Repeat | Seen | 766 | 25 | 73 | +693 |
| Cycle | Seen | 704 | 127 | 33 | +671 |
| Mirror | Seen | 576 | 225 | 63 | +513 |
| Self-play | Seen | 4 | 854 | 6 | −2 |
| Reverse | Held out | 25 | 532 | 307 | −282 |
| Uniform random | Held out | 316 | 266 | 282 | +34 |

The model exploited the familiar cycle but struggled when its direction reversed. Self-play produced mostly draws. These are small simulations with repeated starts and correlated rounds. They provide no general ranking of the two algorithms or evidence of a game-theoretic equilibrium.

### Training and reproduction

The runner contains compact PyTorch implementations of [MAPPO](https://arxiv.org/abs/2103.01955) and [QMIX](https://proceedings.mlr.press/v80/rashid18a.html). Both use two 64-unit hidden layers, a discount of 0.96 and batches of 32 episodes. MAPPO uses a shared actor, a centralized critic, generalized advantage estimation with λ = 0.95, five epochs and a 0.2 clipping threshold. QMIX uses shared local action values, a state-conditioned monotonic mixer, epsilon-greedy exploration, replay, double Q-learning and target networks. The competitive extension uses MAPPO only. These are adapted protocols with different optimization budgets. Original paper benchmark scores remain untested.

Paste “We trained QMIX on Twin Beacons for 4,096 episodes with seed 42” into **Upload paper** or use “MAPPO on PettingZoo rps_v2 for 1024 episodes with seed 67.” Review the inferred settings and defaults. Export a job, standalone Python script, notebook or dependency list. The free demo replays recorded pilots and checks local reports. Training runs in a separate Python 3.12 environment on CPU.

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-marl.txt
python marl_runner.py marl-job.json --output trained
python marl_runner.py trained/marl-job.json --replay trained --output replay
```

The standalone exported script embeds its job, so omit the positional JSON argument. From the repository, `node deep_paper.cjs methods.txt --marl` previews the job and `--run` saves and executes it. Choose 32 episodes for a setup check or 1024, 4096 or 8192 for training. Use a new output folder each time. From the extracted pilot bundle, replay one of the included policies with the following command.

```sh
python marl_runner.py QMIX-Twin-42/marl-job.json --replay QMIX-Twin-42 --output replay-qmix
```

Training saves local and central network weights as numeric NPZ files, the configuration, training history and evaluation trajectories. **Check a local multi-agent report** validates the recorded moves, recomputes simulator rewards and checks aggregate scores in `marl-result.json`. It cannot authenticate who produced the data. Replay uses the policy weights to regenerate the trajectories. All nine local CPU checkpoint replays matched the saved reports.

## World models and simulation planning

Open **World model lab** in the [public demo](https://replicaai-lab-1506.onrender.com/). Choose a task, training seed and held-out scene. Play the simulator alongside the forecast, then change the actions after the first two frames. **Planning decisions** shows the learned actor and the planner side by side. Use **Next planner miss** to inspect failures.

### What the experiment reproduces

ReplicaAI runs the [DreamerV3 agent](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3/agent.py) with reduced network sizes on CPU. This tests the [paper's learning approach](https://arxiv.org/abs/2301.04104) on two custom 8 × 8 RGB simulators. The planner is a ReplicaAI extension. These results cover those simulators only.

- **Catch** drops a ball straight down. **Bounce** adds horizontal motion with reflections. The paddle moves left, stays still or moves right. Each of seven moves costs the horizontal distance divided by seven. The final move adds +1 for a catch or −1 for a miss.
- **Learning** starts with 512 random episodes. Every 100 updates before the last, the actor collects 64 episodes with 15% uniform exploration. Each pilot used 2,368 episodes and 3,000 updates with batches of 16 episodes. The agent sees pixels and actions. Its recurrent state has 128 deterministic units and 12 categorical variables with eight classes each. The actor and critic learn from five-step imagined trajectories.
- **Planning** scores every sequence up to the chosen horizon of one to three moves, shortened near the end. Each score averages eight latent rollouts using predicted rewards, continuation and value. The planner executes the first move and observes the next frame before planning again. It has no access to future simulator states.
- **Video** uses two observed frames followed by six predicted frames conditioned on actions alone. Each scene has four continuations with mixed, left, stationary and right actions. Predictions average eight samples. The lab compares pixel mean squared error (MSE) on RGB values scaled to [0, 1] against repeating the last observed frame. Sparse backgrounds make these errors easier to minimize than in natural video.

### Recorded pilots

Each task has 16 held-out starts shared across training seeds 42, 5042 and 10042. Each policy was evaluated on the same starts. The 48 trials per task reuse scenes across seeds. The two tasks provide 384 video clips in total.

| Task | Random catches | Actor catches | Planner catches | Mean return, actor → planner | Frame +6 MSE, model / repeated frame |
| --- | --- | --- | --- | --- | --- |
| Catch | 8/48 | 44/48 | 46/48 | 0.009 → 0.259 | 0.001426 / 0.022602 |
| Bounce | 6/48 | 37/48 | 45/48 | −0.610 → −0.259 | 0.002325 / 0.022113 |

### Run or replay

Paste methods such as “DreamerV3 on Bounce with 3,000 gradient updates, seed 42 and planning horizon 3” into **Upload paper**, review the extracted configuration and export Python or a notebook. The public server serves recorded runs. Fresh training runs on your machine or notebook runtime. Use a dedicated Python 3.12 environment for the following commands.

```sh
python -m pip install -r requirements-world.txt
python world_runner.py world-job.json --output trained
python world_runner.py trained/world-job.json --replay trained --output replay
```

The exported standalone script embeds the job, so omit the positional JSON argument for that script. From the repository, `node deep_paper.cjs methods.txt --world` previews a job and `--run` saves and executes it with the active Python environment. Valid update counts are 50 (smoke test), 1000, 3000 and 6000. Use a new output directory for every run.

The runner fetches a [pinned upstream archive](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c) and checks the selected files before import. With the pilot bundle and dependencies installed, replay an included checkpoint offline from the bundle root.

```sh
python world_runner.py Bounce-42/world-job.json --source dreamer29.zip --replay Bounce-42 --output replay-bounce
```

Training saves inference weights, episode starts and actions, sampled losses, configuration and a JSON report. The browser checks the simulator traces, action choices against reported plan scores and aggregate metrics in `world-result.json`. These checks establish internal consistency. Replay with the weights to check model outputs. All six pilots reproduced their recorded evaluation rows on a second local CPU environment.

## Vision-language-action models

Open **VLA lab** in the [public demo](https://replicaai-lab-1506.onrender.com/) to compare red and blue commands on the same Fetch reset or inspect OpenVLA camera frames, token IDs and actions. **Next miss** jumps to a failed trial. The browser checks local JSON reports and exports jobs, Python, dependencies and notebooks. Fresh inference and training run outside Render. All experiments use simulation only.

### OpenVLA on LIBERO-Spatial

We ran the [OpenVLA 7B spatial checkpoint](https://huggingface.co/openvla/openvla-7b-finetuned-libero-spatial/tree/962318cec55ac10993ff0f5f43eda9a270b4c873) on one task, picking up the black bowl between the plate and the ramekin and putting it on the plate. With seed 42, the first five initial states produced **3 successes out of 5**. This is a small single-task pilot. It cannot estimate performance across the suite.

| LIBERO initial state | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Result | Miss | Success | Miss | Success | Success |
| Policy actions | 220 | 99 | 220 | 76 | 66 |

The runner follows the [OpenVLA evaluation protocol](https://github.com/openvla/openvla/blob/main/experiments/robot/libero/run_libero_eval.py) with these implementation choices.

- A frozen DINOv2 and SigLIP image encoder, GELU projector and Llama decoder. Linear layers in the language backbone use NF4. Other parameters use BF16. Pinned Safetensors, tokenizer and configurations are checked against SHA-256 digests. No remote Python model code runs.
- Each trial settles for ten steps, then the policy sees a rotated 256-pixel agent view, resized to 224 pixels with a 90% area center crop, plus the benchmark instruction. Each action uses seven greedy tokens, spatial normalization and the LIBERO gripper convention. LIBERO evaluates task success after each action. The limit is 220 policy actions.
- This implementation uses Pillow and PyTorch for preprocessing, the hf-libero simulator package and a quantized decoder. Differences from the reference implementation, numerical precision, lighting and drivers may change outcomes. Replaying the saved actions on the original machine reproduced the five outcomes and all 681 steps within a 10 micrometer tolerance on end-effector position. Replay checks simulator consistency. It cannot establish model provenance.
- The recorded GPU run used an RTX 5080. All five per-state records were saved before Windows blocked temporary DLL cleanup. We combined those records, corrected the Windows library path and independently replayed them. The runner adapts a disposable copy of robosuite on Windows.

### Language-guided diffusion on Fetch

We adapted [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) to a controlled two-color placement task with FetchPickAndPlace-v4 dynamics. The red and blue pads have randomized positions. The two commands share simulator state, image and sampling noise. Only the target color changes. Each of three separately trained models used 192 scripted demonstrations on 96 paired training scenes and 16 held-out paired scenes. Training reset seeds start at 42, 5042 and 10042. Evaluation starts 3000 seeds later for each run.

| Inputs | Successful commands | Both commands on the same scene | Mean final gap |
| --- | ---: | ---: | ---: |
| Camera features and color word | 94/96 | 46/48 | 1.69 cm |
| Color token replaced with the mean | 6/96 | 0/48 | 11.15 cm |
| Image features replaced with table center | 0/96 | 0/48 | 21.67 cm |

Success requires a lift above 48 cm, both fingers open more than 2.5 cm at the final step, and a final distance strictly below 5 cm from the requested pad center. The guided policy placed the block on the other pad zero times. Reloading the saved weights reproduced actions and trajectories in all 288 trials on the original machine. The masked controls are diagnostic interventions. They do not measure general language understanding. Fetch and LIBERO have different tasks and success criteria, so the scores should be interpreted separately.

- A calibrated overhead RGB view at reset provides the green block and two pad centroids. The camera hides the arm for localization. The oblique replay camera shows the arm. Commands use a controlled red or blue vocabulary. The policy receives relative image-derived coordinates, gripper position and finger widths, time and an eight-phase clock. The demonstrator uses privileged simulation state. The policy never reads the desired goal or the live block coordinates.
- A three-hidden-layer SiLU network predicts clean eight-action windows under a cosine noise schedule. Training uses AdamW for 60 epochs with learning rate 0.002 decaying to 0.00015. Batches contain at most 256 examples with at least 36 updates per epoch. At test time 12 deterministic denoising steps start from Gaussian noise. The policy executes two actions before replanning. The runs save training pairs and images as NPZ, weights as Safetensors, and traces as JSON.

### Run a supported methods section

Select **Upload paper**, choose a text PDF or paste methods, then **Prepare VLA run**. Review any defaults. The parser recognizes named methods and parameters for these two protocols. It cannot infer arbitrary architectures or unlisted benchmarks. To try the CLI, save either example as methods.txt.

- `OpenVLA on LIBERO-Spatial task 0 with 5 episodes, seed 42.`
- `Diffusion policy on FetchPickAndPlace-v4 with 192 demonstrations and 16 paired scenes, seed 42.`

Use Node.js and a fresh Python 3.12 virtual environment. For diffusion on CPU, run the following commands. On Linux without a display use Xvfb or a working EGL backend.

```sh
python -m pip install -r requirements-vla.txt
node deep_paper.cjs methods.txt --vla
node deep_paper.cjs methods.txt --vla --run
```

For OpenVLA use a separate environment and a BF16 CUDA GPU. Allow about 15 GB for checkpoint files plus simulator assets, dependencies and cache space. On Windows a short Hugging Face cache path helps avoid long filenames. The first run downloads the pinned model and [LIBERO assets](https://huggingface.co/datasets/lerobot/libero-assets/tree/0b3ea86be5fe169d0fd036ae63d1070ec09e90f6). Local copies can be supplied with `--checkpoint` and `--assets` to the Python runner.

```sh
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-openvla.txt
node deep_paper.cjs methods.txt --vla --run
```

A downloaded job runs with `python vla_runner.py vla-job.json`. Standalone Python exports already include the job. Use a fresh output directory for each run. To re-evaluate learned Fetch weights, pass `--weights diffusion.safetensors` with the corresponding job. To replay OpenVLA commands without running the model, use `python vla_runner.py vla-job.json --verify vla-result.json` in the OpenVLA environment. The browser recomputes placement scores and independently decodes every OpenVLA action token. It counts the simulator's recorded success flags. Only the Python verifier re-executes the LIBERO trajectories.

## Robotics and embodied AI

Open **Robotics lab** and select a task, training seed, policy and test episode. The replay uses recorded MuJoCo joint positions, gripper motion and block poses. Scrub to any control step or jump to the next failure. The chart compares goal distance for all policies on that same reset. The demo runs score checks in your browser. Training and fresh simulations run on an external CPU.

### Fetch manipulation results

For each of three seeds (42, 5042 and 10042), we trained a separate policy per task with 96 scripted demonstrations and evaluated 64 unseen resets. Each policy sees identical evaluation starts and targets. The table pools 192 trials per policy per task. Gap is the mean final 3D distance between the block center and the goal, including failures.

| Policy | Push success | Push gap | Pick and place success | Pick and place gap |
| --- | ---: | ---: | ---: | ---: |
| Uniform random | 9/192 | 18.04 cm | 6/192 | 23.93 cm |
| Scripted demonstrator | 185/192 | 1.23 cm | 192/192 | 0.57 cm |
| Behavior cloning | 180/192 | 1.57 cm | 192/192 | 0.84 cm |
| DAgger | 181/192 | 1.37 cm | 192/192 | 0.70 cm |

Excluding starts already in range, behavior cloning and DAgger completed 169/181 and 170/181 pushes respectively, and both completed 186/186 pick-and-place trials. The difference on push is one trial. DAgger used additional supervision and training. These results characterize this simulator protocol with state and timing available to the policy. They do not establish real-world performance or a general advantage for either method.

### Protocol

- [FetchPush-v4](https://robotics.farama.org/envs/fetch/push/) and [FetchPickAndPlace-v4](https://robotics.farama.org/envs/fetch/pick_and_place/) use sparse rewards, 50 control steps and a 0.04 s interval. Success requires final distance strictly below 0.05 m. Each step beyond 0.05 m costs one reward point. We also report whether the block ever reached the goal after a step.
- The scripted policy aligns behind the block and pushes, or approaches, grasps, lifts and moves the block to the target. The pick task measures final proximity, including holding the block at an elevated goal. It does not require release. All demonstration episodes are retained, including failures.
- Behavior cloning (BC) regresses four normalized actions from 20 features with two 64-unit ReLU layers, Adam and mean squared error for 50 epochs. Features include relative block, gripper, initial block and goal positions, initial goal direction, finger positions, normalized time and a five-phase clock shared with the demonstrator. There is no camera or hardware control.
- [DAgger](https://proceedings.mlr.press/v15/ross11a.html) begins with BC, runs the learner for two rounds of 24 new episodes each in the recorded trials, queries the scripted policy at each visited state and refits from the same initialization on the cumulative labels after each round. Evaluation uses the learned actions alone. All reported policies use the same task horizon.
- For base seed s, demonstration seeds begin at s, learner rollouts at s+1000 and test episodes at s+3000. Reports record those IDs, training losses and 51 frames including reset. Frame fields are block XYZ in meters, gripper XYZ, two finger widths, wrist, elbow and shoulder XYZ in millimeters, then block quaternion (w, x, y, z) multiplied by 10,000. The browser checks paired resets and recalculates success, gap and return. This verifies arithmetic without authenticating imported trajectories.

### Reproduce a robotics paper

Upload a text PDF and choose **Prepare robotics run** or supply a short methods passage. The planner recognizes the supported task, algorithm, demonstration count, test episodes and seed. Review defaults before exporting. For example, save `Compare behavior cloning and DAgger in FetchPush-v4 with 96 demonstrations, 64 test episodes and seed 42.` as methods.txt. Use Node and Python 3.12 in a separate virtual environment.

```sh
python -m pip install -r requirements-robotics.txt
node deep_paper.cjs methods.txt --robotics
node deep_paper.cjs methods.txt --robotics --run
python robotics_runner.py robotics-job.json
```

The last command takes a downloaded job. The standalone Python export embeds the job, so omit the JSON argument. The notebook installs its simulation dependencies and packages the output. Choose BC, DAgger or Compare with 32, 96 or 192 demonstrations and 16, 64 or 128 evaluation episodes. Each run writes a new folder containing robotics-result.json, numerical training pairs and learned weights in NPZ format. Use `load_policy` and `evaluate` from robotics_runner.py to re-evaluate weights. Numerical results can vary across simulator and CPU versions.

## 3D vision and reconstruction

Open **3D vision lab** to rotate ModelNet40 examples, inspect predicted and reference depth, and explore held-out NeRF renders and reconstructed surfaces. Upload a text PDF and select **Prepare spatial run**, or paste methods such as `PointNet++ classification on ModelNet40 with 512 points for 12 epochs, seed 42`. Pattern matching identifies a protocol and proposed settings. Check defaults before running. These compact experiments use one seed and do not establish published benchmark performance.

| Experiment | Held-out data | Recorded CUDA results |
| --- | --- | --- |
| PointNet | 2,468 ModelNet40 shapes | 87.93% top-1, 98.62% top-5 |
| PointNet++ | Same shapes and samples | 86.55% top-1, 98.58% top-5 |
| Depth Anything V2 Metric Indoor Small | First 32 NYU validation images | 0.841 m RMSE, 0.277 AbsRel, 49.84% delta-1 |
| Compact NeRF | 8 unseen synthetic views | 28.00 dB PSNR, 0.0377 Chamfer, 76.03% F-score |

**Point classification.** Train from scratch on all 9,840 training shapes in the [ModelNet40 point dataset](https://huggingface.co/datasets/jxie/modelnet40-2048). Sample 512 XYZ points without replacement per shape, center and normalize to unit radius, then augment training inputs with scaling and jitter. The [PointNet](https://arxiv.org/abs/1612.00593) variant uses learned input and feature transforms and global max pooling. The [PointNet++](https://arxiv.org/abs/1706.02413) variant uses farthest-point sampling and two neighborhood levels (64 and 16 centers, radii 0.30 and 0.65, up to 32 and 24 neighbors). Neighborhoods are precomputed before augmentation. Both use AdamW, learning rate 0.001 with cosine decay, batches of 64 and 4, 12 or 24 epochs. The comparison uses the final epoch at 12 epochs and seed 42. Example previews are quantized to 0.001 normalized units.

**Depth.** Evaluate the frozen [metric indoor checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) on the first 4, 32 or 128 [NYU Depth V2 validation pairs](https://huggingface.co/datasets/train-org/nyu-depth-v2-val). Bicubic resize to 640 x 480 and clip predictions to 0.001 through 10 meters. Use finite reference pixels above 0.001 m through 10 m without cropping or scale alignment. Report pixel-weighted root mean squared error, mean absolute relative error and fraction with prediction/reference ratio in either direction below 1.25. The demo samples 80 x 60 depth values in centimeters for display.

**Reconstruction.** Train a small [neural radiance field](https://arxiv.org/abs/2003.08934) on a calibrated three-sphere scene using 24 RGB views, 1,024 random rays per step, 64 samples per ray and 200, 1,200 or 3,000 steps of Adam. It uses positional encoding, view-dependent color and volume rendering. The pilot uses 1,200 steps. Compute PSNR from pooled RGB MSE over eight 64 x 64 held-out views. Back-project conditional expected ray depth where opacity reaches 0.5 and compare to analytic first intersections from the same cameras. Chamfer is the average of both directed mean Euclidean nearest-neighbor distances, without squaring. F-score uses a 0.05 scene-unit tolerance. These measures cover visible surfaces only. Reports include directed distances and a decimated preview. The runner exports both full clouds as PLY.

### Reproduce a 3D experiment

Use Python 3.12 and Node. Select CUDA for training when available. CPU is the CLI default.

```sh
python -m pip install torch==2.9.1 transformers==4.57.3 huggingface-hub==0.36.2 safetensors numpy scipy pyarrow pillow pypdf
node deep_paper.cjs methods.txt --3d
node deep_paper.cjs methods.txt --3d --run --cuda
python spatial_runner.py spatial-job.json --device cuda
```

The last example uses a downloaded job. Omit the JSON argument with the standalone export. The notebook downloads dependencies and packages the results. ModelNet40 and depth runs download pinned data and depth weights as needed. NeRF generates the scene locally. New runs execute outside Render. Training runs save model.pt. Import spatial-result.json to recompute scores from submitted predictions, error totals or distances. This checks arithmetic without authenticating the input or retraining. GPU results can vary between runs.

## Object detection and instance segmentation

Open **Detection lab** for the shared COCO val2017 pilot. Compare reference annotations with model predictions, select an image and optionally load its photo from the COCO Amazon S3 bucket. The site ships geometry and measurements only. Previews omit crowds and show predictions scoring at least 25%. Mask previews use a 96 x 96 grid. All scoring happens before preview downsampling.

| Model and output | COCO mAP | AP50 | AP75 |
| --- | ---: | ---: | ---: |
| YOLOX Nano boxes | 38.96% | 58.39% | 40.31% |
| DETR ResNet-50 boxes | 51.54% | 71.36% | 54.78% |
| Mask R-CNN ResNet-50 FPN boxes | 48.33% | 71.21% | 52.21% |
| Mask R-CNN instance masks | 43.77% | 68.32% | 43.68% |

**SAM ViT-B** achieved **75.61% mean mask IoU** with one annotated box per non-crowd instance. It predicts a single mask per prompt, without predicting labels or finding boxes. We average intersection divided by union over 221 full-resolution masks, weighting each object equally. This prompted task is separate from automatic detection.

The sample uses the first 32 ascending image IDs in [COCO val2017](https://cocodataset.org/#download) containing at least one non-crowd instance, covering 48 categories. This small deterministic sample cannot establish full COCO performance. The [COCO evaluator](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) uses crowd handling, all areas, up to 100 detections per image per category, ten IoU thresholds (0.50 through 0.95) and 101 recall levels. Model outputs are capped at 100 detections per image before evaluation. We use a 0.01 score threshold, YOLOX class-wise NMS at 0.45, and a 0.5 Mask R-CNN mask threshold. The [YOLOX Nano ONNX model](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) runs on CPU with bilinear letterboxing. [DETR](https://huggingface.co/facebook/detr-resnet-50), [Mask R-CNN](https://pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html) and [SAM](https://huggingface.co/facebook/sam-vit-base) ran on CUDA.

### Run a COCO experiment

Upload a text PDF and choose **Prepare detection run** or paste a methods passage such as `Mask R-CNN instance segmentation on COCO val2017 using 32 validation images`. Pattern matching proposes a supported checkpoint and sample size. Generic YOLO defaults to YOLOX Nano. Review the settings before exporting a job, standalone Python script or notebook. Inference uses external hardware with automatic weight and dataset downloads. For the CLI use Python 3.12 and Node.

```sh
python -m pip install torch==2.9.1 torchvision==0.24.1 transformers==4.57.3 huggingface-hub==0.36.2 safetensors numpy pillow scipy pycocotools==2.0.11 onnxruntime requests pypdf
node deep_paper.cjs methods.txt --detection
node deep_paper.cjs methods.txt --detection --run
python detection_runner.py detection-job.json --device cuda
```

The CLI defaults to CPU. The final example uses a downloaded PyTorch job. Omit the JSON argument when using a standalone export. The first run fetches the annotation archive, selected images (4, 32 or 128) and pinned weights. Use REPLICA_COCO to change the cache directory. Reports store checkpoint revisions or hashes, image digests, previews and either ranked match and ignore bits for each IoU threshold or pixel intersection and union counts. Import `detection-result.json` to recompute AP or mean IoU in the browser. This verifies arithmetic from supplied records, without authenticating their provenance or rerunning geometric matching.

## Video classification and action recognition

Open **Video lab** to compare [VideoMAE Base](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics) and [TimeSformer Base](https://huggingface.co/facebook/timesformer-base-finetuned-k400). Choose a clip to inspect its top five classes, prediction changes and frame timestamps. The initial high jump example shows why the timing matters. TimeSformer predicts throwing discus, javelin throw and finally high jump. Its combined prediction is javelin throw.

| Frozen model | Top-1 | Top-5 | Early / middle / late accuracy | Adjacent label changes |
| --- | ---: | ---: | --- | ---: |
| VideoMAE | 97.5% | 97.5% | 97.5% / 97.5% / 92.5% | 4 / 80 |
| TimeSformer | 95% | 97.5% | 90% / 92.5% / 95% | 7 / 80 |

These CUDA pilots use the same 40 validation videos from [Kinetics Mini](https://huggingface.co/datasets/nateraw/kinetics-mini/tree/main/val), ten each for archery, bowling, flying kite and high jump. The checkpoints predict over all 400 classes. The sample covers only four actions and the top-1 difference is one clip. Avoid generalizing these results to the full Kinetics benchmark.

Divide the displayed video duration into 1, 3 or 5 equal windows. Within each, sample the frame visible at the midpoint of each equal time bin using presentation timestamps. VideoMAE uses 16 frames per window and TimeSformer uses 8. Short clips can repeat frames. Apply the checkpoint image processor, compute softmax probabilities per window and rank the arithmetic mean across windows. Window accuracy uses the video label as a proxy. Switch rate counts changes in the winning class across adjacent windows, divided by all adjacent pairs. One window has no switch rate. These measures describe temporal consistency. They do not measure action boundary localization.

### Reproduce a video experiment

Upload a text PDF and select **Prepare video run**, or paste a passage such as `TimeSformer action recognition on Kinetics-400 with 3 temporal windows and 40 validation clips`. The pattern-based planner proposes model, window count and sample size. Review defaults before exporting a job, standalone Python file or notebook. Model inference runs on external CPU or CUDA hardware. For the CLI use Python 3.12 and Node.

```sh
python -m pip install "torch>=2.6" transformers==4.57.3 huggingface-hub==0.36.2 safetensors numpy pillow av==19.1.0 pypdf
node deep_paper.cjs methods.txt --video
node deep_paper.cjs methods.txt --video --run
python video_runner.py video-job.json --device cuda
python video_runner.py video-job.json --video clip.mp4 --reference "high jump"
```

The CLI defaults to CPU. The last two commands use a downloaded job. Omit the job argument with the standalone export. Dataset runs download all four validation categories and use the first 1, 3 or 10 sorted filenames per class. Local runs skip the dataset and decode only video from a local MP4 with 2-3,600 frames, up to 60 seconds and 4096 x 2160 pixels. Omit the exact Kinetics-400 reference label for unscored inference. The runner downloads a revision-pinned checkpoint on first use.

Import `video-result.json` into the lab to recompute metrics locally. Reports contain all class probabilities, frame timestamps, revisions and runtime details. This checks submitted scores without authenticating their origin. The repository includes the two reports in `video_pilots` and excludes source media.

## Speech recognition and audio classification

Open **Speech lab** to compare transcriptions, hear 19 selected recordings, inspect spoken keyword predictions and calculate word error rate (WER). Upload a text PDF or paste methods, then select **Prepare speech run**. Pattern matching proposes a checkpoint, split, clip count and seed. Review defaults and resolve ambiguous settings before exporting. The demo recomputes saved scores in the browser. It cannot authenticate imported predictions. Run new inference on your own CPU or CUDA machine using the notebook or Python export. No training or private audio upload is required.

| Frozen English recognizer | test-clean WER | test-other WER |
| --- | ---: | ---: |
| Whisper Tiny.en | 6.20% | 12.27% |
| Whisper Base.en | 3.95% | 9.77% |
| Wav2Vec2 Base 960h | 3.24% | 8.65% |

Each CUDA pilot used the same 128 clips per split across models (2,531 and 2,486 reference words respectively). Shuffle with Python seed 42 and skip recordings longer than 30 seconds before taking 16, 128 or 512 eligible clips. Whisper uses greedy decoding capped at 256 new tokens. Wav2Vec2 uses greedy CTC. Lowercase, normalize right curly apostrophes, keep ASCII alphanumeric words with internal apostrophes, and leave numbers unexpanded. Corpus WER divides total substitutions, deletions and insertions by total reference words. Lower is better. These subset scores depend on normalization and sampling and are unsuitable for full leaderboard comparisons.

Wav2Vec2 SUPERB KS scored **96.43% accuracy and 96.45% macro F1** across all 3,081 test recordings. The classifier maps predictions by class name to ten commands plus silence and unknown. Rows of the confusion matrix are references in the order listed in `speech_runner.py`. Other audio categories and multilingual recognition are outside this protocol.

### Reproduce locally

With Python 3.12 and Node, save a methods passage such as `Whisper Base speech recognition on LibriSpeech test-other with 128 clips and seed 42`. The first run downloads revision-pinned model and dataset files from Hugging Face. Allow space for the entire test shard even for small runs.

```sh
python -m pip install "torch>=2.6" transformers==4.57.3 huggingface-hub==0.36.2 safetensors numpy scipy soundfile==0.13.1 pyarrow pypdf
node deep_paper.cjs methods.txt --speech
node deep_paper.cjs methods.txt --speech --run
python speech_runner.py speech-job.json --device cuda
python speech_runner.py speech-job.json --wav clip.wav --reference "turn on the light"
```

The CLI defaults to CPU and saves a job and results under a fresh replica23 directory. The last two examples use an exported job. The standalone Python export embeds its job, so omit the JSON argument. Local recordings accept mono or stereo at 8–96 kHz, from 50 ms to 30 seconds for ASR or one second for keywords. Provide a keyword class or transcript as the optional reference. Without it the runner returns an unscored prediction. Reports in `speech_pilots` record checkpoint and dataset revisions, runtime, clip IDs and predictions.

Audio and transcripts are from [LibriSpeech](https://www.openslr.org/12/) by Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur and [Speech Commands](https://research.google/blog/launching-the-speech-commands-dataset/) by Pete Warden / Google via [SUPERB](https://huggingface.co/datasets/superb/superb), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Selected recordings were decoded to mono 16 kHz PCM. Sample filenames identify the split and zero-based report row.

## Time-series forecasting reproduction

Open **Forecasting lab → Compare forecasts** to inspect LSTM, GRU, Temporal Fusion Transformer (TFT) and PatchTST results. Select ETTh1 or ETTh2, choose a scoring cutoff and explore individual forecasts by start date, model and seed. The table averages metrics over seeds. The chart shows a single forecast across its full horizon.

Upload a paper and select **Prepare forecast run** or supply a short methods passage. The planner uses pattern matching to extract the dataset, architecture, history length, forecast horizon, learning rate, hidden width, batch size, epoch count and seeds. Check defaults before exporting. Download a notebook or standalone trainer. New runs execute on CPU outside Render. Import `forecast-result.json` to recompute rolling scores in the browser. This checks the arithmetic of submitted values, without authenticating the report.

Use Python 3.12 and Node for the command line.

```sh
pip install torch numpy safetensors
echo "PatchTST on ETTh1 with context 168, horizons of 24, 48, 72 and 96 hours, 12 epochs, batch size 32, learning rate 0.001, seed 42 and 3 runs" > methods.txt
node deep_paper.cjs methods.txt --forecast
node deep_paper.cjs methods.txt --forecast --run
# Replay all selected checkpoints in a saved directory
python forecast_runner.py --replay saved-results
```

### Forecast protocol

* The trainer downloads the [ETT hourly series](https://github.com/zhouhaoyi/ETDataset) and verifies SHA-256 before reading the OT column. Set `REPLICA_ETT_CACHE` to a directory containing the original ETTh1.csv or ETTh2.csv. The protocol uses the first 14,400 hours from 2016-07-01. Targets occupy 8,640 training hours, 2,880 validation hours and 2,880 test hours in chronological order.
* Forecasts start every 12 hours during training and every 24 hours for evaluation. A target window must fit entirely in its partition. Historical input can include the previous partition or earlier observed test hours. The model is never refit on test data. Input scaling uses training statistics and reversible per-window normalization based on history only.
* All models forecast the whole horizon directly. LSTM and GRU use one recurrent layer and a linear head. The compact TFT uses variable selection, gated residual networks, a recurrent encoder and decoder, and causal attention with shared values. Its known future variables are daily and weekly clock features. This single-series variant omits static variables and quantile outputs. The univariate PatchTST uses 16-hour patches with stride eight, right replication padding, two encoder layers and four attention heads.
* The pilots use 168 hours of history, 96 output hours, hidden width 32, Adam at 0.001, batch 32, 12 epochs and seeds 42–44. The minimum full-horizon validation MAE selects each checkpoint. Test metrics use original OT values, with predictions rounded to six decimals. The 117 test windows overlap. Each origin and lead pair contributes once. Each cutoff scores the prefix of one forecast, not a separately trained horizon model. These scores differ in protocol and scale from normalized multivariate benchmarks.

### Measured 96-hour errors

Smaller values indicate lower error. The daily baseline repeats the most recent 24 observed hours. The last-value baseline holds the latest observation constant.

| Series | Model | MAE | RMSE | MSE |
| --- | --- | ---: | ---: | ---: |
| ETTh1 | LSTM | 1.6516 | 2.1792 | 4.7487 |
| ETTh1 | GRU | 1.6462 | 2.1804 | 4.7542 |
| ETTh1 | TFT | 1.7404 | 2.2810 | 5.2034 |
| ETTh1 | PatchTST | 1.7026 | 2.2205 | 4.9309 |
| ETTh1 | Repeat day | 1.9331 | 2.4529 | 6.0168 |
| ETTh1 | Last value | 1.8091 | 2.3333 | 5.4442 |
| ETTh2 | LSTM | 3.1391 | 4.0993 | 16.8044 |
| ETTh2 | GRU | 3.1507 | 4.1207 | 16.9804 |
| ETTh2 | TFT | 3.4028 | 4.3783 | 19.1725 |
| ETTh2 | PatchTST | 3.1379 | 4.0799 | 16.6457 |
| ETTh2 | Repeat day | 3.5048 | 4.5454 | 20.6603 |
| ETTh2 | Last value | 4.1260 | 5.3847 | 28.9946 |

## Graph neural network reproduction

Select **Graph lab → Compare pilots** to inspect all three encoders on the selected dataset and task. Choose an encoder and seed to view the confusion matrix or ROC curve and individual errors. To set up an experiment, upload a PDF and select **Prepare graph run**, or use a short methods excerpt. Review detected values and defaults. Download the CPU notebook or Python script, run outside the web server, then import `graph-result.json`.

The planner recognizes GCN, GAT, GraphSAGE, Cora, CiteSeer, node classification and link prediction. It extracts explicit epochs, total hidden width, attention heads, dropout, learning rate, weight decay, seed, run count and optional paper accuracy or ROC-AUC by pattern matching. The implementation uses two full-batch PyTorch Geometric layers and Adam on CPU. Arbitrary graph loaders, sampling protocols and architectures are outside this template.

Use Python 3.12, PyTorch and Node. The first run downloads the raw [Cora](https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz) or [CiteSeer](https://linqs-data.soe.ucsc.edu/public/lbc/citeseer.tgz) text archive and verifies its SHA-256. Set `REPLICA_GRAPH_CACHE` to use an existing directory of those archives.

```sh
pip install torch torch-geometric==2.7.0 scikit-learn safetensors
echo "GAT link prediction on Cora with 32 hidden units, 4 attention heads, 80 epochs, learning rate 0.01, dropout 0.3, weight decay 0.0005, seed 42, 3 runs" > methods.txt
node deep_paper.cjs methods.txt --graph
node deep_paper.cjs methods.txt --graph --run
# Substitute a saved results directory containing graph-result.json and its model files
python graph_runner.py --replay saved-results
```

### Fixed graph protocol

Feature rows are L1-normalized. Duplicate, reciprocal and self edges are collapsed or dropped. CiteSeer has 17 citation rows with missing endpoints, excluded from this 3,312-node graph. ReplicaAI uses its own split seed 2101. Published scores using different splits or preprocessing are not directly comparable.

* Node classification uses the full graph for transductive message passing, 20 training labels per class, 500 validation nodes and 1,000 test nodes. The report includes accuracy and macro F1.
* Link prediction holds out 10% of unique undirected edges each for validation and test, rounded down. Message passing uses only training positives in both directions. Equal numbers of fixed negative pairs are unique across splits and exclude every original positive. The decoder uses embedding dot products and binary cross-entropy. Evaluation uses ROC-AUC and average precision.
* Within each seed the earliest highest validation accuracy or ROC-AUC selects the checkpoint. Test predictions are computed after selection. Reports include split hashes, validation histories, test labels and predictions. The browser recomputes metrics and checks summary consistency. This does not authenticate imported experiments.

### Pilot results

All runs use seeds 42–44, 80 epochs, width 32, four first-layer heads for GAT, dropout 0.3, learning rate 0.01 and weight decay 0.0005. Scores are arithmetic means over three seeds on the same split. All 36 checkpoints reproduced the original predictions on local replay.

| Graph | Encoder | Node accuracy | Macro F1 | Link ROC-AUC | Average precision |
| --- | --- | ---: | ---: | ---: | ---: |
| Cora | GCN | 76.90% | 76.10% | 72.32% | 74.01% |
| Cora | GAT | 77.20% | 77.29% | 74.99% | 72.54% |
| Cora | GraphSAGE | 76.17% | 75.02% | 71.45% | 69.41% |
| CiteSeer | GCN | 71.10% | 66.75% | 77.63% | 78.11% |
| CiteSeer | GAT | 70.97% | 66.57% | 81.12% | 80.66% |
| CiteSeer | GraphSAGE | 70.37% | 66.01% | 77.21% | 76.93% |

## Reinforcement learning reproduction

Choose **RL lab** on the public demo and open a PPO, DQN or SAC pilot. Press **Play episode** or scrub the slider to explore the recorded states from the first training seed and first evaluation episode. Policy training uses a single CPU thread outside the public server.

| Algorithm | Gymnasium environments |
| --- | --- |
| PPO | All five below |
| DQN | CartPole-v1, Acrobot-v1, MountainCar-v0 |
| SAC | Pendulum-v1, MountainCarContinuous-v0 |

Upload a paper and choose **Prepare RL run**, or supply one short methods passage at the command line. The planner matches algorithm names, environment versions, steps, initial seed, number of consecutive seeds, evaluation episodes, learning rate, discount factor and optional mean return. Check inferred settings before running. Missing numeric settings use displayed defaults. Custom environments, reward wrappers and paper-specific network designs require separate implementation. Each run uses the built-in MLP policy. PPO completes 256-step rollouts. DQN completes four-step blocks. Actual step counts are recorded.

Use a fresh Python 3.12 environment with PyTorch, Node and these dependencies.

```sh
pip install stable-baselines3==2.7.1 gymnasium==1.2.3 safetensors
echo "PPO on CartPole-v1, 16,384 steps, seed 42, 3 training seeds, 10 evaluation episodes, learning rate 0.0003, gamma 0.99" > methods.txt
node deep_paper.cjs methods.txt --rl
node deep_paper.cjs methods.txt --rl --run
# Re-evaluate archived weights without training
python rl_runner.py --replay rl_pilots/PPO
```

The lab also exports a standalone Python script or notebook. Save the policy files alongside `rl-result.json` for replay. Only policy weights are saved. Resuming optimizer state or replay buffers is outside this protocol. Imported reports are checked for internal consistency. The browser never executes supplied weights.

### CPU pilots

| Policy | Task | Steps per seed | Mean return | SD across seed means | Random mean |
| --- | --- | ---: | ---: | ---: | ---: |
| PPO | CartPole-v1 | 16,384 | 378.83 | 169.21 | 20.70 |
| DQN | CartPole-v1 | 16,384 | 136.90 | 20.81 | 20.70 |
| SAC | Pendulum-v1 | 8,192 | -250.93 | 178.62 | -1163.76 |

Each policy was trained with seeds 42, 43 and 44. Deterministic actions were evaluated in a separate environment on reset seeds 1000000–1000009. The random baseline uses those same initial states with seeded action sampling. Rewards are summed until termination or time limit. The report averages per-seed mean returns and computes their sample standard deviation. A supplied target yields measured mean minus paper mean. These small pilots demonstrate the workflow. Different tasks have different reward scales. Replication of a published result requires matching the paper’s exact protocol.

## Generative image reproduction

Open **Diffusion lab → View GPU pilot** for the generated gallery and scores. Upload a paper and select **Prepare diffusion run** or use a short methods excerpt. Confirm the settings before exporting a CUDA notebook or evaluator. Generation runs on the machine executing the export. The public site does not host a GPU. Custom prompts are included in exported files and reports.

The template uses frozen [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) with the checkpoint safety checker, FP16, 512 × 512 and deterministic DDIM sampling (eta zero). Review the model license and usage restrictions. The planner recognizes steps, guidance, initial seed and sample count by pattern matching. It defaults to 25 steps, guidance 7.5, seed 42 and 8 pairs. Other models, schedulers, training protocols and datasets require separate implementations.

For CLI use install PyTorch 2.8+ with CUDA on Python 3.12, then run the following in a fresh environment with Node available.

```sh
pip install diffusers==0.36.0 transformers==4.57.3 huggingface-hub==0.36.2 accelerate==1.12.0 safetensors pillow numpy pyarrow
echo "Stable Diffusion 1.5 on Flickr8k, 8 images, 25 DDIM steps, guidance 7.5, seed 42" > methods.txt
node deep_paper.cjs methods.txt --diffusion
# Explicit execution downloads checkpoints and the reference shard
node deep_paper.cjs methods.txt --diffusion --run
```

Alternatively run the exported standalone file with `python diffusion_runner.py`. The output directory contains generated PNGs, a JSON report and, for paired runs, Inception features. Import **diffusion-result.json** to check settings and CLIPScore arithmetic in the browser. Scores in imported files are unauthenticated.

| RTX 5080 pilot | CLIPScore ↑ | FID ↓ |
| --- | ---: | ---: |
| 8 pairs | 31.97 | 271.15 |
| 32 pairs | 33.03 | 218.32 |

Each paired run uses the first 8 or all 32 fixed dog-related test row IDs in `diffusion_runner.py` from [Flickr8k](https://huggingface.co/datasets/jxie/flickr8k), caption_0, and seed + row position. The first eight generated PNGs matched byte for byte on this machine. Hardware or library changes may affect results. Sample sizes are too small for model rankings or comparison with full benchmark FID. Do not interpret the difference across sample sizes as improvement.

CLIPScore is 100 times mean cosine similarity clamped below at zero using [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32). FID uses 2048-dimensional NVIDIA Inception features, internal resizing and unbiased sample covariances. The low-rank calculation uses singular values of the centered cross-product. CI verifies the archived PNG hashes and independently checks FID on saved features with a covariance square root. Single custom prompts produce CLIPScore only.

## Multimodal reproduction

Open **Multimodal lab → View CLIP pilot** to inspect the [hosted CPU run](https://github.com/INFINITY1506/ReplicaAI/actions/runs/51755710832). For a new experiment, upload a PDF or paste a methods passage and choose **Prepare multimodal run**. Review the inferred task, model, dataset and sample size. Export the notebook or Python evaluator, run on your own machine, then import `vision-result.json`. The browser recomputes scores from ranks or predictions. Imported data has no signature.

| Frozen checkpoint | Evaluation | Protocol |
| --- | --- | --- |
| [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) | [Flickr8k test](https://huggingface.co/datasets/jxie/flickr8k) | Bidirectional recall at 1 and 5 over all sampled images and five captions per image |
| [LLaVA 1.5 7B](https://huggingface.co/llava-hf/llava-1.5-7b-hf) | Flickr8k test captions | Greedy decoding up to 48 new tokens, best bag-of-words F1 across five captions |
| LLaVA 1.5 7B | [VQAv2-small validation](https://huggingface.co/datasets/merve/vqav2-small) | Greedy decoding up to 16 new tokens, single-answer exact match after lowercase ASCII alphanumeric tokenization |

Each run takes the first 8, 32 or 128 rows of the pinned shard. The archived 128-image CLIP run obtained 116/128 image-to-text and 502/640 text-to-image top-one matches. Smaller pools simplify retrieval. These exploratory scores have different protocols from full benchmarks, CIDEr and official VQA consensus scoring. The LLaVA smoke test uses a real processor and random tiny weights on CPU. Pretrained LLaVA scores remain unverified.

For command-line use install Python 3.12, PyTorch 2.9.1 for your device, then `pip install transformers==4.57.3 huggingface-hub==0.36.2 pillow pyarrow`. Check model and dataset licenses and available memory before downloading. LLaVA uses FP16 CUDA and needs room for roughly 14 GB of weights plus runtime overhead. The public service only prepares jobs and displays reports.

```sh
echo "CLIP image-text retrieval on Flickr8k, 128 images" > methods.txt
node deep_paper.cjs methods.txt --vision
# Explicit execution downloads pinned assets on the host running the command
node deep_paper.cjs methods.txt --vision --run --cpu
```

Use a single methods passage such as `LLaVA image captioning on Flickr8k, 32 images` or `LLaVA visual question answering on VQAv2-small, 8 questions` and omit `--cpu` for CUDA. Planning uses pattern matching and defaults to 8 examples. Ambiguous tasks or detected mismatches require review. No paper text enters the evaluator. These templates cover zero-shot evaluation only.

## Generative language model reproduction

Open **Language model lab → View GPU pilot** for a recorded run that requires no compute. Use **Upload paper → Analyze paper → Prepare LLM run** for supported methods. Review extracted settings and the source licenses. Export a notebook or standalone trainer for a BF16-capable NVIDIA CUDA runtime. Render hosts the interface and archived report. It never provisions GPU instances. GPU time and network transfers may incur costs.

Phase 17 supports three pinned instruction checkpoints from Hugging Face. They are SmolLM2-135M-Instruct, SmolLM2-360M-Instruct and Qwen2.5-0.5B-Instruct. Each job uses the checkpoint chat template and trains query and value adapters with AdamW, dropout 0.05 and alpha twice the rank. Training loss includes the reference response and end token. Prompt and padding tokens are masked. Precision choices are double-quantized NF4 QLoRA, 8-bit LoRA and BF16 LoRA. Only the NF4 OpenBookQA workflow has completed a GPU pilot here.

| Benchmark | Validation selection | Final evaluation |
| --- | --- | --- |
| OpenBookQA main | Generated option letter accuracy on sampled validation questions | Sampled official test questions |
| SQuAD v1 | Best normalized token F1 over reference answers on a disjoint portion of training contexts | Sampled official development contexts with exact match and F1 |

**Auto** fits all three models sequentially on identical examples, ranks by validation score, breaks F1 ties by exact match and remaining ties by catalog order. The winning adapter is reloaded before the held-out split is sampled and scored. A fixed model skips the comparison. Generation is greedy with up to four tokens for multiple choice or 24 tokens for extraction. Pilot sizes are 128 train, 32 validation and 64 held-out examples. Extended sizes are 512, 128 and 256. Each subset uses unique question stems or contexts, prompts up to 1,100 characters and answers up to 90 characters. These are sampled template experiments. Pretraining overlap is unknown and a paper's original protocol may differ.

For a local GPU use Python 3.12 with CUDA-enabled PyTorch, Node.js and the following packages. Use a dedicated environment. Review the job in preview mode before adding **--run**. Replace the example with a readable methods PDF or text excerpt. The parser stops for detected conflicts and missing required values. Use **--select** to explicitly request all three models and **--extended** to increase the sample size.

```sh
python -m pip install pypdf transformers==4.57.3 peft==0.18.0 bitsandbytes==0.49.1 accelerate==1.12.0 huggingface-hub==0.36.2 "pyarrow>=17"
echo "OpenBookQA with automatic model selection. QLoRA NF4 rank 8, batch size 4, learning rate 0.0002, 1 epoch, seed 42." > methods.txt
node deep_paper.cjs methods.txt --llm
node deep_paper.cjs methods.txt --llm --run
```

Local jobs save a report and the selected adapter in a fresh directory. The exported trainer accepts `python replica17.py --save-to adapter` and writes `llm-result.json`. Keep the adapter with its revision and job settings. Reload it using the corresponding frozen base model at the original precision. The optional `--ssh gpu-host` mode needs a preconfigured trusted host with dependencies and returns only the report. No automatic training runs on upload.

Import the JSON in the lab to review validation rankings and per-example generated outputs. The importer checks selection and reported totals, but cannot independently verify predictions against the source or authenticate a run. Review outputs for sensitive text before sharing. [Recorded GPU results](llm_example.json) include generated option letters. Qwen won on validation (16/32), then scored 36/64 on held-out questions. These results make no claim of reproducing a particular publication.

## Transformer fine-tuning and validation search

Open **Deep learning lab → BERT + LoRA** or **ViT fine-tuning**. To use a paper, choose **Upload paper → Analyze paper → Prepare deep learning run**. Review the checkpoint, optimizer, adapter rank and training budget. Choose a GPU notebook or standalone trainer and import its `deep-result.json` in the lab. **View BERT pilot** and **View ViT pilot** show recorded runs without launching compute.

| Family | Pretrained checkpoints | Compatible tasks |
| --- | --- | --- |
| BERT | google-bert/bert-base-uncased, google/bert_uncased_L-2_H-128_A-2 | Emotion, IMDB, AG News |
| ViT | google/vit-base-patch16-224-in21k, WinKawaks/vit-tiny-patch16-224 | CIFAR-10, MNIST, Fashion-MNIST |

The PyTorch transformer runner loads pinned Hugging Face revisions and safetensors weights. It initializes a classification head and fails if backbone layers are missing. It uses 128-token WordPiece sequences with attention masks for text and 224 × 224 RGB images with checkpoint normalization for vision. Full fine-tuning updates all weights. LoRA updates query and value projections and the classification head with rank 1–64, alpha twice the rank and dropout 0.05. Inspect model and dataset licenses before use.

**Automatic search** uses one to four AdamW configurations. One skips search. For two or more, candidates use the requested learning rate and weight decay 0.01, half rate with zero decay, double rate with 0.01 and the original rate with zero decay, in that order. Every candidate starts from the same pretrained revision and seed. A stratified split reserves approximately 20% of training rows for validation. Highest validation accuracy wins, with lower loss then earlier candidate breaking ties. The winner is refit from the pretrained checkpoint on all selected training rows. Only this final fit is evaluated on the test set. Search plus refit can cost five times a single run. A pilot uses sampled rows and full source downloads. Reduce batch size if memory is limited.

For unattended execution from the source directory, install a compatible PyTorch build in a Python 3.12 environment, then install the dependencies below. Node.js reads the selected methods passage through the shared parser. The command stops on ambiguous or missing required settings. The example uses a supported methods description.

```sh
python -m pip install pypdf datasets==4.4.1 huggingface-hub==0.36.2 "pillow>=11" numpy==2.2.5 transformers==4.57.3 peft==0.18.0 accelerate==1.12.0
echo "PyTorch BERT-base-uncased on IMDB, LoRA rank 8, AdamW lr=3e-4, 2 epochs, batch size 8, seed 42." > methods.txt
node deep_paper.cjs methods.txt --run --tune
```

Use a text PDF in place of the excerpt if appropriate. `--tune` requests all four trials. Without it the runner uses a detected trial count or one fit. Add `--full` only after checking the compute budget. For a downloaded transformer trainer run `python replica16.py --save-to new-weights` to keep the model or LoRA adapter and classification head. The notebook saves these in its weights directory. Preserve the report and the folder. For LoRA, reconstruct the classifier using the pinned base revision and target class count before loading the adapter with PEFT. SSH returns the report only.

The [archived pilots](deep_examples.json) are one-epoch template benchmarks. Each selected from two trials on 2,048 training examples and evaluated on 512 test examples. They do not establish a paper reproduction. The parser recognizes specific phrases and cannot infer arbitrary transformer variants, custom training schedules or original splits.

## Deep learning on external hardware

The following earlier templates also remain available. The reader recognizes model families, frameworks, dataset names, batch size, optimizer, learning rate, epochs, seed and accuracy. Review extracted settings, conflicts and defaults. Custom networks, generative tasks, augmentation and paper-specific pipelines require separate implementations.

| Task | Hugging Face datasets | Templates |
| --- | --- | --- |
| Vision | ylecun/mnist, zalando-datasets/fashion_mnist, uoft-cs/cifar10 | CNN, MLP |
| NLP | dair-ai/emotion, stanfordnlp/imdb, fancyzhx/ag_news | TextCNN, mean pooling |

Both PyTorch and TensorFlow use public revision-pinned Parquet files loaded through Hugging Face Datasets. Review the linked license first. The pilot samples 2,048 training and 512 test rows after downloading both full files. Full runs use official train and test splits. Evaluation happens after the final epoch. Fixed seeds do not guarantee identical results across hardware or frameworks.

**Execution options**

For unattended runs from the checkout, install Node.js, Python 3.12, pypdf, datasets==4.4.1, huggingface-hub==0.36.2, Pillow, NumPy 2.2.5 and your chosen framework. Set REPLICA_PYTHON to your Python executable if needed. Supply a trusted text PDF or a plain-text methods excerpt. The command requires a recognized dataset, framework, model, optimizer, learning rate, batch size, seed and epoch count. It stops on missing required settings or detected conflicts. Check alias and preprocessing assumptions. Only use automatic execution on inputs you have reviewed.

```sh
node deep_paper.cjs methods.pdf
node deep_paper.cjs methods.pdf --run
node deep_paper.cjs methods.txt --run --full --ssh gpu-host
```

The first command previews the job. The second runs a GPU pilot and the third requests full training on your configured host. Use `--cpu` for explicit CPU execution. Each run creates a new directory containing the job and report.

1. Download the GPU notebook, select a compatible GPU kernel and run its cells. Keep the resulting JSON file before ending the session.
2. Download the standalone trainer. Install the packages shown in the lab in a dedicated Python 3.12 environment with a compatible framework build. Run `python replica15.py`. The script fetches data, trains, evaluates and writes `deep-result.json`. Set a distinct `--output` path to preserve previous results.
3. For unattended execution on a trusted SSH machine, prepare dependencies in its default `python3`, verify its host key and configure a host alias. Run `python replica15.py --ssh gpu-host` locally. The trainer and settings go through SSH standard input and the report returns to the local machine. Keep the connection open. No SSH keys are uploaded to the demo. Alternatively use the repository CLI with `python deep_runner.py deep-job.json --ssh gpu-host`.

**GPU required** stops if no supported GPU is detected. **Auto** permits CPU fallback. TensorFlow GPU requires a compatible runtime such as a configured Linux machine. External compute, downloads and storage may cost money. The demo launches no cloud instances. Neither local paper text nor uploaded reports are sent to the compute host. Only supported configuration values are embedded in the exported trainer.

Import the JSON report to check the test accuracy against its confusion matrix, compare settings and review the gap from the configured paper score. Report checks show internal consistency. They cannot authenticate a remote job or establish scientific reproduction. See [two archived benchmarks](deep_examples.json) and the [training implementation](deep_runner.py). The examples are three-epoch PyTorch template runs with seed 42 on an RTX 5080. The NLP mean pooling implementation includes padding positions. Reports contain metrics and data fingerprints, without learned weights or raw examples.

## Discover a public dataset

Choose **Upload paper → Try dataset discovery → Analyze paper → Download & reproduce** for a sample using Palmer penguins (OpenML 42585). The sample illustrates the workflow and makes no claim about a published score.

For a real paper, upload a text PDF or paste the methods. ReplicaAI looks for OpenML IDs, dataset names, GitHub repository citations and public GitHub file links. No external search runs until you choose a lookup or download.

- **Download & reproduce** retrieves an explicit dataset ID or file. **Search & reproduce** attempts an exact OpenML name match. Name-only runs are exploratory. Check version, license and preprocessing before drawing conclusions.
- **Open data lab** lets you choose a citation, search by exact OpenML name, or paste a GitHub link. Select the intended version or repository file when there are multiple possibilities. Repository searches list up to 50 candidate files at the current commit. OpenML searches inspect up to 25 records. Search is heuristic and can miss aliases and multiword names.
- The lab loads data into the browser and can run a supported supervised experiment when the settings are sufficiently explicit. Choose **Save dataset** to keep the exact input. The study JSON records its source, retrieval time, available version or revision and SHA-256. Direct branch URLs can change.
- GitHub requests go directly from your browser. OpenML lookups use the browser first and can fall back to the ReplicaAI server using only the selected name or ID. Providers can see requests. Local files and paper text stay on your device. Do not enter private URLs or access tokens.

Downloads support dense UTF-8 ARFF and the tabular formats below. Private sources, gated downloads, archives, sparse ARFF, arbitrary websites and repository code execution are unsupported. A paper may still need manual source selection or a local dataset.

## Reproduce a paper using its own data

1. Choose **Upload paper**, add a text PDF or paste one experiment's methods, then select **Analyze paper → Open data lab**. You can also start with **Use your dataset → Try regression example**.
2. Review the evidence and original artifact links. Discover or supply a UTF-8 CSV, TSV, semicolon-delimited table, JSON record array, JSONL or dense ARFF file with 4–50,000 rows, up to 200 columns, 1.5 million cells and 12 MB. The lab cannot recover unavailable data or establish its provenance.
3. Optionally check **Run automatically** before choosing the file. For a single recognized supervised experiment, specify the target, numeric scaling, seed, model, metric and split in the paper passage. For example, “Linear regression with raw features. Target column: yield. Chronological 80/20 split. Seed 42. RMSE was 0.” Check assumptions even after an automatic run. Pattern matching can miss negation, baselines, preprocessing and unstated settings. Defaults include inferred features and library estimator defaults.
4. Review ambiguous mappings manually. Exclude identifiers and post-outcome data. Sort time series in advance. A predefined split needs train and test labels. Compare pooled predictions with fold means as appropriate. Clustering uses all rows. Silhouette uses at most 3,000 samples.
5. Download the study JSON and Python runner. Save the original data alongside them. In a fresh Python 3.12 environment run the following commands with your input filename.

```sh
python -m pip install scikit-learn==1.7.0 numpy==2.2.5 scipy==1.14.1
python replay.py study.json data.csv
```

Replay checks the dataset SHA-256 and compares test indices, scores and runtime versions. Small numeric differences are possible. Reports include paper excerpts, links, column names, predictions and row numbers. Review before sharing.

The [runner](replay.py) supports 10 classifiers, 10 regressors and K-means with 11 metrics across tasks. It can fit median imputation, scaling, one-hot categories and a TF-IDF text column within training folds. It supports random, chronological, grouped, predefined, forward, leave-one-out and cross-validation protocols. Browser runs time out after three minutes per step. Large computations may exhaust device memory. Custom architectures, image pipelines, arbitrary repository execution, GPU training and physical experiments require separate implementations or infrastructure. A matching score alone cannot validate a reproduction.

PDF.js and the Pyodide worker process documents and datasets on the device. The first lab run downloads about 37 MB. The optional browser AI summary requires an available on-device model. Filenames and run settings can remain in browser history. The separate server-side quick runner supports Iris, Wine, Digits and WDBC.

Research tools include classifier benchmarking, a three-trial validation search, archived retrieval rankings, a development-only hypothesis comparison and a CUDA notebook export. Running GPU training requires a separate GPU runtime. The complete private desktop workflow is documented below.

See the [deployment guide](DEPLOYMENT.md) for the authenticated production runtime, Railway configuration, storage, verification and recovery procedures. The desktop launcher below remains for local development.

## Research validation · v0.11.0

[Manuscript](publication/manuscript.pdf) · [Review checklist](publication/REVIEW.md) · [Paired results](publication/paired.csv)

The held-out reranking gain was inconclusive (+0.49 percentage points across 408 QASPER papers). Run the audit from a fresh checkout before running benchmarks that replace the stored development results.

```sh
python -m pip install -r requirements-validation.txt
python -m pip check
python audit_release.py
python -m unittest -v
```

For full replay install PyTorch for your device and Transformers 4.57.6, then run `python setup_retrieval.py` and `python audit_release.py --replay`. Windows users can run Setup-Retrieval.cmd before the replay command. This downloads pinned model files and QASPER data. The command compares the original frozen rule against every saved test ranking without changing the reservation. GPU precision and model runtime differences can change rankings.

## Local application

Double-click Start.cmd with Python 3.12 installed. Open http://127.0.0.1:5186 if the browser does not open automatically. For an isolated install, activate a virtual environment and run `python -m pip install -r requirements.txt`, then `python launch.py`. The local development server is intended for one user.

## Phase 10 · Scientific discovery

Open http://127.0.0.1:5186/#discovery. The study selector includes a completed held-out comparison and an exploratory numerical-evidence study. View the research report in your browser, or export the paper, plan, inputs to the scoring rule, paired rankings and verification script. The knowledge base searches paper titles and IDs, hypothesis rationales, past experiment summaries and your local notes. Refresh index after a new optimization run. Notes are stored in discoveries/knowledge.sqlite and excluded from the source distribution.

Choose New hypothesis to run another development study. A local model proposes three pairs of ranking signals and a bonus strength using development summaries only. Duplicate and invalid proposals are filtered. Deterministic rules fill missing proposals if the model is unavailable. Only predefined transformations execute. Focus options steer proposal generation, not the inclusion criteria. Each candidate is tested on all 888 eligible development questions. Select by Hit@1, then MRR@5, then proposal order.

The local test reservation is included in this release. New studies use development data only. The original held-out study used QASPER v0.3 test data after the model was fixed. The agent retained one question per eligible paper, compared the selected rule against MiniLM and reported a two-sided exact McNemar test and paired bootstrap interval. The other rankers are descriptive controls. This is an internal timestamped plan rather than an external registration. The filter and score are custom passage-retrieval measures. They do not evaluate scientific novelty or answer accuracy. Keep the baseline unless a future independent study supports changing it.

The saved reports, library and verifier run without the language model. New studies use the cached QASPER development data or download its verified public archive on first use. To verify an export, extract the ZIP and run python verify_discovery.py. The checker verifies recorded counts, outcomes and plan consistency without running the original models. Run python -m unittest from this folder for the full test suite.

## Phase 9 · Research agent

Open http://127.0.0.1:5186/#agent. Choose New study, use a workspace configuration, or start from a reproduction, investigation or completed GPU run. The app keeps up to six active or waiting studies in a local queue. Keep the server running. If you stop it, waiting jobs are picked up on launch. Do not run multiple servers against the same research_runs directory. The queue coordinates with this server's GPU trainer, not unrelated GPU applications. Results remain on disk and the selector lists the latest 60 studies.

The agent uses validation diagnostics, controlled changes and Optuna's seeded TPE sampler. It never executes free-form model output. Each run starts from a baseline and tests one targeted change. CPU candidates vary scaling and k, C or variance smoothing. Trees vary depth. GPU candidates vary learning rate and batch size with fixed epochs, network and optimizer. A failed baseline ends the study. Failed later trials are recorded. Duplicate proposals are skipped. Trials stop at the budget, four consecutive non-improvements, or exhaustion of proposals. The earliest validation winner is kept on ties. CPU budgets are 2–16 trials. GPU budgets are 2–8 trials and 1–10 epochs per trial.

Optional memory retrieves a previous distinct validation configuration with matching dataset, model, split seed, optimizer and epoch budget. It must compete again. It does not reuse prior test scores to select candidates. Studies on an already examined split are exploratory, including the same-seed replay. Do not treat these as independent confirmations.

CPU studies create a separate stratified 80/20 split and choose configurations by mean five-fold accuracy on the training portion. In each fold the scaler fits only training examples. GPU studies use Phase 4 splits and select each checkpoint by validation loss. The agent saves selection.json before scoring the baseline and frozen winner on the test set. It reports negative differences unchanged. A tuned score is not a paper reproduction. Use Search & reproduce for the original protocol.

Choose Download report & replay files. Extract the ZIP and read report.md. Run python research_worker.py --evaluate after installing the exported dependencies to reproduce the selected score. GPU replay requires compatible PyTorch and CUDA. This release excludes training jobs, weights and caches.

## Phase 8 · Search and reproduce

On this machine the models and Python dependencies have already been installed in the project. On a new installation, use Python 3.12 and run Setup-Retrieval.cmd once, then Start.cmd. The setup downloads two pinned model snapshots (about 225 MB of weights) and Python dependencies. The app archive excludes models, caches, Ollama and local job logs. CPU inference is supported, with faster execution on compatible CUDA-enabled PyTorch.

Open http://127.0.0.1:5186/#reproduce and choose the published example, upload a text PDF, or paste a methods paragraph. Find evidence ranks local document passages for a question. Run reproduction retrieves passages for two fixed experiment queries, extracts settings with a bounded parser, generates standalone Python, runs it and compares nine outputs against the built-in runner. Only approved templates are executable. Unsupported cases require review. Inspect evidence, settings and assumptions before interpreting a match. Detection of incomplete or ambiguous prose is heuristic. Free-form Python, arbitrary architectures and arbitrary datasets are outside this automatic path.

The published example downloads the [COFI paper](https://www.cs.bilkent.edu.tr/~guvenir/publications/CSAIJ_29_3_263.pdf#page=16) with a fixed checksum. The table reader recognizes an explicit 1-NN label, paired accuracy/memory columns, a leave-one-out caption and supported rows. Raw features and Euclidean distance are assumptions. Standardization is reported separately. The reported scores are extracted from the PDF. The script check tests consistency between two local implementations, not methodological identity with the paper.

Open http://127.0.0.1:5186/#retrieval for the saved results. The lexical baseline is unchanged from Phase 7. Dense retrieval uses normalized BGE-small-en-v1.5 CLS embeddings. Hybrid search fuses lexical and dense ranks with reciprocal rank fusion (k=10). The MS MARCO MiniLM-L6-v2 cross-encoder reranks the top 20, retaining five. Inputs are limited to 384 tokens. Paper explorer includes these additional methods in the question dropdown for method selection.

Run python verify_semantic.py for an offline consistency check. Run python semantic.py for a fresh retrieval benchmark on the frozen Phase 7 sample, then python compare_rerank.py for the optional paired comparison using the same installed Ollama Qwen2.5 14B digest as Phase 7. These commands replace files in semantic_run. The live search interface uses MiniLM, while the separate benchmark also measures Qwen selection from the top five. Results on QASPER development data are retrieval measurements only, not a general success rate for reproducing papers.

## Phase 7 · Paper evaluation

Select Papers or open http://127.0.0.1:5186/#papers. Two studies are included. The 60-paper pilot overlaps the expanded 276-paper comparison. Their results should not be pooled. The independent Phase 6 benchmark is still available under Benchmarks.

New study always scans the QASPER v0.3 development set. Choose retrieval only, one local model or both models. Select the paired cohort size (60, 120 or all eligible papers). The first run or passage inspection downloads approximately 11 MB of public QASPER data from the Allen Institute S3 distribution and checks its SHA-256. The archive is cached locally in .corpus and is excluded from the source download. Evidence inspection requires this cache. The bundled metrics and exports work offline.

The two local Ollama tags are qwen2.5:14b and qwen3-coder:30b. Install the chosen tags in Ollama before starting. No model downloads are triggered by this app. Individual failures count as misses. A missing selected model stops the study. Close the panel to continue in the background. Keep the server running. Stop after the current paper with Cancel. Study files persist in studies. The selector lists up to 20 recent runs.

See [Dasigi et al. (2021)](https://aclanthology.org/2021.naacl-main.365/) for the QASPER dataset. This benchmark uses its human annotations and a custom evidence retrieval metric. It excludes questions without a matched body paragraph and does not evaluate figure interpretation, answer generation or end-to-end replication. Model input is limited to five shortlisted passages. The selected question is fixed by a hash of its ID for each eligible paper. Use the Paper explorer to compare the first choice against human evidence. Section-aware search adds headings to the word and word-pair ranking. The prompt, model digests, filter rules, ranks and bootstrap settings accompany the export.

Export study downloads a ZIP with JSON, CSV, a verifier and the study guide. Extract it and run python verify_study.py to check point estimates and paired cohort selection from stored rankings. Source documents are excluded. The verifier checks internal consistency. Use New study to rerun retrieval and model calls.

## Research benchmarks

Open Benchmarks and choose Run benchmark. The optional Qwen evaluation uses the installed model. Missing or failed AI responses receive zero credit, with errors included in the report. Each run has fixed settings. Keep the local server running. You can close the panel and return later. The last 20 reports appear in the selector. Files remain under benchmarks until removed locally.

Download data & verifier exports CSV tables, raw settings, metrics, fold assignments, predictions and a standard-library verification script. Extract the ZIP and run `python verify_benchmark.py`. This recomputes accuracy, macro F1, baseline predictions and mean scores from the export. For a new training run, use the app. The clean app ZIP excludes benchmark history and local model weights.

The suite compares raw 1-NN against two published leave-one-out results in [Table 1](https://www.cs.bilkent.edu.tr/~guvenir/publications/CSAIJ_29_3_263.pdf#page=16). The separate classifier suite compares four fixed classifiers and a majority baseline over four equally weighted datasets, five folds and three seeds. Generated Python checks cover four configurations. The extraction benchmark contains six synthetic passages. It measures parser behavior on a development set, not full-paper reproduction or real-world generalization. The suite does not benchmark GPU training speed or the investigation agents.

## Investigate a discrepancy

Choose **Investigate discrepancy** below a CPU report, or **GPU training → Investigate GPU run** on a completed run. Confirm the comparison accuracy in percent. Leave it blank on GPU for a run audit. Only compare results using the same dataset, split and metric.

The CPU path replays validated settings and compares input fingerprints, scaling and confusion counts. Randomized runs use the original seed and two consecutive seeds modulo 2^32. That sensitivity check is descriptive. Raw 1-NN leave-one-out runs on Iris and Wine also check for equal-distance neighbors with conflicting labels. The GPU path reads saved history, compares the checkpoint digest and reports validation and test measurements. It does not retrain or evaluate weights again.

The protocol auditor, sensitivity analyst and error analyst each select evidence and ask a follow-up question. The review lead considers their suggestions and selects a check. These are separate calls to the same local Qwen2.5 14B model, not independent models. Questions can be incomplete or mistaken. The runner computes numerical results and defines the available checks. Missing or invalid model responses use rules and are labeled. No review runs model-generated code.

Open **Investigations** to revisit the latest 20 reports on this browser and port. Clear these separately from run history. Export report JSON includes measurements, versions, settings, role outputs and evidence IDs. The source ZIP excludes browser history, checkpoints and datasets. CPU history from older ports remains on the original port. Existing GPU folders in the same installation remain accessible.

## GPU training and execution

Open GPU training to start a CUDA run. The worker requires a CUDA-enabled PyTorch build compatible with the local NVIDIA driver and GPU. The launcher leaves existing PyTorch installations unchanged. Check availability with `python -c "import torch; print(torch.cuda.is_available())"`. Use a Python environment with PyTorch, NumPy and scikit-learn. The first MNIST run downloads approximately 12 MB from the OSSCI mirror to .mnist and verifies SHA-256 checksums. The 8×8 Digits option uses the local scikit-learn dataset.

Choose the fixed CNN (two 3×3 convolution and pooling stages followed by a 64-unit hidden layer) or MLP (128 hidden units). Both use ReLU and cross-entropy. Choose Adam, AdamW or SGD, learning rate, seed, batch size and up to 50 epochs. For recognized CNN and MLP experiments on MNIST or Digits, Review GPU settings suggests values from the paper. Verify the architecture and inferred settings. These models are baselines. Arbitrary Python from a paper or model draft is never run by this worker.

The GPU runner uses the standard MNIST train/test split or a stratified 80/20 Digits split. Ten percent of the training pool is reserved for validation. Pixels are divided by 255 or 16 respectively. The checkpoint with minimum validation loss is reloaded to evaluate test accuracy, macro F1 and the confusion matrix. Seeds help repeatability but do not guarantee identical training across systems.

The modal can be closed while a run progresses. Keep the local server running. Cancellation is checked between batches. GPU history shows the latest 20 jobs. Files persist locally under runs, separately from CPU history. Download a completed run to get best.pt, config.json, status.json and train_gpu.py. In the extracted folder run `python train_gpu.py --evaluate` to retest the saved checkpoint. Training again in that folder overwrites its outputs, so use a copy. The source archive excludes training data and local jobs.

## Generate Python

**Standalone experiments.** Load an example or select Review in workspace after analysis. Check each field, then choose Generate Python project. The generator composes a standalone scikit-learn script from reviewed components. The ZIP includes source, pinned dependencies, instructions and a manifest. Neither Ollama nor the original paper is needed to run it. Only validated settings enter this program.

**Run & verify.** The server regenerates the source and runs it in a separate Python process with a temporary working directory. It compares nine outputs with the built-in runner, including pooled predictions summarized by the confusion matrix and error indices. The reference and script use the same library. Agreement checks implementation consistency only. Save verification JSON for a record of the comparison and source digest. Verification needs packages installed in the active Python environment, since isolated mode ignores user-site packages.

**AI drafts.** Choose Draft Python with Qwen on a paper analysis card. The model receives extracted method and experiment information. ReplicaAI checks Python syntax and requests one revision if needed. The draft is not run or installed. Review all operations, dependencies, tensor dimensions, assumptions and methodology before using any generated code. The example data in a draft is for shape checks only. A syntax check does not establish correctness or safety.

## Analyze a paper

Start Ollama with the local `qwen2.5:14b` model. On a new machine, install Ollama and run `ollama pull qwen2.5:14b` first. The model is separate from this archive. No cloud inference or API key is used. ReplicaAI contacts Ollama only on 127.0.0.1 port 11434.

1. Choose **Analyze paper** and upload a trusted text PDF (12 MB and 60 pages maximum) or paste a passage. Pasted text takes priority. Quick scan uses the original rule-based parser if you prefer to work without Ollama.
2. Review the method, mathematics, training details, possible issues and up to three experiments. Source passages are matched against normalized text by page. A matching passage or number alone cannot prove the model attributed it correctly. Verify each claim, including any claim about missing details.
3. Choose **Export analysis JSON** to retain the full structured result. **Review in workspace** is available for supported experiments with evidence. Confirm settings, supply missing values and choose Run reproduction. No model-generated code runs.
4. **View analysis** reopens the latest analysis on the page. Imported runs keep their analysis and excerpts in browser history. Clear saved runs under Run history. Unsaved analyses disappear on reload.

Try this synthetic excerpt for a runnable example.

> We classified the Iris dataset using a majority vote among the three nearest neighbors (KNN, k=3). Features were standardized within each training fold. We performed 5-fold cross-validation with seed 17. Classification accuracy was 96.00%.

## Interpretation

For longer papers ReplicaAI ranks text passages using methods and results keywords and analyzes up to 26,000 UTF-8 bytes with a smaller retry for incomplete responses. Partial coverage is indicated. PDF text extraction can lose table structure or mathematical symbols. There is no OCR. Re-analyze focused passages if a detail is missing. The model can misread values, infer unsupported settings or miss baselines. A paper about an unsupported architecture can still be analyzed.

The first visit runs a curated [Trabelsi et al. baseline](https://www.lgi2a.univ-artois.fr/~lefevre/AISI%272015.pdf#page=7) using 1-NN on Iris with leave-one-out validation. Raw features are assumed. Only four bundled scikit-learn datasets and classifiers are executable. Folds and holdouts use stratified shuffling. Standardization is fitted within each training split. The scaling check reuses the same splits. Gaps are descriptive.

Run `python -m unittest -v` for offline tests. A live check requires Ollama and the model. Use the excerpt above to verify suggested settings, then try [Attention Is All You Need](https://arxiv.org/abs/1706.03762) to check analysis-only behavior for translation.








