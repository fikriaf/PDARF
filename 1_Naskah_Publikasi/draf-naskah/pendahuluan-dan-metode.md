# Introduction and Research Method for "Distribution Shift-Aware Deep Learning Framework for Post-COVID Pneumonia Detection"

## 1. Introduction

Pneumonia remains one of the leading causes of mortality globally, and early detection through chest X-ray (CXR) imaging serves as the most widely adopted diagnostic modality [7]. However, the unprecedented global impact of the COVID-19 pandemic has introduced entirely novel challenges in artificial intelligence (AI)-based pneumonia detection. Specifically, the emergence of post-COVID radiological patterns—which differ significantly both clinically and distributionally from conventional acute pneumonia—poses a profound obstacle for automated diagnostic systems [8]. 

Deep learning models trained extensively on pre-COVID datasets have demonstrated a marked deterioration in diagnostic performance when applied to clinical populations with a history of COVID-19 infection. This performance degradation is primarily driven by a phenomenon known as *distribution shift* or *dataset shift*, defined mathematically as the condition where the probability distribution of the training source data, $P(X_s)$, significantly diverges from the distribution of the target testing data, $P(X_t)$ [1], [10]. While prior studies have extensively explored the detection of acute COVID-19 using various Convolutional Neural Network (CNN) architectures, the vast majority of these models fail to account for diagnostic reliability when the underlying data domain shifts clinically from acute to post-COVID interstitial changes [11]. Furthermore, the lack of quantitatively validated Explainable AI (XAI) frameworks in these models restricts their acceptability and trustworthiness in real-world clinical decision-making scenarios [12].

Although recent literature has attempted to address domain shifts in medical image classification through techniques such as adversarial training and moment matching, critical gaps remain. Most contemporary studies focus exclusively on discriminative metrics—such as Accuracy and Area Under the Receiver Operating Characteristic Curve (AUC-ROC)—without evaluating the inherent clinical danger of model *overconfidence* on out-of-distribution data. For instance, recent advancements in 2025, such as the Class-Aware Multi-Source Domain Adaptation algorithm based on a Reweighted Matrix Matching strategy (CAMSDA-RMM), have successfully addressed class shifts across multi-source medical image datasets (including chest X-ray) by leveraging moment matching [30]. Similarly, Domain-Adversarial Transfer Learning with Label Smoothing (DANN-LS) has been proposed to counteract domain shifts and label noise in tuberculosis classification on chest radiographs, specifically highlighting the risk of overconfident predictions caused by domain variations [31]. Musa et al. (2025) also utilized supervised adversarial domain adaptation to address cross-population shifts in chest X-rays, yet their evaluation remained confined to accuracy metrics (90-96%) without addressing calibration [2]. 

Despite these advanced domain adaptation strategies [2], [30], [31], none of them explicitly evaluate Expected Calibration Error (ECE) to guarantee clinical reliability. Furthermore, the adaptation processes in these studies often function as mathematical black-boxes without multi-layered anatomical clinical validation [10]. Other studies, such as the ensemble CNN and XAI approach proposed by Rajpoot et al. (2024) [6], utilize XAI techniques (Grad-CAM, LIME, SHAP) but fail to mathematically quantify the magnitude of the distribution shift (e.g., using Fréchet Radiomic Distance or Maximum Mean Discrepancy) across pneumonia domains. 

Therefore, a critical research gap persists: no existing study has systematically integrated the mathematical quantification of distribution shifts between COVID and post-COVID domains, evaluated the calibration reliability of deep learning models under such clinical shifts, and simultaneously validated model explainability through multiple layers of XAI techniques against true radiological ground truths.

To bridge this gap, this study proposes a novel Post-COVID Distribution-Aware Reliability Framework (PDARF). The core contributions of this research are:
1. The proposition of the PDARF, a pioneering framework that seamlessly integrates quantitative distribution shift analysis with multi-layered explainability evaluation.
2. The first quantitative comparative analysis utilizing Fréchet Radiomic Distance (FRD), Kullback-Leibler (KL) Divergence, and Maximum Mean Discrepancy (MMD) to measure distribution shifts across four distinct clinical pneumonia domains on chest X-rays.
3. A rigorous evaluation of Expected Calibration Error (ECE) to demonstrate the calibration reliability of various deep learning architectures, moving beyond standard accuracy metrics.
4. A multi-layer XAI validation pipeline incorporating Grad-CAM, LIME, and SHAP, quantitatively assessed for spatial overlap against expert radiological annotations.

By addressing these facets, this research provides a comprehensive blueprint for developing highly reliable, well-calibrated, and transparent deep learning models capable of navigating the complex radiological landscape of the post-COVID era.

## 2. Research Method

### 2.1. Dataset Acquisition and Domain Stratification

To construct clinically representative domains for the evaluation of distribution shifts, this study utilized two large-scale, publicly available chest X-ray datasets recognized for their rigorous curation and extensive use in high-impact literature [1]. 

The first source is the **COVID-19 Radiography Database**, curated collaboratively by Qatar University, Dhaka University, and international partners [28]. This dataset comprises 21,165 CXR images (299×299 pixels) and includes lung mask annotations. The second source is the **MIDRC-RICORD-1C dataset**, provided by the Medical Imaging and Data Resource Center (MIDRC) and the Society of Thoracic Radiology (STR) [29]. It contains 1,257 CXR images evaluated by subspecialist thoracic radiologists, specifically capturing diverse clinical appearances including atypical and residual post-COVID lung abnormalities.

To ensure a rigorous and unbiased evaluation of distribution shifts, a *balanced random sampling* strategy was implemented. Evaluating distribution shift metrics like FRD and MMD on highly imbalanced datasets can introduce severe statistical artifacts [1], [22]. Therefore, exactly 1,000 images were randomly sampled (using a fixed random seed of 42 for reproducibility) to form four distinct clinical domains (D1-D4), resulting in a total experimental cohort of 4,000 images:

| Domain | Deskripsi Klinis | Raw Dataset | Digunakan (Balanced) | Sumber |
|--------|-----------------|-------------|----------------------|--------|
| D1 | Normal (tidak ada temuan patologis) | 10.192 | 1.000 | COVID-19 Radiography DB (kelas: Normal) |
| D2 | Pneumonia non-COVID (Viral Pneumonia + Lung Opacity) | 7.357 | 1.000 (500 Viral + 500 Opacity) | COVID-19 Radiography DB (subsample acak) |
| D3 | COVID-19 Pneumonia (fase akut, GGO bilateral) | 3.616 | 1.000 | COVID-19 Radiography DB (kelas: COVID-19) |
| D4 | Post-COVID Pneumonia (fibrosis residual, ≥3 bulan) | 1.257 | 1.000 | MIDRC-RICORD-1C (subsample acak, seed=42) |
| **Total** | | **22.422** | **4.000** | |

The data within each domain was subsequently partitioned into training, validation, and testing sets following a standard 70:15:15 ratio. D4 serves primarily as the held-out target domain to evaluate model robustness against post-COVID distribution shifts.

### 2.2. The PDARF Architecture

The proposed Post-COVID Distribution-Aware Reliability Framework (PDARF) consists of three sequential modules: (1) Distribution Shift Quantification, (2) Multi-Architecture Reliability Evaluation, and (3) Multi-Layer Explainability Validation.

#### 2.2.1. Distribution Shift Quantification Module
Before training the classification models, the inherent dataset shift between the source domains (D1, D2, D3) and the target domain (D4) is mathematically quantified using three complementary metrics:

**1. Fréchet Radiomic Distance (FRD)**

An adaptation of the Fréchet Inception Distance (FID) tailored for medical imaging. FRD extracts radiomic features to calculate the Wasserstein-2 distance between the multivariate Gaussian approximations of two domains [3], [21]:

$$\text{FRD}(P_r, P_g) = \|\mu_r - \mu_g\|^2 + \text{Tr}\left(\Sigma_r + \Sigma_g - 2\left(\Sigma_r \Sigma_g\right)^{1/2}\right)$$

where $\mu_r$, $\Sigma_r$ and $\mu_g$, $\Sigma_g$ are the mean vectors and covariance matrices of the radiomic feature distributions of the reference domain and the compared domain, respectively. A higher FRD value indicates a greater distributional divergence between domains.

**2. Kullback-Leibler (KL) Divergence**

Applied to the distribution of deep latent features extracted prior to the classification layer. It measures the asymmetric probabilistic divergence between the source and target domains [1], [10]:

$$D_{KL}(P \| Q) = \sum_{x} P(x) \log \frac{P(x)}{Q(x)}$$

where $P(x)$ is the source domain distribution and $Q(x)$ is the target domain distribution over deep feature space $x$. To mitigate numerical instability caused by non-overlapping distributions, Laplace smoothing is applied prior to computation.

**3. Maximum Mean Discrepancy (MMD)**

Utilizing a Radial Basis Function (RBF) kernel, MMD maps the data into a Reproducing Kernel Hilbert Space (RKHS) to measure the distance between domain means without relying on Gaussian assumptions [22]:

$$\text{MMD}^2(P, Q) = \mathbb{E}_{x,x' \sim P}\left[k(x,x')\right] - 2\,\mathbb{E}_{x \sim P, y \sim Q}\left[k(x,y)\right] + \mathbb{E}_{y,y' \sim Q}\left[k(y,y')\right]$$

where $k(x, y) = \exp\left(-\|x - y\|^2 / 2\sigma^2\right)$ is the RBF kernel function and $\sigma$ is the bandwidth parameter. This is implemented via the DomainATM toolbox [23].

Additionally, t-Distributed Stochastic Neighbor Embedding (t-SNE) is employed to provide qualitative visual evidence of the feature space separation among the four domains [1].

#### 2.2.2. Multi-Architecture Reliability Evaluation Module
To evaluate the impact of the quantified distribution shifts on diagnostic performance, five state-of-the-art deep learning architectures were benchmarked: ResNet-50 (Baseline CNN), DenseNet-121 (Dense connectivity), EfficientNet-B3 (Compound scaling), VGG-16 (Classic deep CNN), and Vision Transformer (ViT-Base/16). 

All models were initialized with ImageNet pre-trained weights and fine-tuned on the combined source domains (D1-D3) using an identical training protocol (Adam optimizer, learning rate scheduling, and early stopping based on validation loss). The models were subsequently evaluated on the post-COVID domain (D4). 

The evaluation framework goes beyond traditional discriminative metrics (AUC-ROC, Sensitivity, Specificity) by integrating robustness metrics suitable for imbalanced testing scenarios, such as the Precision-Recall AUC and Matthews Correlation Coefficient (MCC) [20]. Most importantly, the framework calculates the **Expected Calibration Error (ECE)**. ECE partitions model predictions into $M$ equally spaced confidence bins and computes the weighted average of the absolute difference between the model's confidence and its actual accuracy within each bin [19], [20]:

$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

where $B_m$ is the set of samples falling into bin $m$, $n$ is the total number of samples, $\text{acc}(B_m)$ is the fraction of correctly classified samples in $B_m$, and $\text{conf}(B_m)$ is the mean predicted confidence of samples in $B_m$. A lower ECE value indicates a better-calibrated model. This directly quantifies the model's susceptibility to overconfidence when faced with post-COVID distribution shifts.

#### 2.2.3. Multi-Layer Explainability Validation Module
To ensure the models are not relying on spurious correlations (a common symptom of distribution shift), PDARF implements a hierarchical, multi-layer Explainable AI (XAI) pipeline:

**Layer 1 — Grad-CAM (Gradient-weighted Class Activation Mapping)**

Generates coarse spatial saliency maps by computing the gradients of the target class score $y^c$ with respect to the feature maps $A^k$ of the final convolutional layer [24]. The importance weight $\alpha_k^c$ for channel $k$ is computed as:

$$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k}$$

The final localization map is obtained by a weighted combination followed by a ReLU activation to retain only positive influence regions:

$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c \cdot A^k\right)$$

**Layer 2 — LIME (Local Interpretable Model-agnostic Explanations)**

Constructs an interpretable surrogate model $g$ around a specific prediction by perturbing superpixels, offering finer-grained structural explanations [26], [27]. The optimal surrogate is found by solving:

$$\xi(x) = \arg\min_{g \in G} \left[ \mathcal{L}(f, g, \pi_x) + \Omega(g) \right]$$

where $f$ is the original model, $\pi_x$ is a proximity kernel defining the local neighborhood of instance $x$, $\mathcal{L}$ is the fidelity loss measuring how well $g$ approximates $f$ locally, and $\Omega(g)$ is a complexity regularization term.

**Layer 3 — SHAP (SHapley Additive exPlanations)**

Provides theoretically grounded, attribution-based explanations derived from cooperative game theory, ensuring that feature importance adheres to axiomatic properties of efficiency, symmetry, dummy, and additivity [12], [17]. The Shapley value for feature $i$ is defined as:

$$\phi_i(f) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(|F| - |S| - 1)!}{|F|!} \left[ f(S \cup \{i\}) - f(S) \right]$$

where $F$ is the full set of features, $S$ is a subset excluding feature $i$, and $f(S)$ denotes the model output using only features in $S$.

**Quantitative XAI Validation**

Rather than relying solely on subjective visual inspection, PDARF validates the generated explanations quantitatively. The spatial overlap between XAI heatmaps and the ground-truth radiological annotations is computed using two complementary metrics [25]:

*Jensen-Shannon Divergence (JSD):*

$$\text{JSD}(P \| Q) = \frac{1}{2} D_{KL}(P \| M) + \frac{1}{2} D_{KL}(Q \| M), \quad M = \frac{P + Q}{2}$$

*Intersection over Union (IoU):*

$$\text{IoU} = \frac{|\text{Heatmap} \cap \text{Annotation}|}{|\text{Heatmap} \cup \text{Annotation}|}$$

A lower JSD and a higher IoU jointly confirm that the model's predictive attention aligns with genuine physiological abnormalities rather than domain-specific imaging artifacts.

### 2.3. Implementation details
All experiments are conducted using the PyTorch framework on high-performance computing clusters equipped with NVIDIA GPUs. The source code, trained model weights, and the scripts for the FRD and MMD calculations will be made publicly accessible upon publication to ensure full transparency and reproducibility of the PDARF framework.

---

## References
[1] Guan, H., & Liu, M. (2022). Domain Adaptation for Medical Image Analysis: A Survey. *IEEE Transactions on Biomedical Engineering*, 69(3), 1173–1185. https://doi.org/10.1109/TBME.2021.3117407

[2] Musa, A., et al. (2025). Addressing cross-population domain shift in chest X-ray classification through supervised adversarial domain adaptation. *Scientific Reports*, 14. https://doi.org/10.1038/s41598-025-95390-3

[3] Osuala, R., et al. (2024). Fréchet Radiomic Distance (FRD): A Versatile Metric for Comparing Medical Imaging Datasets. *arXiv:2412.01496*. https://arxiv.org/abs/2412.01496

[4] Elizondo, D., et al. (2022). Dealing with distribution mismatch in semi-supervised deep learning for COVID-19 detection using chest X-ray images. *Applied Soft Computing*, 123, 108983. https://doi.org/10.1016/j.asoc.2022.108983

[5] Wang, W., et al. (2023). Rethinking Maximum Mean Discrepancy for Visual Domain Adaptation. *IEEE Transactions on Neural Networks and Learning Systems*, 34(1), 264–277. https://doi.org/10.1109/TNNLS.2021.3093468

[6] Rajpoot, R., Gour, M., Jain, S., & Semwal, V.B. (2024). Integrated ensemble CNN and explainable AI for COVID-19 diagnosis from CT scan and X-ray images. *Scientific Reports*, 14, 24985. https://doi.org/10.1038/s41598-024-75915-y

[7] Sogancioglu, E., et al. (2024). Deep Learning for Pneumonia Detection in Chest X-ray Images: A Comprehensive Survey. *Journal of Imaging*, 10(8), 176. https://doi.org/10.3390/jimaging10080176

[8] Kamp, J.C., et al. (2023). Novel Insight into Pulmonary Fibrosis and Long COVID. *American Journal of Respiratory and Critical Care Medicine*. https://doi.org/10.1164/rccm.202212-2314LE

[10] Thiam, P., et al. (2023). Unsupervised domain adaptation for the detection of cardiomegaly in cross-domain chest X-ray images. *Frontiers in Artificial Intelligence*, 6, 1056422. https://doi.org/10.3389/frai.2023.1056422

[11] Meedeniya, D., et al. (2022). Chest X-ray analysis empowered with deep learning: A systematic review. *Applied Soft Computing*, 126, 109319. https://doi.org/10.1016/j.asoc.2022.109319

[12] van der Velden, B.H.M., et al. (2022). Explainable Artificial Intelligence (XAI) in Deep Learning-based Medical Image Analysis. *Medical Image Analysis*, 79, 102470. https://doi.org/10.1016/j.media.2022.102470

[13] He, B., Chen, Y., Zhu, D., & Xu, Z. (2024). Domain adaptation via Wasserstein distance and discrepancy metric for chest X-ray image classification. *Scientific Reports*, 14, 2690. https://doi.org/10.1038/s41598-024-53311-w

[14] Karampitsakos, T., et al. (2023). Post-COVID-19 interstitial lung disease: Insights from a machine learning radiographic model. *Frontiers in Medicine*, 9, 1083264. https://doi.org/10.3389/fmed.2022.1083264

[15] Ying, Z., et al. (2024). U-Net-based computed tomography quantification of viral pneumonia can predict fibrotic interstitial lung abnormalities at 3-month follow-up. *Frontiers in Medicine*, 11, 1435337. https://doi.org/10.3389/fmed.2024.1435337


[17] Borys, K., et al. (2023). Explainable AI in medical imaging: An overview for clinical practitioners — Saliency-based XAI approaches. *European Journal of Radiology*, 162, 110787. https://doi.org/10.1016/j.ejrad.2023.110787

[18] Borys, K., et al. (2023). Explainable AI in medical imaging: An overview for clinical practitioners — Beyond saliency-based XAI approaches. *European Journal of Radiology*, 162, 110786. https://doi.org/10.1016/j.ejrad.2023.110786

[19] Faghani, S., et al. (2023). Quantifying Uncertainty in Deep Learning of Radiologic Images. *Radiology*, 308, e222217. https://doi.org/10.1148/radiol.222217

[20] Rajaraman, S., Ganesan, P., & Antani, S. (2022). Deep learning model calibration for improving performance in class-imbalanced medical image classification tasks. *PLOS ONE*, 17(1), e0262838. https://doi.org/10.1371/journal.pone.0262838

[21] Woodland, M., et al. (2024). Feature Extraction for Generative Medical Imaging Evaluation: New Evidence Against an Evolving Trend. *arXiv:2311.13717*. https://arxiv.org/abs/2311.13717

[22] Wang, W., et al. (2023). [Sama dengan Ref. 5 — MMD for Domain Adaptation]

[23] Guan, H., & Liu, M. (2023). DomainATM: Domain adaptation toolbox for medical data analysis. *NeuroImage*, 268, 119863. https://doi.org/10.1016/j.neuroimage.2023.119863

[24] Shaziya, H. (2022). Explainable Deep Learning Through Grad-CAM and Feature Visualization for the Detection of COVID-19 in Chest X-ray Images. In *Smart Innovations in Communication and Computational Sciences* (pp. 33–43). Springer. https://doi.org/10.1007/978-981-16-5411-4_4

[25] Demir, U., & Unal, G. (2024). Evaluating the quality of visual explanations on chest X-ray images for thorax diseases classification. *Neural Computing and Applications*. https://doi.org/10.1007/s00521-024-09587-0

[26] Lee, H.C., & Lin, T.C. (2023). Deep Learning Algorithms with LIME and Similarity Distance Analysis on COVID-19 Chest X-ray Dataset. *International Journal of Environmental Research and Public Health*, 20(5), 4330. https://doi.org/10.3390/ijerph20054330

[27] Al-Qatf, M., et al. (2024). Local interpretable model-agnostic explanation approach for medical imaging analysis: A systematic literature review. *Computers in Biology and Medicine*, 184. https://doi.org/10.1016/j.compbiomed.2024.109316

[28] Chowdhury, M.E.H., Rahman, T., Khandakar, A., et al. (2020). Can AI help in screening viral and COVID-19 pneumonia? *IEEE Access*, 8, 132665–132676. https://doi.org/10.1109/ACCESS.2020.3010287 — Dataset: https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database

[29] Tsai, E.B., et al. (2021). The RSNA International COVID-19 Open Radiology Database (RICORD). *Radiology*, 299(1), E204–E213. https://doi.org/10.1148/radiol.2021203957 — Dataset (MIDRC-RICORD-1C): https://www.cancerimagingarchive.net/collection/midrc-ricord-1c/

[30] Zhang, H., et al. (2025). Class-aware multi-source domain adaptation algorithm for medical image analysis using reweighted matrix matching strategy. *PLoS One*, 20(7), e0323676. https://doi.org/10.1371/journal.pone.0323676

[31] Karule, K. P., et al. (2025). Leveraging transfer learning techniques for automated tuberculosis classification on chest X-rays. *Indian Journal of Tuberculosis*, in press. https://doi.org/10.1016/j.ijtb.2025.11.015
