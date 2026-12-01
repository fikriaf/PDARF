# 6_Model

Bobot model terlatih. Berkas `.pth` tidak masuk riwayat git (batas 100 MB/berkas) — tersedia di [Releases v1.0.0](https://github.com/fikriaf/Penelitian-Karya-Akhir-Fikri/releases/tag/v1.0.0).

```bash
gh release download v1.0.0 --pattern '*.pth' --dir 6_Model
```

| Berkas | Ukuran | Keterangan |
|---|---|---|
| `resnet50_best.pth` | 94 MB | Model utama |
| `densenet121_best.pth` | 28 MB | Model utama |
| `efficientnet_b3_best.pth` | 43 MB | Model utama |
| `vgg16_best.pth` | 537 MB | Model utama |
| `vit_b_16_best.pth` | 343 MB | Model utama |
| `ablasi/resnet50_kmeans.pth` | 94 MB | Ablasi K-Means radiomik |
| `ablasi/resnet50_random.pth` | 94 MB | Ablasi random sampling |

Checkpoint = epoch dengan validasi terbaik. Protokol v6: early stopping pada validation loss (patience 7; ResNet-50 berhenti di epoch 18), lr 5e-5, weight decay 1e-5, 5 epoch warmup, gradient clipping 1.0, input 299×299, 4 kelas.

| Kebutuhan | Berkas |
|---|---|
| Arsitektur dan hyperparameter | `../4_Kode_Eksperimen/notebook/PDARF_v6_utama.ipynb` |
| Reproduksi pelatihan | `../4_Kode_Eksperimen/pipeline/03_train_models.py` |

```python
import torch, torchvision
m = torchvision.models.resnet50(weights=None)
m.load_state_dict(torch.load("6_Model/resnet50_best.pth", map_location="cpu"))
```
