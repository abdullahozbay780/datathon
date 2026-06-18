# 🏆 BTK Datathon 2026 — Career Success Score Tahmin Modeli

Bu proje, **BTK Datathon 2026** yarışması için geliştirilmiş bir makine öğrenimi çözümüdür. Amacı, öğrenci profillerine ve mentor geri bildirimlerine dayanarak `career_success_score` değerini tahmin etmektir.

---

## 📁 Proje Yapısı

```
datathon2026/
├── kaggle.py          # Ana model dosyası (tüm pipeline burada)
├── train (7).csv      # Eğitim verisi
├── test_x.csv         # Test verisi (tahmin yapılacak)
└── README.md
```

---

## 🚀 Kaggle'da Çalıştırma

> Bu script GPU gerektirdiğinden doğrudan Kaggle Notebook ortamında çalıştırılması önerilir.

### Adımlar

1. **Kaggle Notebook** aç → `Settings > Accelerator > GPU T4 x2` seç
2. **Internet erişimini** aç: `Settings > Internet > On`
3. Gerekli kütüphaneleri yükle:
   ```bash
   !pip install sentence-transformers catboost -q
   ```
4. `kaggle.py` dosyasını Notebook'a yükle ve çalıştır.

### Çıktı

`/kaggle/working/submission_final.csv` dosyası oluşturulur. Bu dosya `student_id` ve `career_success_score` sütunlarını içerir.

---

## 🧠 Model Mimarisi

### 1. NLP Özellikleri (Mentor Feedback)
- **Sentence Transformer** — `paraphrase-multilingual-MiniLM-L12-v2` modeli ile Türkçe metin embedding'leri (PCA ile 50 boyuta indirgeme)
- **TF-IDF Meta Feature** — Word (1-3gram) + Char (3-5gram) TF-IDF + Ridge regresyon ile OOF meta özellik üretimi
- **Data-driven Sentiment** — TF-IDF + Ridge ile eğitim verisinden otomatik pozitif/negatif kelime çıkarımı
- **Kural tabanlı özellikler** — Cümle duygu analizi, eylem/potansiyel fiil oranı, olumsuz taviz (concession) kalıpları

### 2. Feature Engineering
| Özellik Grubu | Açıklama |
|---|---|
| `avg_tech_score` | 9 teknik skor ortalaması |
| `top3_tech_avg` | En yüksek 3 teknik skor ortalaması |
| `avg_soft_score` | İletişim, takım çalışması, liderlik, sunum |
| `experience_score` | Staj, hackathon, proje ağırlıklı deneyim skoru |
| `github_activity` | Repo sayısı × (ortalama yıldız + 1) |
| `career_readiness` | LinkedIn + CV + Portföy ortalaması |
| `power_score` | Role ağırlıklı bileşik skor (ana tahmin kılavuzu) |
| `role_weighted_score` | Role'e özgü Ridge ile öğrenilmiş ağırlıklı skor |

### 3. Encoding
- **Bayesian Target Encoding** — `(department, target_role)` çifti için fold-safe smoothed encoding; `smooth_k` OOF grid search ile otomatik optimize edilir
- **Ordinal Encoding** — Kategorik sütunlar için

### 4. Ensemble Modeller
| Model | Çerçeve |
|---|---|
| LightGBM | `lgb.LGBMRegressor` |
| XGBoost | `xgb.XGBRegressor` |
| CatBoost | `CatBoostRegressor` |

- Her model için **5-Fold KFold** çapraz doğrulama
- **2 farklı rejim**: `normal` (standart parametreler) ve `robust` (daha güçlü regularization + %5 hedef gürültüsü)
- **3 seed** (42, 123, 777) ile seed ensemble
- Model ağırlıkları **SLSQP optimizasyonu** ile OOF MSE'yi minimize edecek şekilde belirlenir
- En iyi strateji (all_normal / all_robust / 50-50 blend) OOF MSE'ye göre otomatik seçilir

### 5. Son Düzeltme
- **Role-based residual correction** — Her `target_role` için kalıntı (residual) ortalaması hesaplanır, tahminlere `alpha=0.8` ile eklenir. OOF'ta iyileştirme varsa uygulanır.

---

## 📊 Hedef Değişken

`career_success_score` — 0 ile 100 arasında sürekli bir başarı skoru. Tahminler `np.clip(preds, 0, 100)` ile bu aralığa sınırlandırılır.

---

## 📦 Bağımlılıklar

```
numpy
pandas
scipy
scikit-learn
lightgbm
xgboost
catboost
sentence-transformers
torch  # GPU desteği için
```

---

## ✍️ Notlar

- Script Kaggle dışında da çalıştırılabilir; ancak `device='cuda'` kontrolü otomatik yapılır, GPU yoksa CPU kullanılır.
- `train_path` ve `test_path` argümanlarını yerel çalıştırmada güncellemek gerekir.
- `n_emb=50` parametresi ile embedding boyutu değiştirilebilir.
