"""
BTK Datathon 2026 - final versiyon
Kaggle'da çalıştırma:
  1. Settings > Accelerator > GPU T4 x2
  2. Internet > On
  3.!pip install sentence-transformers catboost -q
"""

import argparse
import re
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import hstack, csr_matrix
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

# ─── NLP FEATURES ─────────────────────────────────────────────────────────────
CONCESSION_WORDS = ['ancak', 'ama', 'fakat', 'bununla birlikte', 'buna karşın',
                    'ne var ki', 'olmakla birlikte', 'öte yandan', 'yine de',
                    'rağmen', 'karşın', 'halbuki']
PROVEN_ACTION_PATTERNS = [
    r'\w+(dı|di|du|dü|tı|ti|tu|tü)\b',
    r'\w+(miş|mış|muş|müş)\b',
    r'(kazandı|başardı|tamamladı|geliştirdi|oluşturdu|sergiledi|katkıda bulundu|gösterdi)',
]
POTENTIAL_PATTERNS = [
    r'\w+(abilir|ebilir)\b',
    r'\w+(acak|ecek|acaktır|ecektir)\b',
    r'(potansiyel|potansiyeli|potansiyelini|ilerleyebilir|gelişebilir|sağlayabilir|ulaşabilir)',
]
POS_SIGNALS = ['etkileyici', 'dikkat çekici', 'öne çıkıyor', 'güçlü bir zemin',
               'sağlam bir temel', 'değerli katkı', 'önemli bir potansiyel',
               'yüksek kalite', 'başarıyla', 'aktif katkı', 'çok yönlü',
               'rekabetçi', 'güçlü profil', 'kanıtlıyor', 'sergiledi',
               'tamamladı', 'oluşturdu', 'pekişiyor', 'dikkat çeken']
NEG_SIGNALS = ['gerekiyor', 'gerekebilir', 'geliştirmesi gerek', 'eksiklik',
               'ihtiyaç duy', 'faydalı olacak', 'yönelmesi', 'odaklanması',
               'daha fazla', 'kısıtlamış', 'etkiliyor', 'gözlemleniyor',
               'görülüyor', 'açık', 'dikkat çekici bir eksik']


def learn_sentiment_words(texts_train, y_train, top_n=15):
    """
    TF-IDF + Ridge ile train'deki mentor metinlerinden en güçlü pozitif/negatif
    n-gram'ları otomatik çıkar. Manuel kelime listeleri yerine veri-odaklı.
    """
    vec = TfidfVectorizer(analyzer='word', ngram_range=(1,2), max_features=2000,
                          min_df=5, sublinear_tf=True)
    X = vec.fit_transform(texts_train)
    ridge = Ridge(alpha=10.0)
    ridge.fit(X, y_train)

    coef = pd.Series(ridge.coef_, index=vec.get_feature_names_out())
    pos_words = coef.nlargest(top_n).index.tolist()
    neg_words = coef.nsmallest(top_n).index.tolist()
    return pos_words, neg_words


def extract_nlp_features(df, pos_words=None, neg_words=None, concession_words=None):
    text = df['mentor_feedback_text'].fillna('')
    feats = pd.DataFrame(index=df.index)
    feats['nlp_text_len'] = text.str.len()
    feats['nlp_word_count'] = text.str.split().str.len()
    feats['nlp_sentence_count'] = text.str.count(r'[.!?]')

    # Data-driven kelimeler verilmediyse manuel listelere düş
    _pos = pos_words if pos_words is not None else POS_SIGNALS
    _neg = neg_words if neg_words is not None else NEG_SIGNALS
    _concession = concession_words if concession_words is not None else CONCESSION_WORDS

    def sentence_sentiment(t):
        sentences = re.split(r'[.!?]', t)
        pos, neg = 0, 0
        for s in sentences:
            s = s.lower()
            if any(w in s for w in _pos) and not any(w in s for w in _neg):
                pos += 1
            elif any(w in s for w in _neg) and not any(w in s for w in _pos):
                neg += 1
        return pos, neg

    sd = text.apply(sentence_sentiment)
    feats['nlp_pos_sentences'] = sd.apply(lambda x: x[0])
    feats['nlp_neg_sentences'] = sd.apply(lambda x: x[1])
    feats['nlp_pos_sentence_ratio'] = feats['nlp_pos_sentences'] / (feats['nlp_sentence_count'] + 1)
    feats['nlp_neg_sentence_ratio'] = feats['nlp_neg_sentences'] / (feats['nlp_sentence_count'] + 1)
    feats['nlp_sentiment_balance'] = (feats['nlp_pos_sentences'] - feats['nlp_neg_sentences']) / (feats['nlp_sentence_count'] + 1)
    feats['nlp_concession_count'] = text.apply(
        lambda t: sum(1 for w in _concession if w in t.lower()))

    def concession_followed_by_negative(t):
        t_lower = t.lower()
        count = 0
        for w in _concession:
            idx = t_lower.find(w)
            if idx != -1 and any(n in t_lower[idx:idx+120] for n in _neg):
                count += 1
        return count
    feats['nlp_concession_negative'] = text.apply(concession_followed_by_negative)

    def count_pattern(t, patterns):
        return sum(len(re.findall(p, t.lower())) for p in patterns)
    feats['nlp_proven_action_count'] = text.apply(lambda t: count_pattern(t, PROVEN_ACTION_PATTERNS))
    feats['nlp_potential_count'] = text.apply(lambda t: count_pattern(t, POTENTIAL_PATTERNS))
    feats['nlp_proven_vs_potential'] = feats['nlp_proven_action_count'] / (feats['nlp_potential_count'] + 1)

    topics = {
        'mentions_ml':               ['makine öğrenimi', 'yapay zeka', 'ai mühendis'],
        'mentions_project_quality':  ['proje kalitesi', 'yüksek kalite', 'kaliteli proje'],
        'mentions_communication':    ['iletişim', 'sunum', 'takım içinde'],
        'mentions_leadership':       ['liderlik', 'lider', 'ekip yönet'],
        'mentions_positive_overall': ['güçlü bir profil', 'sağlam bir zemin', 'değerli katkı',
                                      'potansiyelinin büyük', 'etkileyici bir gelişim'],
    }
    for key, kws in topics.items():
        feats[f'nlp_{key}'] = text.apply(lambda t: int(any(k in t.lower() for k in kws)))
    return feats


# ─── ROLE FEATURES (data-driven, fold-safe) ──────────────────────────────────
ALL_TECH_COLS = ['coding_score', 'problem_solving_score', 'data_structures_score',
                 'sql_score', 'machine_learning_score', 'backend_score',
                 'frontend_score', 'cloud_score', 'devops_score', 'communication_score']


def learn_role_weights(train_df, target_col, tech_cols=ALL_TECH_COLS, alpha=10.0):
    """
    Her target_role için Ridge regresyonu ile o role özgü beceri ağırlıklarını öğren.
    Negatif katsayılar sıfırlanır, kalanlar normalize edilir (toplam=1).
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    role_weights = {}
    for role in train_df['target_role'].unique():
        subset = train_df[train_df['target_role'] == role]
        if len(subset) < 30:
            # Çok az veri — eşit ağırlık ver
            w = np.ones(len(tech_cols)) / len(tech_cols)
            role_weights[role] = dict(zip(tech_cols, w))
            continue

        X = StandardScaler().fit_transform(subset[tech_cols])
        y = subset[target_col]
        ridge = Ridge(alpha=alpha)
        ridge.fit(X, y)
        coef = ridge.coef_.copy()
        coef[coef < 0] = 0
        if coef.sum() > 0:
            coef = coef / coef.sum()
        else:
            coef = np.ones(len(tech_cols)) / len(tech_cols)
        role_weights[role] = dict(zip(tech_cols, coef))
    return role_weights


def add_role_features(df, role_weights):
    def role_weighted_score(row):
        weights = role_weights.get(row['target_role'], {})
        if not weights:
            return row[ALL_TECH_COLS].mean()
        return sum(row[col] * w for col, w in weights.items())

    def role_focus_ratio(row):
        weights = role_weights.get(row['target_role'], {})
        if not weights:
            return 1.0
        # En yüksek ağırlıklı 3 beceriyi "core" say
        top_cols = sorted(weights, key=weights.get, reverse=True)[:3]
        non_core_cols = [c for c in ALL_TECH_COLS if c not in top_cols]
        core_avg = sum(row[c] * weights[c] for c in top_cols) / sum(weights[c] for c in top_cols)
        non_core_avg = row[non_core_cols].mean() if non_core_cols else core_avg
        return core_avg / (non_core_avg + 1e-6)

    df['role_weighted_score'] = df.apply(role_weighted_score, axis=1)
    df['role_focus_ratio'] = df.apply(role_focus_ratio, axis=1)
    df['role_vs_general_gap'] = df['role_weighted_score'] - df[ALL_TECH_COLS].mean(axis=1)
    return df


# ─── FEATURE ENGINEERING ──────────────────────────────────────────────────────
def engineer_features(df, role_weights):
    df = df.copy()
    tech_cols = ['coding_score', 'problem_solving_score', 'data_structures_score',
                 'sql_score', 'machine_learning_score', 'backend_score',
                 'frontend_score', 'cloud_score', 'devops_score']
    df['avg_tech_score'] = df[tech_cols].mean(axis=1)
    df['top3_tech_avg'] = df[tech_cols].apply(lambda r: r.nlargest(3).mean(), axis=1)
    soft_cols = ['communication_score', 'teamwork_score', 'leadership_score', 'presentation_score']
    df['avg_soft_score'] = df[soft_cols].mean(axis=1)
    df['avg_interview_score'] = df[['technical_interview_score', 'hr_interview_score']].mean(axis=1)
    df['total_projects'] = df['real_client_project_count'] + df['freelance_project_count']
    df['experience_score'] = (df['internship_count'] * 2 +
                               df['internship_duration_months'].fillna(0) * 0.5 +
                               df['hackathon_count'] + df['hackathon_awards'] * 2)
    df['hackathon_win_rate'] = df['hackathon_awards'] / (df['hackathon_count'] + 1)
    df['github_activity'] = df['github_repo_count'] * (df['github_avg_stars'].fillna(0) + 1)
    df['github_total_stars'] = df['github_repo_count'] * df['github_avg_stars'].fillna(0)
    port_med = df['portfolio_score'].median()
    li_med = df['linkedin_profile_score'].median()
    df['career_readiness'] = (df['linkedin_profile_score'].fillna(li_med) +
                               df['cv_quality_score'] +
                               df['portfolio_score'].fillna(port_med)) / 3
    df['interview_conversion_rate'] = df['interviews_attended'] / (df['applications_sent'] + 1)
    df['academic_score'] = df['cgpa'] * 10 - df['failed_courses_count'] * 2
    df['years_to_grad'] = df['graduation_year'] - df['application_year']
    df['education_investment'] = df['certification_count'] + df['bootcamp_count']
    df = add_role_features(df, role_weights)
    df['power_score'] = (df['role_weighted_score'] * 0.30 +
                          df['project_quality_score'] * 0.25 +
                          df['technical_interview_score'] * 0.20 +
                          df['avg_soft_score'] * 0.15 +
                          df['career_readiness'] * 0.10)
    return df


# ─── SENTENCE TRANSFORMER EMBEDDINGS ──────────────────────────────────────────
def build_sentence_embeddings(texts_train, texts_test, n_components=50):
    """
    Türkçe destekli multilingual model ile embedding üret.
    PCA ile 50 boyuta indir.
    Train üzerinde fit, test'e transform (leakage yok).
    """
    print("Sentence transformer yükleniyor...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

    print("Train embeddings üretiliyor...")
    emb_train = model.encode(texts_train.tolist(), batch_size=128,
                              show_progress_bar=True, device='cuda'
                              if __import__('torch').cuda.is_available() else 'cpu')

    print("Test embeddings üretiliyor...")
    emb_test = model.encode(texts_test.tolist(), batch_size=128,
                             show_progress_bar=True, device='cuda'
                             if __import__('torch').cuda.is_available() else 'cpu')

    print(f"Embedding boyutu: {emb_train.shape[1]} → PCA ile {n_components}'e indiriliyor...")
    scaler = StandardScaler()
    emb_train_scaled = scaler.fit_transform(emb_train)
    emb_test_scaled  = scaler.transform(emb_test)

    pca = PCA(n_components=n_components, random_state=42)
    emb_train_pca = pca.fit_transform(emb_train_scaled)
    emb_test_pca  = pca.transform(emb_test_scaled)

    explained = pca.explained_variance_ratio_.sum()
    print(f"PCA explained variance: {explained:.3f}")

    cols = [f'emb_{i}' for i in range(n_components)]
    df_train = pd.DataFrame(emb_train_pca, columns=cols)
    df_test  = pd.DataFrame(emb_test_pca,  columns=cols)
    return df_train, df_test


# ─── TF-IDF META FEATURE ──────────────────────────────────────────────────────
def build_tfidf_meta(texts_train, y_train, texts_test, kf,
                     extra_train=None, extra_test=None, word_weight=None):
    """
    word_weight=None ise: ilk fold üzerinde word/char ağırlığı otomatik optimize edilir
    (OOF tabanlı grid search), sonra tüm fold'larda o ağırlık kullanılır.
    """
    from scipy.sparse import hstack, csr_matrix
    oof = np.zeros(len(texts_train))
    test_preds = np.zeros(len(texts_test))

    fold_preds_w = []  # her fold için word-ridge val tahminleri
    fold_preds_c = []  # her fold için char-ridge val tahminleri
    fold_val_idx = []
    fold_test_w  = []
    fold_test_c  = []

    for fold, (tr_idx, val_idx) in enumerate(kf.split(texts_train)):
        tr_t, val_t = texts_train.iloc[tr_idx], texts_train.iloc[val_idx]

        vec_w = TfidfVectorizer(analyzer='word', ngram_range=(1,3), max_features=3000, min_df=3, sublinear_tf=True)
        Xw_tr = vec_w.fit_transform(tr_t)
        Xw_val = vec_w.transform(val_t)
        Xw_te  = vec_w.transform(texts_test)

        vec_c = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), max_features=3000, min_df=3, sublinear_tf=True)
        Xc_tr = vec_c.fit_transform(tr_t)
        Xc_val = vec_c.transform(val_t)
        Xc_te  = vec_c.transform(texts_test)

        if extra_train is not None:
            ex_tr  = csr_matrix(extra_train.iloc[tr_idx].values)
            ex_val = csr_matrix(extra_train.iloc[val_idx].values)
            ex_te  = csr_matrix(extra_test.values)
            Xw_tr  = hstack([Xw_tr,  ex_tr]);  Xw_val = hstack([Xw_val, ex_val]); Xw_te = hstack([Xw_te, ex_te])
            Xc_tr  = hstack([Xc_tr,  ex_tr]);  Xc_val = hstack([Xc_val, ex_val]); Xc_te = hstack([Xc_te, ex_te])

        rw = Ridge(alpha=10.0).fit(Xw_tr, y_train.iloc[tr_idx])
        rc = Ridge(alpha=10.0).fit(Xc_tr, y_train.iloc[tr_idx])

        fold_preds_w.append(rw.predict(Xw_val))
        fold_preds_c.append(rc.predict(Xc_val))
        fold_val_idx.append(val_idx)
        fold_test_w.append(rw.predict(Xw_te))
        fold_test_c.append(rc.predict(Xc_te))

    # ── word_weight'i OOF üzerinden optimize et ───────────────────────────────
    if word_weight is None:
        all_val_idx = np.concatenate(fold_val_idx)
        all_w = np.concatenate(fold_preds_w)
        all_c = np.concatenate(fold_preds_c)
        y_val_all = y_train.values[all_val_idx]

        best_ww, best_mse = 0.5, np.inf
        for ww in np.arange(0.0, 1.01, 0.05):
            blend = ww * all_w + (1 - ww) * all_c
            mse = mean_squared_error(y_val_all, blend)
            if mse < best_mse:
                best_mse, best_ww = mse, ww
        word_weight = best_ww
        print(f"  TF-IDF word_weight optimize edildi: {word_weight:.2f} (OOF MSE={best_mse:.4f})")

    # ── Final oof ve test_preds ───────────────────────────────────────────────
    for val_idx, pw, pc, tw, tc in zip(fold_val_idx, fold_preds_w, fold_preds_c, fold_test_w, fold_test_c):
        oof[val_idx] = word_weight * pw + (1 - word_weight) * pc
        test_preds  += (word_weight * tw + (1 - word_weight) * tc) / kf.n_splits

    return oof, test_preds


# ─── BAYESIAN TARGET ENCODING (data-driven smoothing) ─────────────────────────
def build_dept_role_enc(train_df, test_df, kf, target_col, smooth_k=None):
    """
    smooth_k=None ise: OOF üzerinden grid search ile en iyi smoothing
    parametresi otomatik bulunur.
    """
    global_mean = train_df[target_col].mean()

    def compute(k):
        oof = np.zeros(len(train_df))
        test_enc = np.zeros(len(test_df))
        for fold, (tr_idx, val_idx) in enumerate(kf.split(train_df)):
            fold_train = train_df.iloc[tr_idx]
            stats = fold_train.groupby(['department', 'target_role'])[target_col].agg(['mean', 'count'])

            def smoothed_enc(dept, role):
                key = (dept, role)
                if key in stats.index:
                    n = stats.loc[key, 'count']
                    return (n * stats.loc[key, 'mean'] + k * global_mean) / (n + k)
                return global_mean

            oof[val_idx]  = train_df.iloc[val_idx].apply(lambda r: smoothed_enc(r['department'], r['target_role']), axis=1).values
            test_enc     += test_df.apply(lambda r: smoothed_enc(r['department'], r['target_role']), axis=1).values / kf.n_splits
        return oof, test_enc

    if smooth_k is None:
        best_k, best_mse, best_result = 10, np.inf, None
        for k in [1, 3, 5, 10, 20, 30, 50, 100]:
            oof, test_enc = compute(k)
            # Bu enc'in tek başına target'a olan uyumu (lower MSE = grup ortalamasına daha yakın)
            mse = mean_squared_error(train_df[target_col], oof)
            if mse < best_mse:
                best_mse, best_k, best_result = mse, k, (oof, test_enc)
        print(f"  dept_role_target_enc smooth_k optimize edildi: {best_k} (OOF MSE={best_mse:.4f})")
        return best_result

    return compute(smooth_k)


# ─── MODEL TRAINING ───────────────────────────────────────────────────────────
def train_models(X, y, X_test, kf, seed, regime='normal'):
    """
    regime='normal' : v11 parametreleri
    regime='robust' : daha agresif regularization + hafif target gürültüsü
                       (test setinin train'den daha gürültülü olabileceği
                       varsayımıyla, modelin train'e az güvenmesi sağlanır)
    """
    if regime == 'normal':
        lgb_params = {
            'objective': 'regression', 'metric': 'mse', 'n_estimators': 2000,
            'learning_rate': 0.03, 'num_leaves': 64, 'min_child_samples': 40,
            'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 5,
            'lambda_l1': 1.0, 'lambda_l2': 1.0, 'verbose': -1, 'random_state': seed
        }
        xgb_params = {
            'objective': 'reg:squarederror', 'n_estimators': 2000, 'learning_rate': 0.03,
            'max_depth': 5, 'min_child_weight': 40, 'subsample': 0.8, 'colsample_bytree': 0.8,
            'reg_alpha': 1.0, 'reg_lambda': 1.0, 'random_state': seed,
            'tree_method': 'hist', 'verbosity': 0, 'early_stopping_rounds': 100
        }
        cat_params = {
            'iterations': 2000, 'learning_rate': 0.03, 'depth': 6,
            'l2_leaf_reg': 3.0, 'min_data_in_leaf': 40,
            'loss_function': 'RMSE', 'eval_metric': 'RMSE',
            'random_seed': seed, 'verbose': False, 'early_stopping_rounds': 100
        }
        noise_std = 0.0
    else:  # robust
        lgb_params = {
            'objective': 'regression', 'metric': 'mse', 'n_estimators': 2000,
            'learning_rate': 0.025, 'num_leaves': 32, 'min_child_samples': 80,
            'feature_fraction': 0.7, 'bagging_fraction': 0.7, 'bagging_freq': 5,
            'lambda_l1': 3.0, 'lambda_l2': 3.0, 'verbose': -1, 'random_state': seed
        }
        xgb_params = {
            'objective': 'reg:squarederror', 'n_estimators': 2000, 'learning_rate': 0.025,
            'max_depth': 4, 'min_child_weight': 80, 'subsample': 0.7, 'colsample_bytree': 0.7,
            'reg_alpha': 3.0, 'reg_lambda': 3.0, 'random_state': seed,
            'tree_method': 'hist', 'verbosity': 0, 'early_stopping_rounds': 100
        }
        cat_params = {
            'iterations': 2000, 'learning_rate': 0.025, 'depth': 5,
            'l2_leaf_reg': 9.0, 'min_data_in_leaf': 80,
            'loss_function': 'RMSE', 'eval_metric': 'RMSE',
            'random_seed': seed, 'verbose': False, 'early_stopping_rounds': 100
        }
        noise_std = y.std() * 0.05  # %5'lik gürültü, sadece train fold'larına

    oof_lgb = np.zeros(len(X)); oof_xgb = np.zeros(len(X)); oof_cat = np.zeros(len(X))
    test_lgb = np.zeros(len(X_test)); test_xgb = np.zeros(len(X_test)); test_cat = np.zeros(len(X_test))
    rng = np.random.RandomState(seed)

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
        Xtr, Xval = X.iloc[tr_idx], X.iloc[val_idx]
        ytr, yval = y.iloc[tr_idx], y.iloc[val_idx]

        ytr_train = ytr + rng.normal(0, noise_std, len(ytr)) if noise_std > 0 else ytr

        m = lgb.LGBMRegressor(**lgb_params)
        m.fit(Xtr, ytr_train, eval_set=[(Xval, yval)],
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
        oof_lgb[val_idx] = m.predict(Xval); test_lgb += m.predict(X_test) / kf.n_splits

        m = xgb.XGBRegressor(**xgb_params)
        m.fit(Xtr, ytr_train, eval_set=[(Xval, yval)], verbose=False)
        oof_xgb[val_idx] = m.predict(Xval); test_xgb += m.predict(X_test) / kf.n_splits

        m = CatBoostRegressor(**cat_params)
        m.fit(Xtr, ytr_train, eval_set=(Xval, yval))
        oof_cat[val_idx] = m.predict(Xval); test_cat += m.predict(X_test) / kf.n_splits

    def blend_mse(w):
        return mean_squared_error(y, w[0]*oof_lgb + w[1]*oof_xgb + w[2]*oof_cat)
    best = None
    for w0 in [(0.33,0.33,0.34),(0.5,0.3,0.2),(0.2,0.5,0.3),(0.2,0.2,0.6)]:
        res = minimize(blend_mse, w0, method='SLSQP',
                       bounds=[(0,1)]*3, constraints={'type':'eq','fun':lambda w: w.sum()-1})
        if best is None or res.fun < best.fun:
            best = res
    w = best.x
    oof_blend  = w[0]*oof_lgb  + w[1]*oof_xgb  + w[2]*oof_cat
    test_blend = w[0]*test_lgb + w[1]*test_xgb + w[2]*test_cat
    print(f"  seed={seed} regime={regime} | blend={w[0]:.2f}/{w[1]:.2f}/{w[2]:.2f} | OOF MSE={mean_squared_error(y, oof_blend):.4f}")
    return oof_blend, test_blend


def main(test_path, output_path, train_path='train.csv', n_emb=50):
    TARGET   = 'career_success_score'
    cat_cols = ['department', 'university_tier', 'target_role', 'hobby', 'preferred_social_media_platform']
    SEEDS    = [42, 123, 777]

    train = pd.read_csv(train_path)
    test  = pd.read_csv(test_path)
    print(f"Train: {train.shape}, Test: {test.shape}")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # ── Sentence embeddings ───────────────────────────────────────────────────
    texts_tr = train['mentor_feedback_text'].fillna('')
    texts_te = test['mentor_feedback_text'].fillna('')
    emb_train, emb_test = build_sentence_embeddings(texts_tr, texts_te, n_components=n_emb)
    train = pd.concat([train.reset_index(drop=True), emb_train], axis=1)
    test  = pd.concat([test.reset_index(drop=True),  emb_test],  axis=1)
    print(f"Embeddings eklendi: {n_emb} feature")

    # ── NLP features (data-driven sentiment words) ───────────────────────────
    print("Sentiment kelimeleri öğreniliyor (TF-IDF + Ridge, data-driven)...")
    pos_words, neg_words = learn_sentiment_words(texts_tr, train[TARGET], top_n=15)
    print(f"  Pozitif (top 5): {pos_words[:5]}")
    print(f"  Negatif (top 5): {neg_words[:5]}")
    # Concession kelimeleri dilbilimsel sabit kalır (ancak/ama/fakat) - bunlar
    # Türkçe'nin yapısal bağlaçları, veri-odaklı öğrenmeye gerek yok
    nlp_train = extract_nlp_features(train, pos_words=pos_words, neg_words=neg_words)
    nlp_test  = extract_nlp_features(test,  pos_words=pos_words, neg_words=neg_words)
    ridge_extra_cols = ['nlp_concession_count', 'nlp_concession_negative',
                        'nlp_proven_vs_potential', 'nlp_sentiment_balance']
    extra_train = nlp_train[ridge_extra_cols].fillna(0)
    extra_test  = nlp_test[ridge_extra_cols].fillna(0)

    # ── TF-IDF meta ───────────────────────────────────────────────────────────
    print("\nTF-IDF meta hesaplanıyor (word + char + NLP extra)...")
    oof_tfidf, test_tfidf = build_tfidf_meta(
        texts_tr, train[TARGET], texts_te, kf,
        extra_train=extra_train, extra_test=extra_test
    )
    train['nlp_tfidf_pred'] = oof_tfidf
    test['nlp_tfidf_pred']  = test_tfidf
    print(f"TF-IDF OOF MSE: {mean_squared_error(train[TARGET], oof_tfidf):.4f}")

    # ── Feature engineering ───────────────────────────────────────────────────
    train = pd.concat([train, nlp_train], axis=1)
    test  = pd.concat([test,  nlp_test],  axis=1)

    # Data-driven role weights — train'den öğren (target_role + tech skorları)
    print("Role weights öğreniliyor (Ridge, data-driven)...")
    role_weights = learn_role_weights(train, TARGET)
    for role, w in role_weights.items():
        top2 = sorted(w.items(), key=lambda x: -x[1])[:2]
        print(f"  {role:25s} → {top2}")

    train = engineer_features(train, role_weights)
    test  = engineer_features(test, role_weights)

    # ── Bayesian dept_role_target_enc ─────────────────────────────────────────
    print("dept_role_target_enc (Bayesian, fold-safe)...")
    oof_dr, test_dr = build_dept_role_enc(train, test, kf, TARGET, smooth_k=None)
    train['dept_role_target_enc'] = oof_dr
    test['dept_role_target_enc']  = test_dr

    enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    train[cat_cols] = enc.fit_transform(train[cat_cols].astype(str))
    test[cat_cols]  = enc.transform(test[cat_cols].astype(str))

    drop_cols    = ['student_id', 'mentor_feedback_text', TARGET]
    feature_cols = [c for c in train.columns if c not in drop_cols and c in test.columns]
    X, y   = train[feature_cols], train[TARGET]
    X_test = test[feature_cols]
    print(f"Toplam feature sayısı: {len(feature_cols)}")

    # ── Seed ensemble: normal + robust regime, 4 strateji karşılaştır ────────
    print(f"\n=== Seed Ensemble ({SEEDS}) — normal vs robust ===")
    all_oof_n = []; all_test_n = []
    all_oof_r = []; all_test_r = []
    for seed in SEEDS:
        on, tn = train_models(X, y, X_test, kf, seed, regime='normal')
        orr, trr = train_models(X, y, X_test, kf, seed, regime='robust')
        all_oof_n.append(on); all_test_n.append(tn)
        all_oof_r.append(orr); all_test_r.append(trr)

    oof_n_avg = np.mean(all_oof_n, axis=0); test_n_avg = np.mean(all_test_n, axis=0)
    oof_r_avg = np.mean(all_oof_r, axis=0); test_r_avg = np.mean(all_test_r, axis=0)
    oof_5050  = 0.5*oof_n_avg + 0.5*oof_r_avg
    test_5050 = 0.5*test_n_avg + 0.5*test_r_avg

    candidates = {
        'all_normal':  (mean_squared_error(y, oof_n_avg), oof_n_avg, test_n_avg),
        'all_robust':  (mean_squared_error(y, oof_r_avg), oof_r_avg, test_r_avg),
        '50_50_blend': (mean_squared_error(y, oof_5050),  oof_5050,  test_5050),
    }
    for name, (mse, _, _) in candidates.items():
        print(f"  {name:12s} OOF MSE: {mse:.4f}")

    best_name = min(candidates, key=lambda k: candidates[k][0])
    final_mse, final_oof, final_test = candidates[best_name]
    print(f"\nSeçilen strateji: {best_name} | Final OOF MSE: {final_mse:.4f} | RMSE: {final_mse**0.5:.4f}")

    # ── Role-based residual correction (fold-safe) ────────────────────────────
    print("\nRole-based residual correction (alpha=0.8)...")
    train_roles = pd.read_csv(train_path)['target_role']
    test_roles  = test['target_role']  # zaten ordinal encoded — orijinalini al
    test_roles_orig = pd.read_csv(test_path)['target_role']

    ALPHA = 0.8
    corrected_oof = final_oof.copy()
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
        tr_residual = y.iloc[tr_idx].values - final_oof[tr_idx]
        tr_roles_fold = train_roles.iloc[tr_idx]
        role_offset = pd.Series(tr_residual, index=tr_roles_fold.values).groupby(level=0).mean()

        val_roles_fold = train_roles.iloc[val_idx]
        for i, (idx, role) in enumerate(zip(val_idx, val_roles_fold)):
            if role in role_offset:
                corrected_oof[idx] = final_oof[idx] + role_offset[role] * ALPHA

    corrected_mse = mean_squared_error(y, corrected_oof)
    print(f"Corrected OOF MSE: {corrected_mse:.4f} | RMSE: {corrected_mse**0.5:.4f}")

    # Test setine uygula — tüm train'den hesaplanan offset (final)
    full_residual = y.values - final_oof
    role_offset_full = pd.Series(full_residual, index=train_roles.values).groupby(level=0).mean()
    global_mean_offset = full_residual.mean()

    test_correction = test_roles_orig.map(role_offset_full).fillna(global_mean_offset).values
    corrected_test = final_test + test_correction * ALPHA

    if corrected_mse < final_mse:
        print("Role correction uygulanıyor.")
        final_test = corrected_test
        final_mse = corrected_mse
    else:
        print("Role correction iyileştirmiyor, atlanıyor.")

    print(f"\nNihai OOF MSE: {final_mse:.4f} | RMSE: {final_mse**0.5:.4f}")

    preds = np.clip(final_test, 0, 100)
    pd.DataFrame({'student_id': test['student_id'], 'career_success_score': preds}).to_csv(output_path, index=False)
    print(f"\nKaydedildi: {output_path}")
    print(f"Pred: mean={preds.mean():.2f}, std={preds.std():.2f}")


main(
    test_path='/kaggle/input/datasets/abdullahzbayy/dataaa/test_x.csv',
    output_path='/kaggle/working/submission_final.csv',
    train_path='/kaggle/input/datasets/abdullahzbayy/dataaa/train (7).csv'
)