# coding: utf-8
"""
train_bert_pipelines_ep2.py

Alterações:
 - Removido SMOTE. Balanceamento fica a cargo apenas de class_weight nos classificadores.
 - Adicionado pré-processamento (normalização, remoção de ruído, lematização/stemming).
 - Fine-tune com Trainer usa WeightedTrainer para aplicar class weights durante o treinamento.
 - Adicionado SVC ao conjunto de classificadores.
"""
import os
import sys
import re
import html
import unicodedata
from unidecode import unidecode
import emoji
import pandas as pd
import numpy as np
import datetime
import warnings
warnings.filterwarnings("ignore")

from collections import Counter
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.base import clone
from sklearn.utils.class_weight import compute_class_weight
from sklearn.svm import SVC

import joblib

# NOTE: SMOTE removed per request (no import from imblearn)

# Transformers
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification, Trainer, TrainingArguments

# Optional: for Keras MLP, if you want to reuse your Keras wrapper (not required)
# tensorflow import kept but not necessary for current flow; remove if causing issues
try:
    import tensorflow as tf
except Exception:
    tf = None

# Optional NLP libs for lemmatization/stemming
SPACY_AVAILABLE = False
try:
    import spacy
    # Attempt to load Portuguese model; if not available, try to download (may require internet)
    try:
        nlp_spacy = spacy.load("pt_core_news_sm")
        SPACY_AVAILABLE = True
    except Exception:
        try:
            # Attempt download and load (this requires internet and may fail in some environments)
            spacy.cli.download("pt_core_news_sm")
            nlp_spacy = spacy.load("pt_core_news_sm")
            SPACY_AVAILABLE = True
        except Exception:
            SPACY_AVAILABLE = False
            nlp_spacy = None
except Exception:
    SPACY_AVAILABLE = False
    nlp_spacy = None

# Fallback stemmer (Brazilian Portuguese) - NLTK's RSLPStemmer
try:
    from nltk.stem import RSLPStemmer
    stemmer_rslp = RSLPStemmer()
    NLTK_STEM_AVAILABLE = True
except Exception:
    stemmer_rslp = None
    NLTK_STEM_AVAILABLE = False

# -----------------------------
# Paths and logging
# -----------------------------
TRAIN_CSV = f"src/data/train/ep2-train.csv"
MODEL_DIR = f"src/models"
RESULTS_DIR = f"src/results"
LOG_FILE_ALL_RESULTS = os.path.join(RESULTS_DIR, "training_results_ep2.txt")
LOG_FILE_BEST_MODELS = os.path.join(RESULTS_DIR, "best_models_summary_ep2.txt")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# -----------------------------
# Preprocessing functions (noise removal and standardization)
# -----------------------------
URL_PATTERN = re.compile(r'https?://\S+|www\.\S+')
EMAIL_PATTERN = re.compile(r'\S+@\S+')
MENTION_PATTERN = re.compile(r'@\w+')
HASHTAG_PATTERN = re.compile(r'#\w+')
HTML_TAG_PATTERN = re.compile(r'<[^>]+>')
NON_PRINTABLE = re.compile(r'[\x00-\x1f\x7f-\x9f]')
MULTI_WS = re.compile(r'\s+')
REPEAT_CHAR = re.compile(r'(.)\1{2,}')
TOKEN_SPLIT = re.compile(r"[\s\.,;:!\?\(\)\[\]\"'”“–\-\/\\]+")

def _normalize_unicode(text):
    if text is None:
        return ""
    text = html.unescape(text)
    text = unicodedata.normalize('NFKC', text)
    return text

def _demojize(text):
    try:
        return emoji.demojize(text, language='pt')
    except Exception:
        return text

def _mask_specials(text, mask_urls=True, mask_emails=True, mask_mentions=True, mask_hashtags=True):
    if mask_urls:
        text = URL_PATTERN.sub(' <URL> ', text)
    if mask_emails:
        text = EMAIL_PATTERN.sub(' <EMAIL> ', text)
    if mask_mentions:
        text = MENTION_PATTERN.sub(' <MENTION> ', text)
    if mask_hashtags:
        def _h(m): return '<HASHTAG:' + m.group(0)[1:] + '>'
        text = HASHTAG_PATTERN.sub(_h, text)
    return text

def _collapse_repeats(text, max_keep=3):
    return REPEAT_CHAR.sub(lambda m: m.group(1) * max_keep, text)

def _simple_tokenize(text):
    tokens = [t for t in TOKEN_SPLIT.split(text) if t]
    return tokens

def basic_clean_text(text,
    lowercase=True,
    mask_urls=True,
    mask_emails=True,
    mask_mentions=True,
    mask_hashtags=True,
    convert_emojis=True,
    remove_html=True,
    remove_non_printable=True,
    collapse_repetitions=True,
    remove_punct=True,
    remove_numbers=False,
    remove_accents=True,
    remove_stopwords=False,
    stopwords_set=None
):
    """
    Normalização e remoção de ruído conservadora.
    """
    if text is None:
        return ""
    text = _normalize_unicode(text)
    if remove_html:
        text = HTML_TAG_PATTERN.sub(' ', text)
    if convert_emojis:
        text = _demojize(text)
    text = _mask_specials(text, mask_urls, mask_emails, mask_mentions, mask_hashtags)
    if remove_non_printable:
        text = NON_PRINTABLE.sub(' ', text)
    if collapse_repetitions:
        text = _collapse_repeats(text)
    if remove_accents:
        try:
            text = unidecode(text)
        except Exception:
            pass
    if lowercase:
        text = text.lower()
    if remove_numbers:
        text = re.sub(r'\d+', ' <NUM> ', text)
    if remove_punct:
        text = re.sub(r'[^0-9a-zA-Z\s\<\>\:_-]', ' ', text)
    text = MULTI_WS.sub(' ', text).strip()
    if remove_stopwords and stopwords_set:
        tokens = _simple_tokenize(text)
        tokens = [t for t in tokens if t not in stopwords_set]
        text = ' '.join(tokens)
    return text

def lemmatize_or_stem(text, use_spacy=SPACY_AVAILABLE):
    """
    Tenta lematizar com spaCy (pt_core_news_sm).
    Se não disponível, aplica stemmer RSLP (nltk) como fallback.
    Retorna texto tokenizado e lematizado/stemmed (string).
    """
    if not text:
        return ""
    if use_spacy and nlp_spacy is not None:
        try:
            doc = nlp_spacy(text)
            lemmas = [token.lemma_ for token in doc]
            return " ".join(lemmas)
        except Exception:
            pass
    # fallback to RSLP stemmer if available
    if NLTK_STEM_AVAILABLE and stemmer_rslp is not None:
        toks = _simple_tokenize(text)
        stems = [stemmer_rslp.stem(t) for t in toks]
        return " ".join(stems)
    # last fallback: return the cleaned text tokens
    return " ".join(_simple_tokenize(text))

def preprocess_text_pipeline(text):
    """
    Full preprocessing pipeline applied before tokenization/embedding:
    - cleaning
    - lemmatization/stemming
    """
    cleaned = basic_clean_text(
        text,
        lowercase=True,
        convert_emojis=True,
        remove_html=True,
        remove_non_printable=True,
        collapse_repetitions=True,
        remove_punct=True,
        remove_numbers=False,
        remove_accents=True
    )
    lemmed = lemmatize_or_stem(cleaned)
    return lemmed

# Reuse TextCleaner class (kept for compatibility) - uses preprocess_text_pipeline
from sklearn.base import TransformerMixin, BaseEstimator
class TextCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, mode='tfidf', tfidf_kwargs=None, w2v_kwargs=None):
        assert mode in ('tfidf', 'w2v')
        self.mode = mode
        self.tfidf_kwargs = tfidf_kwargs or {}
        self.w2v_kwargs = w2v_kwargs or {}
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X_iter = list(X)
        if self.mode == 'tfidf':
            cleaned = [preprocess_text_pipeline(doc) for doc in X_iter]
            return cleaned
        else:
            # token list
            return [_simple_tokenize(preprocess_text_pipeline(doc)) for doc in X_iter]

# Keep EDA functions (not used in the current pipeline, but available)
import random
random.seed(42)
def random_deletion(words, p=0.1):
    if len(words) == 1:
        return words
    new_words = [w for w in words if random.random() > p]
    if len(new_words) == 0:
        return [random.choice(words)]
    return new_words

def random_swap(words, n_swaps=1):
    new_words = words[:]
    for _ in range(n_swaps):
        if len(new_words) < 2:
            break
        i, j = random.sample(range(len(new_words)), 2)
        new_words[i], new_words[j] = new_words[j], new_words[i]
    return new_words

def random_insertion(words, n_ins=1):
    new_words = words[:]
    for _ in range(n_ins):
        idx = random.randrange(len(new_words))
        new_words.insert(idx, new_words[idx])
    return new_words

def eda_augment_sentence(sent, alpha_sr=0.1, alpha_ri=0.1, alpha_rs=0.1, p_rd=0.1):
    words = _simple_tokenize(sent)
    if not words:
        return sent
    if random.random() < 0.5:
        words = random_deletion(words, p=p_rd)
    if random.random() < 0.5:
        words = random_swap(words, n_swaps=max(1, int(len(words)*alpha_rs)))
    if random.random() < 0.5:
        words = random_insertion(words, n_ins=max(1, int(len(words)*alpha_ri)))
    return " ".join(words)

def augment_minority_examples(X_list, y_list, target_count, strategy='eda', multiplier=1):
    # kept for future use, currently not used in this pipeline per your request
    X_aug = list(X_list)
    y_aug = list(y_list)
    counter = Counter(y_list)
    classes = list(counter.keys())
    for cls in classes:
        cnt = counter[cls]
        if cnt >= target_count:
            continue
        needed = target_count - cnt
        candidates_idx = [i for i, lab in enumerate(y_list) if lab == cls]
        if not candidates_idx:
            continue
        gen = 0
        idx_cycle = 0
        while gen < needed:
            base_idx = candidates_idx[idx_cycle % len(candidates_idx)]
            base_text = X_list[base_idx]
            new_text = eda_augment_sentence(base_text)
            X_aug.append(new_text)
            y_aug.append(cls)
            gen += 1
            idx_cycle += 1
            if idx_cycle > len(candidates_idx) * multiplier and gen < needed:
                for _ in range(needed - gen):
                    X_aug.append(X_list[random.choice(candidates_idx)])
                    y_aug.append(cls)
                break
    return X_aug, np.array(y_aug)

# -----------------------------
# Helper: batching embedding extraction (CLS) with AutoModel
# -----------------------------
def extract_cls_embeddings(texts, tokenizer, model, device='cpu', batch_size=32, max_length=128):
    model.to(device)
    model.eval()
    all_emb = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=max_length, return_tensors='pt')
            enc = {k: v.to(device) for k, v in enc.items()}
            outputs = model(**enc, return_dict=True)
            if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                cls = outputs.pooler_output.cpu().numpy()
            else:
                cls = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            all_emb.append(cls)
    if all_emb:
        return np.vstack(all_emb)
    else:
        return np.zeros((0, model.config.hidden_size))

# -----------------------------
# Load CSV and basic cleaning + preprocessing of texts
# -----------------------------
print(f"🚀 Iniciando treino para a atividade: {'ep2'}")
data = pd.read_csv(TRAIN_CSV, sep=";", encoding='latin-1')
before = len(data)
data = data.dropna(subset=["req_text"])
data = data[data["req_text"].str.strip() != ""]
after = len(data)
print(f"Arquivo de treino: {TRAIN_CSV}")
print(f"Linhas removidas: {before - after}")
print(f"Total de linhas após limpeza: {after}")

# Preprocess all texts before splitting (standardize, remove noise, lemmatize/stem)
print("Aplicando pré-processamento (limpeza + lematização/stemming) nas entradas...")
X_raw = data["req_text"].astype(str).tolist()
X = [preprocess_text_pipeline(t) for t in X_raw]
y = data["profession"].astype(str).tolist()

le = LabelEncoder()
y_enc = le.fit_transform(y)
n_classes = len(le.classes_)
print("Classes detectadas:", le.classes_)

# train/test split (holdout final)
X_train_all, X_test, y_train_all, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

# global class weights (for classifiers that accept)
classes_global = np.unique(y_train_all)
cw_global_vals = compute_class_weight(class_weight="balanced", classes=classes_global, y=y_train_all)
# map to label index order (0..n_classes-1)
class_weight_global = {int(cls): float(val) for cls, val in zip(classes_global, cw_global_vals)}
print("Class weight (global):", class_weight_global)

# Clear previous logs
with open(LOG_FILE_ALL_RESULTS, "w", encoding="utf-8") as f:
    f.write("Início do Log de Treinamento de Modelos (Resultados Incrementais)\n\n")
    class_counts = Counter(y_train_all)
    total_samples = len(y_train_all)
    f.write("Proporção de Classes no Conjunto de Treinamento:\n")
    for cls, count in class_counts.items():
        f.write(f"  {le.inverse_transform([cls])[0]} ({cls}): {count} ({count/total_samples:.2%})\n")
    f.write(f"Total de amostras de treinamento: {total_samples}\n\n")

with open(LOG_FILE_BEST_MODELS, "w", encoding="utf-8") as f:
    f.write("Sumário das Melhores Arquiteturas por Modelo\n\n")

# -----------------------------
# Main config: model name and options
# -----------------------------
MODEL_NAME = "neuralmind/bert-base-portuguese-cased"  # BERTimbau
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

# Load tokenizer + base model (for embeddings)
print("Carregando tokenizer e modelo base (embeddings)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
base_model = AutoModel.from_pretrained(MODEL_NAME)

# For fine-tune pipeline we'll load AutoModelForSequenceClassification on demand to set num_labels
# -----------------------------
# Pipelines ensembles / classifiers to test on embeddings
# Note: using class_weight='balanced' to rely only on class-weight balancing (no SMOTE)
classifier_confs = {
    "LogisticRegression": LogisticRegression(
        C=25,
        penalty='l2',
        max_iter=2000,
        class_weight='balanced',
        solver='lbfgs',
        multi_class='multinomial'
    ),
    "SVC": SVC(C=5.0, kernel='rbf', class_weight='balanced', probability=False),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', n_jobs=-1), 
}

# Parameters (lightweight)
emb_pipeline_params = {
    "max_length": 264,
    "batch_size_embed": 64,
}

# Fine-tune params (change epochs/batch_size for your hardware)
finetune_params = {
    "num_train_epochs": 20,
    "per_device_train_batch_size": 8 if DEVICE=='cuda' else 4,
    "per_device_eval_batch_size": 16,
    "learning_rate": 2e-5,
    "max_length": 128,
}

# Stratified K-Fold
K_FOLDS = 5
kf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=42)

# -----------------------------
# EMBEDDING PIPELINE: BERT -> CLS embeddings -> classifiers (NO SMOTE, NO AUGMENT)
# -----------------------------
print("\n=== Iniciando EMBEDDING PIPELINE (BERT CLS embeddings + classifiers; sem SMOTE) ===")

best_models_info = {}

for clf_name, clf_prototype in classifier_confs.items():
    print(f"\n--- Testando classificador: {clf_name} ---")
    all_fold_accuracies = []
    all_fold_f1s = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_all, y_train_all), start=1):
        print(f"\n[EMB][{clf_name}] Fold {fold}/{K_FOLDS} — preparando dados...")
        X_train = [X_train_all[i] for i in train_idx]
        y_train = np.array([y_train_all[i] for i in train_idx])
        X_val = [X_train_all[i] for i in val_idx]
        y_val = np.array([y_train_all[i] for i in val_idx])

        print(f"[EMB][{clf_name}] contagens (treino): {Counter(y_train)}")

        # Extract embeddings for train and val (no augment, no SMOTE)
        print(f"[EMB][{clf_name}] Extraindo embeddings BERT (train)...")
        X_train_emb = extract_cls_embeddings(X_train, tokenizer, base_model, device=DEVICE,
                                            batch_size=emb_pipeline_params["batch_size_embed"],
                                            max_length=emb_pipeline_params["max_length"]) 
        print(f"[EMB][{clf_name}] Extraindo embeddings BERT (val)...")
        X_val_emb = extract_cls_embeddings(X_val, tokenizer, base_model, device=DEVICE,
                                          batch_size=emb_pipeline_params["batch_size_embed"],
                                          max_length=emb_pipeline_params["max_length"]) 

        # Train classifier on X_train_emb (class_weight handles imbalance)
        clf = clone(clf_prototype)
        print(f"[EMB][{clf_name}] Treinando classificador (sem SMOTE)...")
        try:
            clf.fit(X_train_emb, y_train)
        except Exception as e:
            print(f"[EMB][{clf_name}] erro ao treinar: {e}")
            continue

        # Validate on X_val_emb
        y_pred_val = clf.predict(X_val_emb)
        acc = accuracy_score(y_val, y_pred_val)
        f1w = f1_score(y_val, y_pred_val, average="weighted")
        print(f"[EMB][{clf_name}] Fold {fold} — acc: {acc:.4f}, f1_weighted: {f1w:.4f}")
        all_fold_accuracies.append(acc)
        all_fold_f1s.append(f1w)

        # Save partial logs for the fold
        with open(LOG_FILE_ALL_RESULTS, "a", encoding="utf-8") as f:
            f.write(f"\n\n{'='*50}\n")
            f.write(f"[EMBEDDING][{clf_name}] Fold {fold} - {datetime.datetime.now()}\n")
            f.write(f"Train count: {Counter(y_train)}\n")
            f.write(f"Fold Accuracy: {acc:.4f}\n")
            f.write(f"Fold F1 (weighted): {f1w:.4f}\n")
            f.write(f"{'='*50}\n")

    # Aggregate cross-val metrics
    if all_fold_f1s:
        avg_acc = float(np.mean(all_fold_accuracies))
        avg_f1 = float(np.mean(all_fold_f1s))
    else:
        avg_acc, avg_f1 = 0.0, 0.0
    print(f"\n[EMB][{clf_name}] Média CV — acc: {avg_acc:.4f}, f1_weighted: {avg_f1:.4f}")

    # Final training on full X_train_all (no augment, no SMOTE)
    print(f"[EMB][{clf_name}] Treinando final com todo X_train (sem SMOTE) e avaliando em holdout X_test...")
    X_train_full_emb = extract_cls_embeddings(X_train_all, tokenizer, base_model, device=DEVICE,
                                             batch_size=emb_pipeline_params["batch_size_embed"],
                                             max_length=emb_pipeline_params["max_length"]) 
    X_test_emb = extract_cls_embeddings(X_test, tokenizer, base_model, device=DEVICE,
                                       batch_size=emb_pipeline_params["batch_size_embed"],
                                       max_length=emb_pipeline_params["max_length"]) 
    clf_final = clone(clf_prototype)
    clf_final.fit(X_train_full_emb, y_train_all)
    y_test_pred = clf_final.predict(X_test_emb)
    test_acc = accuracy_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred, average="weighted")
    print(f"[EMB][{clf_name}] Test Holdout — acc: {test_acc:.4f}, f1_weighted: {test_f1:.4f}")
    print(classification_report(y_test, y_test_pred, target_names=le.classes_))
    print("Matriz de confusão:\n", confusion_matrix(y_test, y_test_pred, labels=range(n_classes)))

    # Save model
    safe_name = f"emb_{clf_name.lower()}_bertimbau.pkl"
    model_path = os.path.join(MODEL_DIR, safe_name)
    joblib.dump(clf_final, model_path)
    print(f"[EMB][{clf_name}] Modelo salvo em: {model_path}")

    with open(LOG_FILE_ALL_RESULTS, "a", encoding="utf-8") as f:
        f.write(f"\n\n{'='*50}\n")
        f.write(f"[EMBEDDING][{clf_name}] Resultado Final - {datetime.datetime.now()}\n")
        f.write(f"Média CV Accuracy: {avg_acc:.4f}\n")
        f.write(f"Média CV F1 (weighted): {avg_f1:.4f}\n")
        f.write(f"Holdout Accuracy: {test_acc:.4f}\n")
        f.write(f"Holdout F1 (weighted): {test_f1:.4f}\n")
        f.write(f"Classificação (holdout):\n{classification_report(y_test, y_test_pred, target_names=le.classes_)}\n")
        f.write(f"Matriz de Confusão:\n{str(confusion_matrix(y_test, y_test_pred, labels=range(n_classes)))}\n")
        f.write(f"Modelo salvo em: {model_path}\n")
        f.write(f"{'='*50}\n")

    with open(LOG_FILE_BEST_MODELS, "a", encoding="utf-8") as f:
        f.write(f"\n\n{'='*50}\n")
        f.write(f"Pipeline: EMBEDDING + {clf_name}\n")
        f.write(f"Holdout Accuracy: {test_acc:.4f}\n")
        f.write(f"Holdout F1 weighted: {test_f1:.4f}\n")
        f.write(f"Modelo salvo em: {model_path}\n")
        f.write(f"{'='*50}\n")

    best_models_info[clf_name] = {
        "cv_acc": avg_acc,
        "cv_f1": avg_f1,
        "holdout_acc": test_acc,
        "holdout_f1": test_f1,
        "model_path": model_path
    }

# -----------------------------
# WeightedTrainer for Hugging Face Trainer (to use class weights during fine-tune)
# -----------------------------
from torch.nn import CrossEntropyLoss
class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        if class_weights is not None:
            # ensure tensor
            if not isinstance(class_weights, torch.Tensor):
                class_weights = torch.tensor(class_weights, dtype=torch.float)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.get("labels")
        # forward pass
        outputs = model(**inputs)
        logits = outputs.get("logits")
        # move class_weights to same device as model
        if self.class_weights is not None:
            weight = self.class_weights.to(logits.device)
            loss_fct = CrossEntropyLoss(weight=weight)
            loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        else:
            # fallback to model's default loss
            loss = outputs.loss if hasattr(outputs, "loss") else CrossEntropyLoss()(logits.view(-1, logits.size(-1)), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

# -----------------------------
# FINE-TUNE PIPELINE (Trainer) - usando WeightedTrainer para aplicar class weights
# -----------------------------
DO_FINETUNE = True
if DO_FINETUNE:
    print("\n=== Iniciando FINE-TUNE PIPELINE (BERTimbau fine-tune com class weight) ===")
    ft_results = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_all, y_train_all), start=1):
        print(f"\n[FT] Fold {fold}/{K_FOLDS} — preparando dados...")
        X_train = [X_train_all[i] for i in train_idx]
        y_train = np.array([y_train_all[i] for i in train_idx])
        X_val = [X_train_all[i] for i in val_idx]
        y_val = np.array([y_train_all[i] for i in val_idx])

        print(f"[FT] contagens (antes do fine-tune): {Counter(y_train)}")

        # build datasets for Trainer (NO augmentation here; class balancing via weights)
        class CustomDataset(torch.utils.data.Dataset):
            def __init__(self, texts, labels, tokenizer, max_length=128):
                self.texts = texts
                self.labels = labels
                self.tokenizer = tokenizer
                self.max_length = max_length
            def __len__(self):
                return len(self.texts)
            def __getitem__(self, idx):
                text = str(self.texts[idx])
                label = int(self.labels[idx])
                encoding = self.tokenizer(
                    text,
                    truncation=True,
                    padding='max_length',
                    max_length=finetune_params["max_length"],
                    return_tensors="pt"
                )
                item = {k: v.squeeze(0) for k, v in encoding.items()}
                item["labels"] = torch.tensor(label, dtype=torch.long)
                return item

        train_dataset = CustomDataset(X_train, y_train, tokenizer, max_length=finetune_params["max_length"])
        val_dataset = CustomDataset(X_val, y_val, tokenizer, max_length=finetune_params["max_length"])

        # model for classification
        model_ft = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=n_classes)

        output_dir_fold = os.path.join("bert_finetune", f"fold_{fold}")
        training_args = TrainingArguments(
            output_dir=output_dir_fold,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            learning_rate=finetune_params["learning_rate"],
            per_device_train_batch_size=finetune_params["per_device_train_batch_size"],
            per_device_eval_batch_size=finetune_params["per_device_eval_batch_size"],
            num_train_epochs=finetune_params["num_train_epochs"],
            weight_decay=0.01,
            save_total_limit=2,
            logging_dir="./logs",
            load_best_model_at_end=True,
            metric_for_best_model="f1_weighted",
            greater_is_better=True,
            # fp16=True  # habilite manualmente se sua GPU suportar
        )

        def compute_metrics_ft(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=1)
            acc = (preds == labels).mean()
            f1w = f1_score(labels, preds, average="weighted")
            return {"accuracy": acc, "f1_weighted": f1w}

        # Compute class weights for this fold's train set (to pass to WeightedTrainer)
        fold_classes = np.unique(y_train)
        cw_vals = compute_class_weight(class_weight="balanced", classes=np.arange(n_classes), y=y_train)
        # cw_vals is ordered by label index 0..n_classes-1; convert to float list
        cw_tensor_vals = [float(v) for v in cw_vals]

        trainer = WeightedTrainer(
            model=model_ft,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=tokenizer,
            compute_metrics=compute_metrics_ft,
            class_weights=cw_tensor_vals
        )

        print(f"[FT] Iniciando treinamento (fold {fold}) — isso pode demorar (GPU recomendado)...")
        trainer.train()

        # avaliar val
        eval_res = trainer.evaluate()
        print(f"[FT] Fold {fold} avaliação: {eval_res}")

        # previsões no val (usando trainer.predict)
        preds_logits = trainer.predict(val_dataset).predictions
        preds = np.argmax(preds_logits, axis=1)
        acc = accuracy_score(y_val, preds)
        f1w = f1_score(y_val, preds, average="weighted")
        print(f"[FT] Fold {fold} — acc: {acc:.4f}, f1_weighted: {f1w:.4f}")

        with open(LOG_FILE_ALL_RESULTS, "a", encoding="utf-8") as f:
            f.write(f"\n\n{'='*50}\n")
            f.write(f"[FINETUNE] Fold {fold} - {datetime.datetime.now()}\n")
            f.write(f"Train size: {len(train_dataset)}; Val size: {len(val_dataset)}\n")
            f.write(f"Eval metrics: {eval_res}\n")
            f.write(f"Fold acc: {acc:.4f}; Fold f1_weighted: {f1w:.4f}\n")
            f.write(f"{'='*50}\n")

        ft_results.append((acc, f1w, trainer, output_dir_fold))

    # Aggregate fine-tune folds
    if ft_results:
        avg_acc = float(np.mean([r[0] for r in ft_results]))
        avg_f1 = float(np.mean([r[1] for r in ft_results]))
    else:
        avg_acc, avg_f1 = 0.0, 0.0
    print(f"\n[FT] Média CV (fine-tune): acc={avg_acc:.4f}, f1_weighted={avg_f1:.4f}")

    # Final fine-tune on full train set (no augmentation) and eval on holdout
    print("[FT] Treinando BERTimbau final com todo X_train (sem augment) e avaliando em holdout X_test...")
    train_dataset_full = CustomDataset(X_train_all, y_train_all, tokenizer, max_length=finetune_params["max_length"])
    test_dataset_full = CustomDataset(X_test, y_test, tokenizer, max_length=finetune_params["max_length"])

    model_ft_final = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=n_classes)
    output_dir_final = os.path.join("bert_finetune", "final")
    training_args_final = TrainingArguments(
        output_dir=output_dir_final,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=finetune_params["learning_rate"],
        per_device_train_batch_size=finetune_params["per_device_train_batch_size"],
        per_device_eval_batch_size=finetune_params["per_device_eval_batch_size"],
        num_train_epochs=finetune_params["num_train_epochs"],
        weight_decay=0.01,
        save_total_limit=2,
        logging_dir="./logs",
        load_best_model_at_end=True,
        metric_for_best_model="f1_weighted",
        greater_is_better=True,
        # fp16=True
    )

    # compute class weights for full training set
    cw_full = compute_class_weight(class_weight="balanced", classes=np.arange(n_classes), y=y_train_all)
    cw_full_vals = [float(v) for v in cw_full]

    trainer_final = WeightedTrainer(
        model=model_ft_final,
        args=training_args_final,
        train_dataset=train_dataset_full,
        eval_dataset=test_dataset_full,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics_ft,
        class_weights=cw_full_vals
    )

    trainer_final.train()
    eval_final = trainer_final.evaluate()
    preds_logits = trainer_final.predict(test_dataset_full).predictions
    preds = np.argmax(preds_logits, axis=1)
    test_acc = accuracy_score(y_test, preds)
    test_f1 = f1_score(y_test, preds, average="weighted")
    print(f"[FT] Final holdout — acc: {test_acc:.4f}, f1_weighted: {test_f1:.4f}")
    print(classification_report(y_test, preds, target_names=le.classes_))

    # Save final fine-tuned model
    final_model_path = os.path.join(MODEL_DIR, "bertimbau_finetuned_ep2")
    trainer_final.save_model(final_model_path)
    print(f"[FT] Modelo fine-tuned salvo em: {final_model_path}")

    with open(LOG_FILE_ALL_RESULTS, "a", encoding="utf-8") as f:
        f.write(f"\n\n{'='*50}\n")
        f.write(f"[FINETUNE] Resultado Final - {datetime.datetime.now()}\n")
        f.write(f"Holdout Accuracy: {test_acc:.4f}\n")
        f.write(f"Holdout F1 weighted: {test_f1:.4f}\n")
        f.write(f"Classification Report:\n{classification_report(y_test, preds, target_names=le.classes_)}\n")
        f.write(f"Modelo salvo em: {final_model_path}\n")
        f.write(f"{'='*50}\n")

    with open(LOG_FILE_BEST_MODELS, "a", encoding="utf-8") as f:
        f.write(f"\n\n{'='*50}\n")
        f.write(f"Pipeline: FINE-TUNE BERTimbau\n")
        f.write(f"Holdout Accuracy: {test_acc:.4f}\n")
        f.write(f"Holdout F1 weighted: {test_f1:.4f}\n")
        f.write(f"Modelo salvo em: {final_model_path}\n")
        f.write(f"{'='*50}\n")

print("\nTodos os testes e treinamentos completados. Resultados e logs em:", RESULTS_DIR)
print("Modelos salvos em:", MODEL_DIR)
