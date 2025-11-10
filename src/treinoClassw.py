import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, ParameterGrid
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix
from sklearn.base import clone, TransformerMixin, BaseEstimator
import joblib
import datetime
import warnings
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import LabelEncoder
from sklearn.base import ClassifierMixin
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.validation import check_is_fitted
from sklearn.utils.class_weight import compute_class_weight
from imblearn.pipeline import Pipeline as ImbPipeline
from collections import Counter
from sklearn.decomposition import TruncatedSVD


warnings.filterwarnings("ignore")

print(f"🚀 Iniciando treino para a atividade: {'ep2'}")

# Arquivo CSV de treino
TRAIN_CSV = f"src/data/train/ep2-train.csv"

# Diretórios de saída
MODEL_DIR = f"src/models"
RESULTS_DIR = f"src/results"

# Arquivos de log (serão gravados dentro de RESULTS_DIR)
LOG_FILE_ALL_RESULTS = os.path.join(RESULTS_DIR, "training_results_ep2.txt")
LOG_FILE_BEST_MODELS = os.path.join(RESULTS_DIR, "best_models_summary_ep2.txt")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# -------------------------
# Word2Vec transformer
# -------------------------
try:
    from gensim.models import Word2Vec
    from gensim.utils import simple_preprocess
except Exception as e:
    raise ImportError(
        "gensim não encontrado. Instale com: pip install gensim\n"
        "O pipeline Word2Vec depende do gensim."
    )

class Word2VecVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self, vector_size=100, window=5, min_count=1, workers=4, sg=1,
                 seed=42, use_tfidf_weighting=False, tfidf_params=None):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.sg = sg
        self.seed = seed
        self.use_tfidf_weighting = use_tfidf_weighting
        self.tfidf_params = tfidf_params

        self.w2v_model = None
        self.tfidf_vectorizer = None
        self._index_to_token = None

    def _tokenize(self, doc):
        if doc is None:
            return []
        return simple_preprocess(str(doc), deacc=True)

    def fit(self, X, y=None):
        tfidf_params_local = {} if self.tfidf_params is None else dict(self.tfidf_params)
        tokenized = [self._tokenize(d) for d in X]
        self.w2v_model = Word2Vec(
            sentences=tokenized,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            sg=self.sg,
            seed=self.seed,
        )

        if self.use_tfidf_weighting:
            tfidf_default = {"analyzer": "word", "token_pattern": r"(?u)\b\w+\b"}
            tfidf_default.update(tfidf_params_local)
            self.tfidf_vectorizer = TfidfVectorizer(**tfidf_default)
            self.tfidf_vectorizer.fit(X)
            inv_vocab = {v: k for k, v in self.tfidf_vectorizer.vocabulary_.items()}
            self._index_to_token = inv_vocab
        else:
            self.tfidf_vectorizer = None
            self._index_to_token = None

        return self

    def transform(self, X):
        if self.w2v_model is None:
            raise RuntimeError("Word2VecVectorizer não foi fit() antes do transform()")

        out = np.zeros((len(X), self.vector_size), dtype=float)

        for i, doc in enumerate(X):
            if self.use_tfidf_weighting and self.tfidf_vectorizer is not None:
                tfidf_vec = self.tfidf_vectorizer.transform([doc])
                if tfidf_vec.nnz == 0:
                    out[i] = np.zeros(self.vector_size)
                    continue
                indices = tfidf_vec.indices
                data = tfidf_vec.data
                vec = np.zeros(self.vector_size, dtype=float)
                weight_sum = 0.0
                for idx, w in zip(indices, data):
                    token = self._index_to_token.get(idx)
                    if token is None:
                        continue
                    if token in self.w2v_model.wv:
                        vec += w * self.w2v_model.wv[token]
                        weight_sum += w
                if weight_sum > 0:
                    out[i] = vec / weight_sum
                else:
                    out[i] = np.zeros(self.vector_size)
            else:
                tokens = self._tokenize(doc)
                vec = np.zeros(self.vector_size, dtype=float)
                count = 0
                for t in tokens:
                    if t in self.w2v_model.wv:
                        vec += self.w2v_model.wv[t]
                        count += 1
                if count > 0:
                    out[i] = vec / count
                else:
                    out[i] = np.zeros(self.vector_size)
        return out

# -------------------------
# Keras MLP sklearn-compatível com EarlyStopping e suportando class_weight
# -------------------------
class KerasMLPClassifier(BaseEstimator, ClassifierMixin):
    """
    Wrapper sklearn-style para uma MLP Keras com EarlyStopping e suporte a class_weight.

    Principais características:
    - Constrói o modelo no primeiro fit() com base no input_dim e n_classes.
    - Aceita `class_weight` passado no __init__ (ex.: {'gov': 0.8, 'priv': 1.4}) ou por set_params(clf__class_weight=...).
    - Converte automaticamente class_weight com chaves de rótulos originais (strings) para chaves inteiras
      esperadas pelo Keras, usando um LabelEncoder interno.
    - Suporta classificação binária e multiclasse (softmax + sparse_categorical_crossentropy).
    - Retorna probabilidades com predict_proba e rótulos originais com predict.
    """

    def __init__(
        self,
        units=128,
        dropout=0.5,
        lr=1e-3,
        epochs=20,
        batch_size=32,
        verbose=0,
        random_state=42,
        validation_split=0.1,
        early_stopping=True,
        patience=3,
        monitor="val_loss",
        min_delta=0.0,
        restore_best_weights=True,
        class_weight=None,
    ):
        # hyperparams
        self.units = units
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.verbose = verbose
        self.random_state = random_state

        # early stopping / validation
        self.validation_split = validation_split
        self.early_stopping = early_stopping
        self.patience = patience
        self.monitor = monitor
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights

        # class weight pode ser dict com rótulos originais ou int keys
        self.class_weight = class_weight

        # atributos criados no fit
        self.model_ = None
        self.n_classes_ = None
        self.input_dim_ = None
        self.label_encoder_ = None
        self.classes_ = None

    def _build_model(self, input_dim, n_classes):
        tf.random.set_seed(self.random_state)
        model = Sequential()
        model.add(Input(shape=(input_dim,)))
        model.add(Dense(self.units, activation="relu"))
        model.add(Dropout(self.dropout))
        model.add(Dense(max(32, self.units // 2), activation="relu"))
        model.add(Dropout(max(0.1, self.dropout * 0.5)))

        if n_classes > 2:
            model.add(Dense(n_classes, activation="softmax"))
            loss = "sparse_categorical_crossentropy"
            metrics = ["accuracy"]
        else:
            model.add(Dense(1, activation="sigmoid"))
            loss = "binary_crossentropy"
            metrics = ["accuracy"]

        opt = Adam(learning_rate=self.lr)
        model.compile(optimizer=opt, loss=loss, metrics=metrics)
        return model

    def _prepare_class_weight_for_keras(self, class_weight_dict, label_encoder, y_present_labels):
        """
        Converte um dict de class_weight que pode ter chaves:
          - strings (rótulos originais, ex.: 'government')
          - integers (0,1,2)
        em um dict com chaves inteiras coerentes com y_enc (0..n_classes-1).

        - label_encoder: o LabelEncoder já fit()ado nas labels deste fit()
        - y_present_labels: lista/array de rótulos presentes no y (rótulos originais)

        Retorna: dict {int_index: float_weight} pronto para passar ao model.fit(class_weight=...)
        """
        if class_weight_dict is None:
            return None

        # se já tem chaves inteiras, usar (convertendo para int)
        try:
            keys = list(class_weight_dict.keys())
        except Exception:
            return None

        # Se todas as chaves já são ints -> converter e retornar
        if all(isinstance(k, (int, np.integer)) for k in keys):
            return {int(k): float(class_weight_dict[k]) for k in keys}

        # Do contrário, assumimos que chaves são rótulos originais (strings)
        keras_cw = {}
        for label, w in class_weight_dict.items():
            try:
                # se o label não existe no encoder isto lançará erro
                idx = int(label_encoder.transform([label])[0])
                keras_cw[idx] = float(w)
            except Exception:
                # label não presente no conjunto atual (p.ex. fold diferente) => ignorar com aviso
                # (poderíamos atribuir peso default=1.0, mas é mais transparente avisar)
                print(f"  Aviso: class_weight label '{label}' não está presente nas classes deste fit() — ignorando esse peso.")
                continue

        # Como segurança: garantir que todos índices presentes em y_enc tenham algum peso
        # Se algum índice ausente em keras_cw, atribuir 1.0 (neutral)
        present_indices = set(label_encoder.transform(y_present_labels))
        for idx in present_indices:
            if idx not in keras_cw:
                keras_cw[int(idx)] = 1.0

        return keras_cw

    def fit(self, X, y):
        """
        X: array-like (n_samples, n_features) já denso (no caso de TF-IDF use toarray() antes),
           ou vetores Word2Vec (dense).
        y: array-like de rótulos (strings ou ints)
        """
        # garantir numpy arrays
        X = np.asarray(X)
        y = np.asarray(y)

        # label-encode (precisa antes de preparar class_weight para keras)
        self.label_encoder_ = LabelEncoder()
        y_enc = self.label_encoder_.fit_transform(y)
        self.classes_ = self.label_encoder_.classes_
        self.n_classes_ = len(self.classes_)

        # construir modelo
        self.input_dim_ = X.shape[1]
        self.model_ = self._build_model(self.input_dim_, self.n_classes_)

        # determinar validation_split seguro
        val_split = float(self.validation_split) if self.validation_split else 0.0
        if val_split > 0.0:
            n_val = int(np.floor(X.shape[0] * val_split))
            if n_val < 1:
                val_split = 0.0

        # preparar callbacks (early stopping)
        callbacks = []
        if self.early_stopping and val_split > 0.0:
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor=self.monitor,
                    patience=self.patience,
                    min_delta=self.min_delta,
                    restore_best_weights=self.restore_best_weights,
                    verbose=max(0, self.verbose - 0),
                )
            )

        # converter class_weight (se fornecido) para formato aceito pelo Keras
        class_weight_for_keras = None
        if self.class_weight is not None:
            # y labels originais presentes no fit (usamos as labels originais, não os encodeds)
            y_present_labels = np.array(self.label_encoder_.inverse_transform(np.unique(y_enc)))
            class_weight_for_keras = self._prepare_class_weight_for_keras(self.class_weight, self.label_encoder_, y_present_labels)
            # print informativo (útil ao rodar CV)
            print(f"    class_weight (convertido para Keras): {class_weight_for_keras}")

        # montar kwargs de fit (incluir class_weight se houver)
        fit_kwargs = {}
        if class_weight_for_keras is not None:
            fit_kwargs['class_weight'] = class_weight_for_keras

        # treinar
        if val_split > 0.0:
            self.model_.fit(
                X, y_enc,
                epochs=self.epochs,
                batch_size=self.batch_size,
                verbose=self.verbose,
                shuffle=True,
                validation_split=val_split,
                callbacks=callbacks,
                **fit_kwargs
            )
        else:
            self.model_.fit(
                X, y_enc,
                epochs=self.epochs,
                batch_size=self.batch_size,
                verbose=self.verbose,
                shuffle=True,
                callbacks=callbacks,
                **fit_kwargs
            )

        return self

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        X = np.asarray(X)
        if self.n_classes_ > 2:
            proba = self.model_.predict(X, batch_size=self.batch_size, verbose=0)
            # já no formato (n_samples, n_classes)
            return proba
        else:
            p = self.model_.predict(X, batch_size=self.batch_size, verbose=0).ravel()
            # retornar shape (n_samples, 2)
            return np.vstack([1 - p, p]).T

    def predict(self, X):
        proba = self.predict_proba(X)
        if self.n_classes_ > 2:
            idx = np.argmax(proba, axis=1)
            return self.label_encoder_.inverse_transform(idx)
        else:
            preds = (proba[:, 1] >= 0.5).astype(int)
            return self.label_encoder_.inverse_transform(preds)

    def score(self, X, y):
        y_pred = self.predict(X)
        return np.mean(y_pred == np.asarray(y))

# -------------------------
# Carregar dados e limpeza
# -------------------------
data = pd.read_csv(TRAIN_CSV, sep=";", encoding='latin-1')
before = len(data)
data = data.dropna(subset=["req_text"])
data = data[data["req_text"].str.strip() != ""]
after = len(data)

print(f"Arquivo de treino: {TRAIN_CSV}")
print(f"Linhas removidas: {before - after}")
print(f"Total de linhas após limpeza: {after}")

X = data["req_text"]
y = data["profession"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# class weights global (usado no fit final)
classes_global = np.unique(y_train)
cw_global_vals = compute_class_weight(class_weight="balanced", classes=classes_global, y=y_train)
class_weight_global = dict(zip(classes_global, cw_global_vals))
print("Class weight (global):", class_weight_global)

# -------------------------
# Pipelines base (SEM sampler)
# -------------------------
pipeline_lr_tfidf = ImbPipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression(max_iter=2000, solver="liblinear")),
])

pipeline_rf_tfidf = ImbPipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", RandomForestClassifier(random_state=42)),
])

# pipeline Keras (TF-IDF) sem converter a todo o vocabulário para denso
pipeline_keras_tfidf = ImbPipeline([
    ("tfidf", TfidfVectorizer()),          # vamos controlar max_features via grid/param
    ("svd", TruncatedSVD(n_components=300, random_state=42)),  # projetar para 300 dims
    ("clf", KerasMLPClassifier(verbose=0, validation_split=0.1, early_stopping=True, patience=3)),
])


pipeline_dummy_tfidf = ImbPipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", DummyClassifier(strategy="most_frequent")),
])

pipeline_lr_w2v = ImbPipeline([
    ("w2v", Word2VecVectorizer()),
    ("clf", LogisticRegression(max_iter=2000, solver="liblinear")),
])

pipeline_rf_w2v = ImbPipeline([
    ("w2v", Word2VecVectorizer()),
    ("clf", RandomForestClassifier(random_state=42)),
])

pipeline_keras_w2v = ImbPipeline([
    ("w2v", Word2VecVectorizer()),
    ("clf", KerasMLPClassifier(verbose=0)),
])

pipeline_dummy_w2v = ImbPipeline([
    ("w2v", Word2VecVectorizer()),
    ("clf", DummyClassifier(strategy="most_frequent")),
])

# -------------------------
# Parâmetros (TF-IDF) - sem sampler
# -------------------------
parameters_lr = {
    "tfidf__ngram_range": [(1, 2)],
    "tfidf__max_df": [0.85],
    "tfidf__min_df": [1, 5],
    "clf__C": [25, 100],
    "clf__penalty": ["l1", "l2"],
}

parameters_rf = {
    "tfidf__ngram_range": [(1, 2)],
    "tfidf__max_df": [0.85],
    "tfidf__min_df": [1],
    "clf__n_estimators": [200,150],
    "clf__max_depth": [None],
    "clf__min_samples_leaf": [3],
}

parameters_keras_tfidf = {
    "tfidf__ngram_range": [(1, 2)],
    "tfidf__max_df": [0.85],
    "tfidf__min_df": [1],
    "svd__n_components": [1000],  # menores = menos memória, maiores = mais info
    "clf__units": [256, 128],
    "clf__dropout": [0.3],
    "clf__lr": [1e-3],
    "clf__batch_size": [64],
    "clf__epochs": [250,200],
}


parameters_dummy = {
    "tfidf__ngram_range": [(1, 2)],
    "tfidf__max_df": [1.0],
    "tfidf__min_df": [1],
}

# -------------------------
# Parâmetros (Word2Vec) - sem sampler
# -------------------------
parameters_lr_w2v = {
    "w2v__vector_size": [500],
    "w2v__window": [5,30],
    "w2v__min_count": [1,5],
    "w2v__sg": [1],
    "w2v__use_tfidf_weighting": [False, True],
    "clf__C": [25,100,250],
    "clf__penalty": ["l2"],
}

parameters_rf_w2v = {
    "w2v__vector_size": [500],
    "w2v__window": [5,30],
    "w2v__min_count": [1],
    "w2v__sg": [1],
    "w2v__use_tfidf_weighting": [False, True],
    "clf__n_estimators": [200,150],
    "clf__min_samples_leaf": [3, 5],
}

parameters_keras_w2v = {
    "w2v__vector_size": [500],
    "w2v__window": [30, 5],
    "w2v__min_count": [1],
    "w2v__sg": [1],
    "w2v__use_tfidf_weighting": [False, True],
    "clf__units": [256, 128],
    "clf__dropout": [0.5],
    "clf__lr": [1e-3],
    "clf__batch_size": [64],
    "clf__epochs": [250,200],
}

parameters_dummy_w2v = {
    "w2v__vector_size": [500],
    "w2v__window": [5],
    "w2v__min_count": [1],
    "w2v__sg": [1],
    "w2v__use_tfidf_weighting": [False, True],
}

# -------------------------
# Construir lista unificada de modelos a testar
# -------------------------
models_to_test = {
    # "Keras MLP (TF-IDF)": (pipeline_keras_tfidf, parameters_keras_tfidf),
    # "Keras MLP (Word2Vec)": (pipeline_keras_w2v, parameters_keras_w2v),

    # "Random Forest (TF-IDF)": (pipeline_rf_tfidf, parameters_rf),
    # "DummyClassifier (TF-IDF)": (pipeline_dummy_tfidf, parameters_dummy),

    # "Random Forest (Word2Vec)": (pipeline_rf_w2v, parameters_rf_w2v),
    # "DummyClassifier (Word2Vec)": (pipeline_dummy_w2v, parameters_dummy_w2v),

    "Logistic Regression (TF-IDF)": (pipeline_lr_tfidf, parameters_lr),
    # "Logistic Regression (Word2Vec)": (pipeline_lr_w2v, parameters_lr_w2v),
}

# Limpar o arquivo de log principal anterior, se existir (opcional)
with open(LOG_FILE_ALL_RESULTS, "w", encoding="utf-8") as f:
    f.write("Início do Log de Treinamento de Modelos (Resultados Incrementais)\n\n")
    class_counts = y_train.value_counts()
    total_samples = len(y_train)
    f.write("Proporção de Classes no Conjunto de Treinamento:\n")
    for cls, count in class_counts.items():
        f.write(f"  {cls}: {count} ({count/total_samples:.2%})\n")
    f.write(f"Total de amostras de treinamento: {total_samples}\n\n")

# Limpar o arquivo de log de melhores modelos, se existir (opcional)
with open(LOG_FILE_BEST_MODELS, "w", encoding="utf-8") as f:
    f.write("Sumário das Melhores Arquiteturas por Modelo\n\n")

# -------------------------
# Helper para aplicar class_weight a pipeline quando possível
# -------------------------
def apply_class_weight_to_pipeline(pipeline_obj, cw_dict):
    try:
        pipeline_obj.set_params(clf__class_weight=cw_dict)
        return
    except Exception:
        pass

    clf_step = pipeline_obj.named_steps.get('clf', None)
    if clf_step is not None and hasattr(clf_step, 'class_weight'):
        try:
            clf_step.class_weight = cw_dict
        except Exception:
            pass

# -------------------------
# Loop principal de treino (grid manual com KFold) - imprime class_weight por fold
# -------------------------
for model_name, (base_pipeline, param_grid) in models_to_test.items():
    print(f"\nIniciando testes para o modelo: {model_name}...")

    best_score_model = -np.inf  # agora usamos avg_f1_cv como critério
    best_params_model = None
    best_estimator_model = None

    kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    all_params_combinations = list(ParameterGrid(param_grid))
    for i, params in enumerate(all_params_combinations):
        print(f"  Testando combinação {i+1} de {len(all_params_combinations)} para {model_name} com parâmetros: {params}")

        current_pipeline = clone(base_pipeline).set_params(**params)

        fold_accuracies = []
        fold_f1_scores = []

        for fold, (train_index, val_index) in enumerate(kf.split(X_train, y_train), start=1):
            n_splits = kf.get_n_splits()
            print(f"    Processando Fold {fold}/{n_splits} para {model_name} - Combinação {i+1}...")
            X_train_fold, X_val_fold = X_train.iloc[train_index], X_train.iloc[val_index]
            y_train_fold, y_val_fold = y_train.iloc[train_index], y_train.iloc[val_index]

            # contagens por classe no fold
            counts_fold = y_train_fold.value_counts().to_dict()
            print(f"       Contagem (fold) antes do fit: {counts_fold}")

            # calcular class_weight para este fold e aplicar ao pipeline
            classes_fold = np.unique(y_train_fold)
            cw_fold_vals = compute_class_weight(class_weight="balanced", classes=classes_fold, y=y_train_fold)
            class_weight_fold = dict(zip(classes_fold, cw_fold_vals))

            # imprimir class weight por fold
            print(f"       Class weight (fold): {class_weight_fold}")

            apply_class_weight_to_pipeline(current_pipeline, class_weight_fold)

            # Treina no fold
            current_pipeline.fit(X_train_fold, y_train_fold)
            y_pred_val = current_pipeline.predict(X_val_fold)

            fold_accuracies.append(accuracy_score(y_val_fold, y_pred_val))
            fold_f1_scores.append(f1_score(y_val_fold, y_pred_val, average="weighted"))

        avg_accuracy_cv = float(np.mean(fold_accuracies))
        avg_f1_cv = float(np.mean(fold_f1_scores))

        # Avaliar no conjunto de teste (treinando com todo o X_train)
        # aplicar class_weight calculado com todo X_train
        cw_full_vals = compute_class_weight(class_weight="balanced", classes=classes_global, y=y_train)
        class_weight_full = dict(zip(classes_global, cw_full_vals))
        print(f"    Class weight (full X_train) aplicado antes do fit final para esta combinação: {class_weight_full}")
        apply_class_weight_to_pipeline(current_pipeline, class_weight_full)

        current_pipeline.fit(X_train, y_train)
        y_pred_test = current_pipeline.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_pred_test)
        test_f1_score = f1_score(y_test, y_pred_test, average="weighted")

        # Salvar resultados desta combinação no log principal
        with open(LOG_FILE_ALL_RESULTS, "a", encoding="utf-8") as f:
            f.write(f"\n\n{'='*50}\n")
            f.write(f"Modelo: {model_name} - Combinação de Parâmetros {i+1}\n")
            f.write(f"Data e Hora: {datetime.datetime.now()}\n")
            f.write(f"Parâmetros: {params}\n")
            f.write(f"Média Acurácia (Validação Cruzada): {avg_accuracy_cv:.4f}\n")
            f.write(f"Média F1-Score (Validação Cruzada - weighted): {avg_f1_cv:.4f}\n")
            f.write(f"Acurácia no Conjunto de Teste: {test_accuracy:.4f}\n")
            f.write(f"F1-Score (weighted) no Conjunto de Teste: {test_f1_score:.4f}\n")
            f.write(f"Relatório de Classificação no Conjunto de Teste:\n")
            f.write(classification_report(y_test, y_pred_test) + "\n")
            f.write("Matriz de Confusão no Conjunto de Teste:\n")
            cm = confusion_matrix(y_test, y_pred_test, labels=y.unique())
            f.write(str(cm) + "\n")
            f.write(f"Classes: {y.unique().tolist()}\n")
            f.write(f"\n\n{'='*50}\n")

        # Rastrear o melhor (por CV F1 agora)
        if avg_f1_cv > best_score_model:
            best_score_model = avg_f1_cv
            best_params_model = params
            best_estimator_model = current_pipeline

    # Salvar melhor estimador (se houver)
    if best_estimator_model is not None:
        safe_name = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        model_filename = f"best_{safe_name}_model.pkl"
        model_path = os.path.join(MODEL_DIR, model_filename)
        joblib.dump(best_estimator_model, model_path)

        with open(LOG_FILE_ALL_RESULTS, "a", encoding="utf-8") as f:
            f.write(f"\n\n{'='*50}\n")
            f.write(f"Melhor Arquitetura para {model_name} salva em {model_path}\n")
            f.write(f"Melhores Parâmetros: {best_params_model}\n")
            f.write(f"Melhor F1-Score (Validação Cruzada - weighted): {best_score_model:.4f}\n")
            f.write(f"\n\n{'='*50}\n")

        with open(LOG_FILE_BEST_MODELS, "a", encoding="utf-8") as f:
            f.write(f"\n\n{'='*50}\n")
            f.write(f"Modelo: {model_name}\n")
            f.write(f"Melhores Parâmetros: {best_params_model}\n")
            f.write(f"Melhor F1-Score (Validação Cruzada - weighted): {best_score_model:.4f}\n")
            f.write(f"Caminho do Modelo Salvo: {model_path}\n")
            f.write(f"\n\n{'='*50}\n")

print(f"\nTodos os testes de parâmetros foram concluídos e os resultados detalhados foram salvos em: {LOG_FILE_ALL_RESULTS}")
print(f"Os melhores modelos para cada tipo de classificador foram salvos como arquivos .pkl em: {MODEL_DIR} e um sumário está em: {LOG_FILE_BEST_MODELS}")
